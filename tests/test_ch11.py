"""Tests for Challenge 11: Durable Workflows with Human in the Loop."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import threading
import urllib.request

from challenges.ch07_agent_loop.tools import AgentToolRegistry
from challenges.ch11_durable_workflows.approval_server import create_approval_server
from challenges.ch11_durable_workflows.refund_workflow import (
    RefundWorkflowConfig,
    build_refund_engine,
)
from models.base_client import ModelResponse, TokenUsage


def _setup_temp_orders(tmp_path: Path) -> tuple[Path, Path]:
    db_path = tmp_path / "orders.db"
    catalog_path = tmp_path / "catalog.csv"
    catalog_path.write_text(
        "sku,name,category,unit_price,stock,specs\n"
        "MS-VLV-0200,2-Inch Brass Ball Valve,Valves,450.0,100,Brass\n",
        encoding="utf-8",
    )
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE orders (
            order_id TEXT PRIMARY KEY,
            customer TEXT NOT NULL,
            customer_contact TEXT NOT NULL,
            customer_email TEXT NOT NULL,
            status TEXT NOT NULL,
            order_date TEXT NOT NULL,
            required_date TEXT NOT NULL,
            shipping_carrier TEXT NOT NULL,
            total_amount REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE order_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id TEXT NOT NULL,
            sku TEXT NOT NULL,
            product_name TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            unit_price REAL NOT NULL,
            line_total REAL NOT NULL
        )
        """
    )
    # 1. Small order <= 5000 (auto-approve)
    conn.execute(
        "INSERT INTO orders VALUES ('ORD-2026-1444', 'Gulf Coast Refining', 'Ali', 'ops@gulf.example', 'Delivered', '2026-10-15', '2026-10-20', 'FedEx Freight', 3000.0)"
    )
    conn.execute(
        "INSERT INTO order_items (order_id, sku, product_name, quantity, unit_price, line_total) VALUES ('ORD-2026-1444', 'MS-VLV-0200', '2-Inch Brass Ball Valve', 6, 500.0, 3000.0)"
    )
    # 2. High-value order > 5000 (human approval)
    conn.execute(
        "INSERT INTO orders VALUES ('ORD-2026-1485', 'Apex Industrial Corp', 'Rajesh', 'purchasing@apex.example', 'Delivered', '2026-10-28', '2026-11-01', 'Old Dominion', 7500.0)"
    )
    conn.execute(
        "INSERT INTO order_items (order_id, sku, product_name, quantity, unit_price, line_total) VALUES ('ORD-2026-1485', 'MS-VLV-0200', '2-Inch Brass Ball Valve', 15, 500.0, 7500.0)"
    )
    # 3. Cancelled order (policy reject)
    conn.execute(
        "INSERT INTO orders VALUES ('ORD-2026-1000', 'Metro Wastewater', 'Sam', 'sam@metro.example', 'Cancelled', '2026-10-10', '2026-10-15', 'UPS Freight', 2000.0)"
    )
    # 4. Second high-value order > 5000 (for stale escalation check without duplicate-fraud collision)
    conn.execute(
        "INSERT INTO orders VALUES ('ORD-2026-1491', 'Pinnacle Mfg Ltd', 'Priya', 'ap@pinnacle.example', 'Delivered', '2026-10-31', '2026-11-04', 'Old Dominion', 7700.0)"
    )
    conn.execute(
        "INSERT INTO order_items (order_id, sku, product_name, quantity, unit_price, line_total) VALUES ('ORD-2026-1491', 'MS-VLV-0200', '2-Inch Brass Ball Valve', 17, 452.94, 7700.0)"
    )
    conn.commit()
    conn.close()
    return db_path, catalog_path


class FakeRagRegistry(AgentToolRegistry):
    """Lightweight offline registry stub avoiding ChromaDB cold-init inside unit tests."""

    def _run_search_policies(self, args):
        return {
            "ok": True,
            "results": [
                {
                    "citation": "[returns_policy_2025.md#1]",
                    "content": "45 calendar days return window; Valves 10% restocking fee; damaged items replaced/refunded.",
                }
            ],
        }


class CritiqueTestClient:
    """Mock client that emits a flawed draft in round 1 to force evaluator-optimiser revision."""

    provider_name = "mock"
    model_name = "mock-eval"

    def __init__(self):
        self.calls = []

    def generate(self, messages, system=None, max_tokens=300, temperature=0.0, **kwargs):
        self.calls.append((system or "", messages[0].content))
        prompt = messages[0].content
        if "Draft notification" in prompt:
            # Deliberately omit exact amount to trigger Evaluator -> Revision Round 2!
            return ModelResponse(
                content=json.dumps({"subject": "Refund Update", "body": "We processed order ORD-2026-1444."}),
                model="mock-eval",
                provider="mock",
                usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70),
                cost_usd=0.0001,
            )
        if "Revise this email JSON" in prompt:
            return ModelResponse(
                content=json.dumps(
                    {
                        "subject": "Refund Confirmed - ORD-2026-1444",
                        "body": "Order ORD-2026-1444 approved refund of $3,000.00 per returns_policy_2025.md.",
                    }
                ),
                model="mock-eval",
                provider="mock",
                usage=TokenUsage(input_tokens=60, output_tokens=25, total_tokens=85),
                cost_usd=0.0001,
            )
        return ModelResponse(
            content=json.dumps(
                {
                    "order_id": "ORD-2026-1444",
                    "reason_category": "damaged",
                    "requested_amount": None,
                    "claim_summary": "Valve arrived damaged",
                    "confidence": 0.95,
                }
            ),
            model="mock-eval",
            provider="mock",
            usage=TokenUsage(input_tokens=40, output_tokens=20, total_tokens=60),
            cost_usd=0.0001,
        )


def test_kill_worker_during_approval_restart_and_exactly_once_refund(tmp_path: Path):
    orders_db, cat_csv = _setup_temp_orders(tmp_path)
    wf_db = tmp_path / "workflows.db"
    outbox = tmp_path / "outbox"
    run_id = "run_kill_restart"

    # Spawn Worker 1 in subprocess -> starts refund > 5000, pauses, waits until SIGKILL
    worker1 = f"""
import time
from pathlib import Path
from challenges.ch11_durable_workflows.refund_workflow import RefundWorkflowConfig, build_refund_engine
from tests.test_ch11 import FakeRagRegistry

cfg = RefundWorkflowConfig(
    use_llm=False,
    workflow_db_path=Path({str(wf_db)!r}),
    orders_db_path=Path({str(orders_db)!r}),
    catalog_csv_path=Path({str(cat_csv)!r}),
    outbox_dir=Path({str(outbox)!r}),
)
eng = build_refund_engine(cfg, tool_registry=FakeRagRegistry(orders_db_path=Path({str(orders_db)!r}), catalog_csv_path=Path({str(cat_csv)!r}), outbox_dir=Path({str(outbox)!r})))
snap = eng.start({{"request_text": "Damaged valve refund for order ORD-2026-1485"}}, run_id={run_id!r})
print("PAUSED:" + snap.status, flush=True)
time.sleep(30)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", worker1],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = proc.stdout.readline().strip()
        assert line == "PAUSED:paused_for_approval", f"Got {line!r} err={proc.stderr.read()}"
        import os
        os.kill(proc.pid, signal.SIGKILL)
        assert proc.wait(timeout=5) == -signal.SIGKILL
    finally:
        if proc.poll() is None:
            proc.kill()

    # Worker 2 (fresh engine instance after crash) approves and completes
    cfg2 = RefundWorkflowConfig(
        use_llm=False,
        workflow_db_path=wf_db,
        orders_db_path=orders_db,
        catalog_csv_path=cat_csv,
        outbox_dir=outbox,
    )
    reg2 = FakeRagRegistry(orders_db_path=orders_db, catalog_csv_path=cat_csv, outbox_dir=outbox)
    eng2 = build_refund_engine(cfg2, tool_registry=reg2)
    snap2 = eng2.resume(run_id, human_input={"decision": "approve", "approver": "finance_lead", "note": "verified"})

    assert snap2.status == "completed"
    assert snap2.state["refund_execution"]["executed"] is True
    assert snap2.state["refund_execution"]["refund_amount"] == 7500.0

    # Try resuming / re-executing execute_refund again -> strictly once in SQLite ledger!
    eng2.resume(run_id, from_step="execute_refund")
    conn = sqlite3.connect(wf_db)
    count = conn.execute("SELECT COUNT(*) FROM refund_ledger WHERE run_id = ?", (run_id,)).fetchone()[0]
    conn.close()
    assert count == 1


def test_ten_runs_produce_identical_step_order(tmp_path: Path):
    orders_db, cat_csv = _setup_temp_orders(tmp_path)
    wf_db = tmp_path / "workflows_det.db"
    outbox = tmp_path / "outbox"
    cfg = RefundWorkflowConfig(
        use_llm=False,
        workflow_db_path=wf_db,
        orders_db_path=orders_db,
        catalog_csv_path=cat_csv,
        outbox_dir=outbox,
    )
    reg = FakeRagRegistry(orders_db_path=orders_db, catalog_csv_path=cat_csv, outbox_dir=outbox)

    orders_seen = []
    for idx in range(10):
        # Clear ledger between runs so ORD-2026-1444 stays eligible as same fresh request
        if wf_db.exists():
            conn = sqlite3.connect(wf_db)
            conn.execute("DELETE FROM refund_ledger")
            conn.commit()
            conn.close()
        eng = build_refund_engine(cfg, tool_registry=reg)
        snap = eng.start({"request_text": "Damaged valve refund for order ORD-2026-1444"}, run_id=f"det_{idx}")
        assert snap.status == "completed"
        orders_seen.append(tuple(snap.step_order))

    assert len(set(orders_seen)) == 1
    assert orders_seen[0] == (
        "classify_request",
        "fetch_order",
        "parallel_checks",
        "compute_amount",
        "execute_refund",
        "notify_customer",
    )


def test_edit_the_amount_path_and_timeline_output(tmp_path: Path):
    orders_db, cat_csv = _setup_temp_orders(tmp_path)
    wf_db = tmp_path / "workflows_edit.db"
    outbox = tmp_path / "outbox"
    cfg = RefundWorkflowConfig(
        use_llm=False,
        workflow_db_path=wf_db,
        orders_db_path=orders_db,
        catalog_csv_path=cat_csv,
        outbox_dir=outbox,
    )
    reg = FakeRagRegistry(orders_db_path=orders_db, catalog_csv_path=cat_csv, outbox_dir=outbox)
    eng = build_refund_engine(cfg, tool_registry=reg)

    paused = eng.start({"request_text": "Unopened return request for order ORD-2026-1485"}, run_id="run_edit")
    assert paused.status == "paused_for_approval"
    assert paused.state["computed_amount"] == 6750.0  # 7500 - 10% valve restocking fee

    completed = eng.resume(
        "run_edit",
        human_input={"decision": "edit_amount", "amount": 4250.0, "approver": "vp_ops", "note": "partial credit"},
    )
    assert completed.status == "completed"
    assert completed.state["refund_execution"]["refund_amount"] == 4250.0
    assert completed.state["refund_execution"]["original_computed_amount"] == 6750.0
    email_text = Path(completed.state["notification"]["outbox_path"]).read_text()
    assert "4,250.00" in email_text

    tl = eng.format_timeline("run_edit")
    assert "parallel_fan_out_join" in tl
    assert "interrupt_paused" in tl
    assert "human_decision_received" in tl
    assert "idempotency_committed" in tl


def test_retries_with_backoff_rejection_and_evaluator_optimiser(tmp_path: Path):
    orders_db, cat_csv = _setup_temp_orders(tmp_path)
    wf_db = tmp_path / "workflows_retry.db"
    outbox = tmp_path / "outbox"

    # 1. Transient failures in fetch_order recover cleanly + Evaluator-Optimiser revises round 1 -> 2
    client = CritiqueTestClient()
    cfg = RefundWorkflowConfig(
        use_llm=True,
        workflow_db_path=wf_db,
        orders_db_path=orders_db,
        catalog_csv_path=cat_csv,
        outbox_dir=outbox,
        backoff_base_seconds=0.001,
    )
    reg = FakeRagRegistry(orders_db_path=orders_db, catalog_csv_path=cat_csv, outbox_dir=outbox)
    eng = build_refund_engine(cfg, client=client, tool_registry=reg, transient_failures={"fetch_order": 2})

    snap = eng.start({"request_text": "Damaged item refund ORD-2026-1444"}, run_id="run_retry_eval")
    assert snap.status == "completed"
    assert snap.state["notification"]["eval_rounds"] == 2
    assert snap.state["notification"]["eval_history"][0]["passed"] is False
    assert snap.state["notification"]["eval_history"][1]["passed"] is True
    retries = [ev for ev in eng.get_timeline("run_retry_eval") if ev["event_type"] == "step_retry"]
    assert len(retries) == 2

    # 2. Cancelled order hits reject route cleanly without touching refund_ledger
    eng2 = build_refund_engine(RefundWorkflowConfig(use_llm=False, workflow_db_path=wf_db, orders_db_path=orders_db, catalog_csv_path=cat_csv, outbox_dir=outbox), tool_registry=reg)
    rej = eng2.start({"request_text": "Refund for order ORD-2026-1000"}, run_id="run_reject")
    assert rej.status == "rejected"
    assert rej.state["refund_execution"]["executed"] is False


def test_http_approval_endpoint_and_stretch_escalation_replay(tmp_path: Path):
    orders_db, cat_csv = _setup_temp_orders(tmp_path)
    wf_db = tmp_path / "workflows_http.db"
    outbox = tmp_path / "outbox"
    cfg = RefundWorkflowConfig(
        use_llm=False,
        workflow_db_path=wf_db,
        orders_db_path=orders_db,
        catalog_csv_path=cat_csv,
        outbox_dir=outbox,
    )
    reg = FakeRagRegistry(orders_db_path=orders_db, catalog_csv_path=cat_csv, outbox_dir=outbox)
    factory = lambda: build_refund_engine(cfg, tool_registry=reg)

    eng = factory()
    eng.start({"request_text": "Damaged refund for order ORD-2026-1485"}, run_id="run_http")

    # Serve HTTP endpoint on ephemeral port and post approval decision
    srv = create_approval_server(host="127.0.0.1", port=0, engine_factory=factory)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/runs/run_http/decision",
            data=json.dumps({"decision": "approve", "approver": "http_manager"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["status"] == "completed"
        assert body["refund_execution"]["refund_amount"] == 7500.0
    finally:
        srv.shutdown()
        srv.server_close()

    # Stretch 1: Replay notify_customer from checkpoint with changed prompt
    replayed = eng.replay_from_step(
        "run_http",
        "notify_customer",
        prompt_overrides={"notify_customer": "Custom changed prompt"},
    )
    assert replayed.status == "completed"
    assert any(ev["event_type"] == "checkpoint_replay" for ev in eng.get_timeline("run_http"))

    # Fraud check rejects duplicate refund claim on already-refunded ORD-2026-1485
    dup = eng.start({"request_text": "Damaged refund ORD-2026-1485"}, run_id="run_dup_fraud")
    assert dup.status == "rejected"
    assert dup.state["fraud_check"]["fraud_flagged"] is True

    # Stretch 2: Escalate approval waiting > 24 hours on fresh high-value order ORD-2026-1491
    stale = eng.start({"request_text": "Damaged refund ORD-2026-1491"}, run_id="run_stale")
    assert stale.status == "paused_for_approval"
    future_time = datetime.now(timezone.utc) + timedelta(hours=25)
    esc = eng.check_escalations(max_wait_hours=24.0, now=future_time)
    assert "run_stale" in esc
    assert eng.get_run("run_stale").status == "escalated"
