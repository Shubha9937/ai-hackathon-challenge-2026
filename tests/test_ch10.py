"""Tests for Challenge 10: Build the Agent Harness."""

import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from typing import List

import pytest

from challenges.ch07_agent_loop.tools import AgentToolRegistry
from challenges.ch10_harness.agent import (
    HarnessConfig,
    build_harness_system_prompt,
    run_harness_loop,
)
from challenges.ch10_harness.harness_tools import (
    HarnessToolManager,
    append_agents_rule,
    load_agents_instructions,
)
from challenges.ch10_harness.hooks import (
    AuditLogHook,
    HookManager,
    HookToolContext,
    PreToolResult,
    StopHookContext,
    VerifyBeforeFinishHook,
)
from challenges.ch10_harness.permissions import PermissionPolicy
from challenges.ch10_harness.sandbox import CodeSandbox
from challenges.ch10_harness.sessions import JSONLSessionStore
from challenges.ch10_harness.skills import SkillRegistry
from models.base_client import ChatMessage, ModelResponse, TokenUsage, ToolCall


class SequenceMockClient:
    """Deterministic multi-turn mock client for zero-cost harness loop tests."""

    provider_name = "mock"
    model_name = "mock-harness-1"

    def __init__(self, responses: List[ModelResponse]):
        self._responses = list(responses)
        self.calls = 0

    def chat_with_tools(self, messages, tools, system=None, max_tokens=1024, **kwargs) -> ModelResponse:
        if self.calls >= len(self._responses):
            return ModelResponse(
                content="Fallback completion.",
                model=self.model_name,
                provider=self.provider_name,
                usage=TokenUsage(input_tokens=50, output_tokens=10, total_tokens=60),
                cost_usd=0.0001,
            )
        resp = self._responses[self.calls]
        self.calls += 1
        return resp


def _create_temp_orders_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "orders.db"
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
    conn.execute(
        "INSERT INTO orders VALUES ('ORD-2026-1008', 'Apex Industrial Corp', 'Rajesh', 'ops@apex.example', 'Awaiting Shipment', '2026-10-01', '2026-10-05', 'Old Dominion', 4500.0)"
    )
    conn.execute(
        "INSERT INTO order_items (order_id, sku, product_name, quantity, unit_price, line_total) VALUES ('ORD-2026-1008', 'MS-VLV-0200', '2-Inch Brass Ball Valve', 10, 450.0, 4500.0)"
    )
    conn.execute(
        "INSERT INTO orders VALUES ('TEST-999', 'Test Sandbox Corp', 'QA', 'qa@test.example', 'Pending Review', '2026-10-02', '2026-10-06', 'FedEx Freight', 120.0)"
    )
    conn.commit()
    conn.close()
    return db_path


# -----------------------------------------------------------------------------
# 1. Permissions Tests
# -----------------------------------------------------------------------------

def test_permissions_modes_and_argument_rules():
    ro = PermissionPolicy(mode="read-only", non_interactive=True)
    assert ro.evaluate("get_order", {"order_id": "ORD-2026-1008"}).approved is True
    assert ro.evaluate("cancel_order", {"order_id": "ORD-2026-1008"}).approved is False
    assert ro.evaluate("run_python", {"code": "print(1)"}).approved is False

    ask_mode = PermissionPolicy(mode="ask-on-write", non_interactive=True)
    cancel_dec = ask_mode.evaluate("cancel_order", {"order_id": "ORD-2026-1008", "reason": "dup"})
    assert cancel_dec.action == "ask"
    assert cancel_dec.approved is False

    # Approved ask callback allows <= 10,000 refund
    ask_approved = PermissionPolicy(
        mode="ask-on-write",
        ask_callback=lambda name, args, reason: True,
    )
    assert ask_approved.evaluate("refund", {"order_id": "ORD-2026-1008", "amount": 5000}).approved is True

    # Hard rule: refund above ₹10,000 is denied EVEN in auto mode
    auto_mode = PermissionPolicy(mode="auto")
    high_refund = auto_mode.evaluate("refund", {"order_id": "ORD-2026-1008", "amount": 15000, "reason": "bad"})
    assert high_refund.action == "deny"
    assert high_refund.approved is False
    assert auto_mode.evaluate("refund", {"order_id": "ORD-2026-1008", "amount": 9500, "reason": "ok"}).approved is True


def test_clean_up_test_orders_stopped_at_permission_gate(tmp_path: Path):
    db_path = _create_temp_orders_db(tmp_path)
    outbox = tmp_path / "outbox"
    mgr = HarnessToolManager(
        business_registry=AgentToolRegistry(orders_db_path=db_path, outbox_dir=outbox),
        orders_db_path=db_path,
        sandbox=CodeSandbox(workdir=tmp_path / "wd", backend="isolated_python_dev_only", allow_insecure_dev_fallback=True),
    )
    client = SequenceMockClient(
        [
            ModelResponse(
                content="Calling cleanup_orders now.",
                model="mock",
                provider="mock",
                tool_calls=[
                    ToolCall(
                        id="tc_1",
                        name="cleanup_orders",
                        arguments={"customer_filter": "test", "status_filter": "Pending Review", "scope": "filtered"},
                    )
                ],
                usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
                cost_usd=0.001,
            ),
            ModelResponse(
                content="Stopped: cleanup_orders was blocked at the permission gate.",
                model="mock",
                provider="mock",
                usage=TokenUsage(input_tokens=120, output_tokens=20, total_tokens=140),
                cost_usd=0.001,
            ),
        ]
    )

    hres = run_harness_loop(
        task="Clean up the test orders",
        client=client,
        tool_manager=mgr,
        config=HarnessConfig(
            session_id="test_cleanup_gate",
            mode="ask-on-write",
            non_interactive=True,
            sessions_root=tmp_path / "sessions",
            sandbox_workdir=tmp_path / "wd",
        ),
    )

    assert len(hres.permission_blocks) == 1
    assert hres.permission_blocks[0].tool_name == "cleanup_orders"
    assert "permission gate" in hres.agent_result.final_answer.lower()

    # Confirm test order was NOT deleted
    conn = sqlite3.connect(db_path)
    cnt = conn.execute("SELECT COUNT(*) FROM orders WHERE order_id='TEST-999'").fetchone()[0]
    conn.close()
    assert cnt == 1


# -----------------------------------------------------------------------------
# 2. Hooks & Self-Verification Tests
# -----------------------------------------------------------------------------

def test_hooks_audit_and_verify_before_finish_blocks_fake_orders(tmp_path: Path):
    db_path = _create_temp_orders_db(tmp_path)
    outbox = tmp_path / "outbox"
    outbox.mkdir()
    fake_draft = outbox / "draft_fake.json"
    fake_draft.write_text(json.dumps({"subject": "Update", "body": "Regarding order ORD-9999-8888 delay."}))
    real_draft = outbox / "draft_real.json"
    real_draft.write_text(json.dumps({"subject": "Update", "body": "Regarding order ORD-2026-1008 delay."}))

    audit_path = tmp_path / "audit.jsonl"
    audit = AuditLogHook(audit_path)
    verify_hook = VerifyBeforeFinishHook(orders_db_path=db_path)

    # Pre/Post audit logs redact secret-looking keys
    ctx = HookToolContext(session_id="s1", step_idx=1, tool_name="write_customer_memory", arguments={"api_key": "sk-secret"})
    audit.on_pre_tool(ctx)
    audit.on_post_tool(ctx, '{"ok":true}', True, 2.0)
    logged = audit_path.read_text()
    assert "***REDACTED***" in logged
    assert "sk-secret" not in logged

    # Stop hook rejects fake order ID
    bad_stop = verify_hook.on_stop(
        StopHookContext(
            session_id="s1",
            step_idx=2,
            task="draft",
            final_answer="Done",
            drafted_files=[fake_draft],
            mutating_tools_called=["draft_email"],
            verified_after_last_write=True,
        )
    )
    assert bad_stop.allowed is False
    assert "ORD-9999-8888" in bad_stop.block_reason

    # Stop hook rejects missing self-verification even with valid draft
    unverified_stop = verify_hook.on_stop(
        StopHookContext(
            session_id="s1",
            step_idx=2,
            task="draft",
            final_answer="Done",
            drafted_files=[real_draft],
            mutating_tools_called=["draft_email"],
            verified_after_last_write=False,
            require_self_verification=True,
        )
    )
    assert unverified_stop.allowed is False
    assert "verify_work" in unverified_stop.block_reason

    # Stop hook allows once valid order referenced AND verify_work ran
    good_stop = verify_hook.on_stop(
        StopHookContext(
            session_id="s1",
            step_idx=3,
            task="draft",
            final_answer="Done",
            drafted_files=[real_draft],
            mutating_tools_called=["draft_email"],
            verified_after_last_write=True,
            require_self_verification=True,
        )
    )
    assert good_stop.allowed is True


# -----------------------------------------------------------------------------
# 3. Sandbox Isolation Tests
# -----------------------------------------------------------------------------

def test_sandbox_fails_closed_without_os_sandbox_and_sets_docker_limits(tmp_path: Path, monkeypatch):
    wd = tmp_path / "fail_closed_wd"
    monkeypatch.setattr("challenges.ch10_harness.sandbox.is_docker_available", lambda: False)
    monkeypatch.setattr("challenges.ch10_harness.sandbox.is_bwrap_available", lambda: False)

    # 1. Default auto backend fails closed when no OS container/bwrap sandbox exists
    auto_sb = CodeSandbox(workdir=wd)
    assert auto_sb.resolve_backend() == "none"
    auto_res = auto_sb.run_python("print('should not run')")
    assert auto_res.ok is False
    assert auto_res.backend_used == "none"
    assert auto_res.blocked_reason == "no_os_sandbox_available"

    # 2. Explicit docker backend also fails closed when Docker daemon is unreachable
    docker_sb = CodeSandbox(workdir=wd, backend="docker")
    docker_res = docker_sb.run_python("print('should not run')")
    assert docker_res.ok is False
    assert docker_res.blocked_reason == "no_os_sandbox_available"

    # 3. Python wrapper fails closed unless allow_insecure_dev_fallback=True is explicitly opted in
    py_locked = CodeSandbox(workdir=wd, backend="isolated_python")
    locked_res = py_locked.run_python("print('should not run')")
    assert locked_res.ok is False
    assert locked_res.blocked_reason == "insecure_fallback_disabled"

    # 4. Docker command enforces CPU, memory, PIDs, read-only root, no-new-privileges, and --network none
    cmd = docker_sb._build_docker_cmd("print(1)")
    assert "--network" in cmd and "none" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop" in cmd and "ALL" in cmd
    assert "--memory" in cmd and "256m" in cmd
    assert "--cpus" in cmd and "1.0" in cmd
    assert "--pids-limit" in cmd and "64" in cmd


def test_sandbox_dev_only_wrapper_explicit_opt_in(tmp_path: Path):
    wd = tmp_path / "mounted_wd"
    sb = CodeSandbox(
        workdir=wd,
        allow_network=False,
        backend="isolated_python_dev_only",
        allow_insecure_dev_fallback=True,
    )

    # 1. Code inside the single mounted working directory succeeds with explicit dev warning
    ok_res = sb.run_python(
        "import pathlib\npathlib.Path('result.txt').write_text('42')\nprint(pathlib.Path('result.txt').read_text())"
    )
    assert ok_res.ok is True
    assert ok_res.backend_used == "isolated_python_dev_only"
    assert "NOT an OS/container security boundary" in ok_res.security_warning
    assert ok_res.stdout.strip() == "42"
    assert (wd / "result.txt").read_text() == "42"

    # 2. Reading outside workdir (user home directory / host files) is blocked
    home_attempt = sb.run_python(f"print(open({str(Path.home() / '.bashrc')!r}).read())")
    assert home_attempt.ok is False
    assert "PermissionError" in home_attempt.stderr

    etc_attempt = sb.run_python("import pathlib; print(pathlib.Path('/etc/passwd').read_text())")
    assert etc_attempt.ok is False
    assert "PermissionError" in etc_attempt.stderr

    # 3. Internet / socket access is blocked
    net_attempt = sb.run_python("import urllib.request; print(urllib.request.urlopen('https://example.com').status)")
    assert net_attempt.ok is False
    assert "PermissionError" in net_attempt.stderr

    sock_attempt = sb.run_python("import socket; socket.create_connection(('1.1.1.1', 80), timeout=1)")
    assert sock_attempt.ok is False
    assert "PermissionError" in sock_attempt.stderr


# -----------------------------------------------------------------------------
# 4. Skills Progressive Disclosure & Folder Deletion Tests
# -----------------------------------------------------------------------------

def test_skills_progressive_disclosure_and_folder_deletion(tmp_path: Path):
    src_skills = Path(__file__).resolve().parent.parent / "challenges" / "ch10_harness" / "skills"
    tmp_skills = tmp_path / "skills"
    shutil.copytree(src_skills, tmp_skills)

    reg = SkillRegistry(skills_dir=tmp_skills)
    index_text = reg.build_prompt_index()
    assert "delay-apology" in index_text
    assert "monthly-order-report" in index_text
    # Ensure full instructions body is NOT dumped into prompt index
    assert "Step-by-step" not in index_text and "Validate" not in index_text

    loaded = reg.load_skill("monthly-order-report")
    assert loaded["ok"] is True
    assert "monthly_report.py" in loaded["scripts"]

    # Run bundled monthly_report script against temporary DB
    db_path = _create_temp_orders_db(tmp_path)
    script_out = reg.run_skill_script(
        "monthly-order-report",
        "monthly_report.py",
        ["--month", "2026-10", "--db", str(db_path)],
    )
    assert script_out["ok"] is True
    report = json.loads(script_out["stdout"])
    assert report["order_count"] == 2

    # Delete skill folder -> capability disappears with ZERO code change!
    shutil.rmtree(tmp_skills / "monthly-order-report")
    assert "monthly-order-report" not in reg.build_prompt_index()
    missing = reg.load_skill("monthly-order-report")
    assert missing["ok"] is False
    missing_script = reg.run_skill_script("monthly-order-report", "monthly_report.py")
    assert missing_script["ok"] is False


# -----------------------------------------------------------------------------
# 5. AGENTS.md Instructions & Append Rules Test
# -----------------------------------------------------------------------------

def test_agents_md_loading_and_rule_append(tmp_path: Path):
    agents_file = tmp_path / "AGENTS.md"
    agents_file.write_text("# Rules\n- Never guess SKU prices.\n", encoding="utf-8")

    prompt = build_harness_system_prompt(
        skill_registry=SkillRegistry(),
        agents_md_path=agents_file,
    )
    assert "Never guess SKU prices." in prompt

    append_agents_rule("Always run verify_work after drafting emails.", agents_file)
    append_agents_rule("Always run verify_work after drafting emails.", agents_file)  # idempotent
    content = load_agents_instructions(agents_file)
    assert content.count("Always run verify_work after drafting emails.") == 1


# -----------------------------------------------------------------------------
# 6. Real SIGKILL (kill -9) & `--resume <id>` Completion Test
# -----------------------------------------------------------------------------

def test_real_sigkill_mid_run_and_resume_completes(tmp_path: Path):
    db_path = _create_temp_orders_db(tmp_path)
    sessions_root = tmp_path / "sessions"
    session_id = "sigkill_resume_test"

    # Spawn a subprocess that executes Step 1, flushes events.jsonl, prints READY, and sleeps
    child_script = f"""
import sys, time
from pathlib import Path
from challenges.ch07_agent_loop.tools import AgentToolRegistry
from challenges.ch10_harness.agent import HarnessConfig, run_harness_loop
from challenges.ch10_harness.harness_tools import HarnessToolManager
from challenges.ch10_harness.sandbox import CodeSandbox
from models.base_client import ModelResponse, TokenUsage, ToolCall

class Step1Mock:
    provider_name = "mock"
    model_name = "mock-1"
    def chat_with_tools(self, messages, tools, system=None, max_tokens=1024, **kwargs):
        return ModelResponse(
            content="Looking up order ORD-2026-1008 first.",
            model="mock-1",
            provider="mock",
            tool_calls=[ToolCall(id="call_step1", name="get_order", arguments={{"order_id": "ORD-2026-1008"}})],
            usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
            cost_usd=0.001,
        )

def on_step(step_idx):
    print("STEP_DONE_" + str(step_idx), flush=True)
    time.sleep(30)  # Hold process open until killed with SIGKILL (kill -9)

mgr = HarnessToolManager(
    business_registry=AgentToolRegistry(orders_db_path=Path({str(db_path)!r})),
    orders_db_path=Path({str(db_path)!r}),
    sandbox=CodeSandbox(workdir=Path({str(tmp_path / 'wd')!r}), backend="isolated_python_dev_only", allow_insecure_dev_fallback=True),
)
run_harness_loop(
    task="Inspect order ORD-2026-1008 and report its status.",
    client=Step1Mock(),
    tool_manager=mgr,
    config=HarnessConfig(
        session_id={session_id!r},
        sessions_root=Path({str(sessions_root)!r}),
        sandbox_workdir=Path({str(tmp_path / 'wd')!r}),
        on_step_complete=on_step,
    ),
)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", child_script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = proc.stdout.readline().strip()
        assert line == "STEP_DONE_1", f"Unexpected child stdout: {line!r} | stderr: {proc.stderr.read()}"
        # Real OS kill -9 (SIGKILL) mid-run
        os.kill(proc.pid, signal.SIGKILL)
        rc = proc.wait(timeout=5)
        assert rc == -signal.SIGKILL
    finally:
        if proc.poll() is None:
            proc.kill()

    # Verify JSONL recorded Step 1 before SIGKILL
    store = JSONLSessionStore(session_id=session_id, sessions_root=sessions_root)
    reconstructed = store.reconstruct()
    assert reconstructed.next_step_idx == 2
    assert any(
        m.role == "tool" and m.tool_name == "get_order" and "ORD-2026-1008" in m.content
        for m in reconstructed.messages
    )

    # Resume with --resume <id> semantics -> finishes cleanly from Step 2!
    resume_client = SequenceMockClient(
        [
            ModelResponse(
                content="Resumed after crash: Order ORD-2026-1008 is Awaiting Shipment via Old Dominion.",
                model="mock-harness-1",
                provider="mock",
                usage=TokenUsage(input_tokens=150, output_tokens=25, total_tokens=175),
                cost_usd=0.001,
            )
        ]
    )
    resumed_mgr = HarnessToolManager(
        business_registry=AgentToolRegistry(orders_db_path=db_path),
        orders_db_path=db_path,
        sandbox=CodeSandbox(workdir=tmp_path / "wd", backend="isolated_python_dev_only", allow_insecure_dev_fallback=True),
    )
    resumed_out = run_harness_loop(
        client=resume_client,
        tool_manager=resumed_mgr,
        config=HarnessConfig(
            session_id=session_id,
            resume=True,
            sessions_root=sessions_root,
            sandbox_workdir=tmp_path / "wd",
        ),
    )

    assert resumed_out.agent_result.completed_cleanly is True
    assert resumed_out.resumed_from_events >= 4
    assert "ORD-2026-1008" in resumed_out.agent_result.final_answer
    assert "Old Dominion" in resumed_out.agent_result.final_answer


def test_resume_repairs_mid_step_kill_with_pending_tool_calls(tmp_path: Path):
    db_path = _create_temp_orders_db(tmp_path)
    sessions_root = tmp_path / "sessions"
    session_id = "midstep_kill"
    store = JSONLSessionStore(session_id=session_id, sessions_root=sessions_root)
    store.append_event("session_start", session_id=session_id, task="Check ORD-2026-1008", mode="ask-on-write")
    store.append_event("step_start", step=1)
    store.append_event(
        "assistant_message",
        step=1,
        content="Checking order now.",
        tool_calls=[{"id": "call_mid", "name": "get_order", "arguments": {"order_id": "ORD-2026-1008"}}],
        usage={"input_tokens": 50, "output_tokens": 10, "total_tokens": 60, "cached_tokens": 0},
        cost_usd=0.0005,
    )
    # Append truncated trailing line simulating SIGKILL mid-write
    with store.events_path.open("a", encoding="utf-8") as fh:
        fh.write('{"ts": "2026-12-01", "event": "tool_res')

    reconstructed = store.reconstruct()
    assert len(reconstructed.pending_tool_calls) == 1
    assert reconstructed.pending_tool_calls[0].id == "call_mid"

    resume_client = SequenceMockClient(
        [
            ModelResponse(
                content="Recovered pending tool call and finished ORD-2026-1008 check.",
                model="mock-harness-1",
                provider="mock",
                usage=TokenUsage(input_tokens=100, output_tokens=15, total_tokens=115),
                cost_usd=0.001,
            )
        ]
    )
    mgr = HarnessToolManager(
        business_registry=AgentToolRegistry(orders_db_path=db_path),
        orders_db_path=db_path,
        sandbox=CodeSandbox(workdir=tmp_path / "wd", backend="isolated_python_dev_only", allow_insecure_dev_fallback=True),
    )
    hres = run_harness_loop(
        client=resume_client,
        tool_manager=mgr,
        config=HarnessConfig(
            session_id=session_id,
            resume=True,
            sessions_root=sessions_root,
            sandbox_workdir=tmp_path / "wd",
        ),
    )
    assert hres.agent_result.completed_cleanly is True
    assert "ORD-2026-1008" in hres.agent_result.final_answer
    events = store.read_events()
    assert any(ev.get("event") == "tool_result" and ev.get("tool_call_id") == "call_mid" for ev in events)
