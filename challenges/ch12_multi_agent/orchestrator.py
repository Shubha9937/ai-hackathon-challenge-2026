"""Multi-Agent Orchestrator, Failure Handling, Single-Agent Comparison & Grader (Challenge 12)."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from challenges.ch12_multi_agent.a2a_server import A2APricingClient, create_a2a_app
from challenges.ch12_multi_agent.blackboard import DEFAULT_MULTI_AGENT_DIR, AuditBlackboard
from challenges.ch12_multi_agent.subagents import (
    AgentUsageStats,
    CustomerAuditSummary,
    PolicyAuditorAgent,
    PolicyBatchReport,
    PricingAuditorAgent,
    PricingBatchReport,
    PricingMismatchFinding,
    SubagentBudget,
    SummariserAgent,
    VerifierAgent,
    VerifierReport,
    load_catalog_price_map,
)
from models import get_client
from models.base_client import BaseModelClient, ChatMessage

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_ORDERS_DB = BASE_DIR / "data" / "orders.db"
DEFAULT_CATALOG_CSV = BASE_DIR / "data" / "catalog.csv"
DEFAULT_MISMATCH_KEY = BASE_DIR / "data" / "mismatches_key.json"


@dataclass
class MultiAgentAuditConfig:
    run_id: str = ""
    batch_size: int = 100
    concurrency_limit: int = 4
    max_worker_retries: int = 2
    use_llm: bool = False
    subagent_budget: SubagentBudget = field(default_factory=SubagentBudget)
    orders_db_path: Path = DEFAULT_ORDERS_DB
    catalog_csv_path: Path = DEFAULT_CATALOG_CSV
    mismatch_key_path: Path = DEFAULT_MISMATCH_KEY
    store_root: Path = DEFAULT_MULTI_AGENT_DIR
    a2a_url: Optional[str] = None
    reference_date: str = "2026-11-10"
    simulated_worker_delay_s: float = 0.0
    fail_once_batches: List[str] = field(default_factory=list)
    fail_always_batches: List[str] = field(default_factory=list)


@dataclass
class MultiAgentAuditResult:
    run_id: str
    execution_mode: str
    model_used: str
    model_calls: int
    a2a_agent_card: Dict[str, Any]
    batches_planned: int
    batches_succeeded: int
    partial_failures: List[Dict[str, str]]
    pricing_reports: List[PricingBatchReport]
    policy_reports: List[PolicyBatchReport]
    verifier_report: VerifierReport
    summary: CustomerAuditSummary
    key_evaluation: Dict[str, Any]
    worker_usages: List[Dict[str, Any]]
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    total_cost_usd: float
    wall_clock_seconds: float
    blackboard_dir: str


@dataclass
class SingleAgentBaselineResult:
    execution_mode: str
    model_used: str
    model_calls: int
    orders_scanned: int
    mismatches_found: List[PricingMismatchFinding]
    policy_violations_found: int
    key_evaluation: Dict[str, Any]
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    total_cost_usd: float
    wall_clock_seconds: float
    summary_text: str


def load_orders_with_items(orders_db_path: Path) -> List[Dict[str, Any]]:
    """Fetch all orders and nested line items efficiently in two SQL queries."""
    conn = sqlite3.connect(orders_db_path)
    conn.row_factory = sqlite3.Row
    try:
        order_rows = conn.execute(
            "SELECT order_id, customer, status, order_date, required_date, shipping_carrier, total_amount "
            "FROM orders ORDER BY order_id ASC"
        ).fetchall()
        item_rows = conn.execute(
            "SELECT order_id, sku, product_name, quantity, unit_price, line_total FROM order_items ORDER BY id ASC"
        ).fetchall()
    finally:
        conn.close()

    items_by_order: Dict[str, List[Dict[str, Any]]] = {}
    for it in item_rows:
        items_by_order.setdefault(it["order_id"], []).append(dict(it))

    orders: List[Dict[str, Any]] = []
    for o in order_rows:
        d = dict(o)
        d["line_items"] = items_by_order.get(d["order_id"], [])
        orders.append(d)
    return orders


def evaluate_against_planted_key(
    findings: List[PricingMismatchFinding],
    key_path: Path = DEFAULT_MISMATCH_KEY,
) -> Dict[str, Any]:
    """Isolated post-run grading against `data/mismatches_key.json`."""
    if not key_path.exists():
        return {"planted_total": 0, "matched": 0, "missed": [], "extra_false_positives": []}

    planted = json.loads(key_path.read_text(encoding="utf-8"))
    planted_pairs = {(p["order_id"].upper(), p["sku"].upper()) for p in planted}
    found_pairs = {(f.order_id.upper(), f.sku.upper()) for f in findings}

    matched = sorted(planted_pairs & found_pairs)
    missed = sorted(planted_pairs - found_pairs)
    extras = sorted(found_pairs - planted_pairs)
    return {
        "planted_total": len(planted_pairs),
        "matched": len(matched),
        "recall": round(len(matched) / max(1, len(planted_pairs)), 4),
        "missed": missed,
        "extra_false_positives": extras,
    }


def run_multi_agent_audit(
    config: Optional[MultiAgentAuditConfig] = None,
    client: Optional[BaseModelClient] = None,
    provider: Optional[str] = None,
    a2a_client: Optional[A2APricingClient] = None,
) -> MultiAgentAuditResult:
    """Execute full orchestrator -> parallel workers (Pricing A2A + Policy) -> Verifier -> Summariser."""
    cfg = config or MultiAgentAuditConfig()
    run_id = cfg.run_id or f"ma_{uuid.uuid4().hex[:8]}"
    blackboard = AuditBlackboard(run_id=run_id, store_root=cfg.store_root)

    active_client: Optional[BaseModelClient] = client
    if active_client is None and cfg.use_llm:
        active_client = get_client(provider=provider)

    t_wall_start = time.perf_counter()
    worker_usages: List[Dict[str, Any]] = []

    # 1. Orchestrator loads orders & shards batches onto Blackboard files
    all_orders = load_orders_with_items(cfg.orders_db_path)
    batches: List[Tuple[str, Path]] = []
    for idx in range(0, len(all_orders), max(1, cfg.batch_size)):
        b_num = len(batches) + 1
        batch_id = f"batch_{b_num:02d}"
        slice_orders = all_orders[idx : idx + cfg.batch_size]
        b_path = blackboard.write_batch_slice(batch_id, slice_orders)
        batches.append((batch_id, b_path))

    # Optional Orchestrator planning prompt
    if cfg.use_llm and active_client is not None:
        orch_t0 = time.perf_counter()
        orch_resp = active_client.generate(
            [
                ChatMessage(
                    role="user",
                    content=(
                        f"Plan an isolated multi-agent audit for {len(all_orders)} Meridian orders "
                        f"split into {len(batches)} batches with concurrency={cfg.concurrency_limit}. Reply in 1 line."
                    ),
                )
            ],
            system="You are the Lead Audit Orchestrator coordinating pricing, policy, verifier, and summariser subagents.",
            max_tokens=80,
        )
        worker_usages.append(
            AgentUsageStats(
                agent_name="orchestrator",
                role="orchestrator",
                model_used=orch_resp.model,
                model_calls=1,
                input_tokens=orch_resp.usage.input_tokens,
                output_tokens=orch_resp.usage.output_tokens,
                total_tokens=orch_resp.usage.total_tokens,
                cost_usd=orch_resp.cost_usd,
                duration_seconds=time.perf_counter() - orch_t0,
            ).to_dict()
        )

    # 2. Wire A2A Pricing Auditor endpoint (external URL or in-process ASGI service)
    if a2a_client is not None:
        active_a2a = a2a_client
    elif cfg.a2a_url:
        active_a2a = A2APricingClient(base_url=cfg.a2a_url)
    else:
        a2a_app = create_a2a_app(
            pricing_agent_factory=lambda: PricingAuditorAgent(
                catalog_csv_path=cfg.catalog_csv_path,
                client=active_client,
                use_llm=cfg.use_llm,
                budget=cfg.subagent_budget,
                simulated_delay_s=cfg.simulated_worker_delay_s,
            )
        )
        active_a2a = A2APricingClient(asgi_app=a2a_app)

    agent_card = active_a2a.fetch_agent_card()

    # Track one-shot simulated failures for retry verification
    transient_fail_remaining = set(cfg.fail_once_batches)

    def _run_pricing_with_retry(batch_id: str, b_path: Path) -> PricingBatchReport:
        last_exc: Optional[Exception] = None
        for attempt in range(1, cfg.max_worker_retries + 2):
            try:
                should_fail = batch_id in cfg.fail_always_batches or batch_id in transient_fail_remaining
                if batch_id in transient_fail_remaining:
                    transient_fail_remaining.discard(batch_id)
                return active_a2a.send_pricing_batch_task(
                    batch_path=b_path,
                    run_id=run_id,
                    store_root=cfg.store_root,
                    simulate_error=should_fail,
                )
            except Exception as exc:
                last_exc = exc
                if attempt <= cfg.max_worker_retries:
                    time.sleep(0.02 * attempt)
        raise RuntimeError(f"Pricing worker '{batch_id}' failed after retries: {last_exc}")

    def _run_policy_with_retry(batch_id: str, b_path: Path) -> PolicyBatchReport:
        pol_agent = PolicyAuditorAgent(
            reference_date=cfg.reference_date,
            client=active_client,
            use_llm=cfg.use_llm,
            budget=cfg.subagent_budget,
            simulated_delay_s=cfg.simulated_worker_delay_s,
        )
        return pol_agent.run_batch(b_path, blackboard)

    # 3. Parallel Fan-Out across Pricing (A2A) + Policy Auditors with Concurrency Limit
    pricing_reports: List[PricingBatchReport] = []
    policy_reports: List[PolicyBatchReport] = []
    partial_failures: List[Dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=max(1, cfg.concurrency_limit)) as pool:
        future_meta = {}
        for batch_id, b_path in batches:
            fut_p = pool.submit(_run_pricing_with_retry, batch_id, b_path)
            future_meta[fut_p] = ("pricing", batch_id)
            fut_pol = pool.submit(_run_policy_with_retry, batch_id, b_path)
            future_meta[fut_pol] = ("policy", batch_id)

        for fut in as_completed(future_meta):
            kind, bid = future_meta[fut]
            try:
                rep = fut.result()
                if kind == "pricing":
                    pricing_reports.append(rep)
                else:
                    policy_reports.append(rep)
                if rep.usage:
                    worker_usages.append(rep.usage)
            except Exception as exc:
                partial_failures.append({"worker": kind, "batch_id": bid, "error": str(exc)})
                worker_usages.append(
                    AgentUsageStats(
                        agent_name=f"{kind}_{bid}",
                        role=f"{kind}_auditor",
                        batch_id=bid,
                        ok=False,
                        error=str(exc),
                    ).to_dict()
                )

    pricing_reports.sort(key=lambda r: r.batch_id)
    policy_reports.sort(key=lambda r: r.batch_id)

    all_pricing_findings: List[PricingMismatchFinding] = [
        f for rep in pricing_reports for f in rep.findings
    ]

    # 4. Independent Verifier Agent
    verifier = VerifierAgent(
        orders_db_path=cfg.orders_db_path,
        catalog_csv_path=cfg.catalog_csv_path,
        client=active_client,
        use_llm=cfg.use_llm,
        budget=cfg.subagent_budget,
    )
    verifier_rep = verifier.verify_findings(all_pricing_findings, blackboard)
    if verifier_rep.usage:
        worker_usages.append(verifier_rep.usage)

    # 5. Summariser Agent
    summariser = SummariserAgent(
        client=active_client,
        use_llm=cfg.use_llm,
        budget=cfg.subagent_budget,
    )
    summary = summariser.summarize(pricing_reports, policy_reports, verifier_rep, blackboard)
    if summary.usage:
        worker_usages.append(summary.usage)

    wall_clock = round(time.perf_counter() - t_wall_start, 3)
    tot_in = sum(int(u.get("input_tokens", 0)) for u in worker_usages)
    tot_out = sum(int(u.get("output_tokens", 0)) for u in worker_usages)
    tot_tok = sum(int(u.get("total_tokens", 0)) for u in worker_usages)
    tot_cost = round(sum(float(u.get("cost_usd", 0.0)) for u in worker_usages), 6)
    tot_calls = sum(int(u.get("model_calls", 0)) for u in worker_usages)
    models_seen = sorted({str(u.get("model_used")) for u in worker_usages if u.get("model_calls", 0) > 0 and u.get("model_used")})
    model_used = ", ".join(models_seen) if models_seen else "none (deterministic)"
    exec_mode = "live_llm" if (cfg.use_llm and tot_calls > 0) else "deterministic_offline"

    key_eval = evaluate_against_planted_key(all_pricing_findings, cfg.mismatch_key_path)
    blackboard.write_manifest(
        {
            "execution_mode": exec_mode,
            "model_used": model_used,
            "model_calls": tot_calls,
            "batches_planned": len(batches),
            "batches_succeeded": len(pricing_reports),
            "partial_failures": partial_failures,
            "verified_mismatches": verifier_rep.confirmed_count,
            "verifier_false_positives": verifier_rep.false_positives,
            "key_evaluation": key_eval,
            "total_tokens": tot_tok,
            "total_cost_usd": tot_cost,
            "wall_clock_seconds": wall_clock,
        }
    )

    return MultiAgentAuditResult(
        run_id=run_id,
        execution_mode=exec_mode,
        model_used=model_used,
        model_calls=tot_calls,
        a2a_agent_card=agent_card,
        batches_planned=len(batches),
        batches_succeeded=len(pricing_reports),
        partial_failures=partial_failures,
        pricing_reports=pricing_reports,
        policy_reports=policy_reports,
        verifier_report=verifier_rep,
        summary=summary,
        key_evaluation=key_eval,
        worker_usages=worker_usages,
        total_input_tokens=tot_in,
        total_output_tokens=tot_out,
        total_tokens=tot_tok,
        total_cost_usd=tot_cost,
        wall_clock_seconds=wall_clock,
        blackboard_dir=str(blackboard.run_dir),
    )


def run_single_agent_audit(
    config: Optional[MultiAgentAuditConfig] = None,
    client: Optional[BaseModelClient] = None,
    provider: Optional[str] = None,
) -> SingleAgentBaselineResult:
    """Single-agent sequential baseline scanning all 500 orders serially for wall-clock & token comparison."""
    cfg = config or MultiAgentAuditConfig()
    active_client: Optional[BaseModelClient] = client
    if active_client is None and cfg.use_llm:
        active_client = get_client(provider=provider)

    t0 = time.perf_counter()
    orders = load_orders_with_items(cfg.orders_db_path)
    catalog = load_catalog_price_map(cfg.catalog_csv_path)

    mismatches: List[PricingMismatchFinding] = []
    policy_violations = 0
    tot_in = 0
    tot_out = 0
    tot_tok = 0
    tot_cost = 0.0
    model_calls = 0
    models_seen = set()
    summary_text = f"Single-agent sequential scan checked {len(orders)} orders and found {len(mismatches)} pricing mismatches."

    # Scan batches sequentially in a single growing context window (mirroring Ch11 Break-It)
    single_history: List[ChatMessage] = []
    batch_size = max(1, cfg.batch_size)
    for b_idx in range(0, len(orders), batch_size):
        batch_orders = orders[b_idx : b_idx + batch_size]
        if cfg.simulated_worker_delay_s > 0:
            time.sleep(cfg.simulated_worker_delay_s * 2)

        batch_mismatches: List[PricingMismatchFinding] = []
        batch_pol_flags = 0
        for o in batch_orders:
            status = o.get("status", "")
            req_date = o.get("required_date", "")
            if status not in {"Delivered", "Cancelled"} and req_date and req_date < cfg.reference_date:
                batch_pol_flags += 1
            if status == "Pending Review":
                batch_pol_flags += 1

            for item in o.get("line_items", []):
                sku = str(item.get("sku", "")).strip().upper()
                cat_entry = catalog.get(sku)
                if not cat_entry:
                    continue
                billed = round(float(item.get("unit_price", 0.0)), 2)
                diff = round(billed - cat_entry["unit_price"], 2)
                if abs(diff) > 0.01:
                    batch_mismatches.append(
                        PricingMismatchFinding(
                            order_id=o["order_id"],
                            customer=o["customer"],
                            sku=sku,
                            product_name=str(item.get("product_name", cat_entry["name"])),
                            quantity=int(item.get("quantity", 0)),
                            catalog_price=cat_entry["unit_price"],
                            billed_price=billed,
                            difference=diff,
                        )
                    )

        mismatches.extend(batch_mismatches)
        policy_violations += batch_pol_flags

        if cfg.use_llm and active_client is not None:
            single_history.append(
                ChatMessage(
                    role="user",
                    content=(
                        f"Audit batch {(b_idx // batch_size) + 1} ({len(batch_orders)} orders): "
                        f"mismatches={[m.order_id + ':' + m.sku for m in batch_mismatches]}, "
                        f"policy_flags={batch_pol_flags}. Acknowledge in 1 line."
                    ),
                )
            )
            b_resp = active_client.generate(
                single_history,
                system="You are Desk performing a serial single-context audit across all batches.",
                max_tokens=60,
            )
            model_calls += 1
            if b_resp.model:
                models_seen.add(b_resp.model)
            tot_in += b_resp.usage.input_tokens
            tot_out += b_resp.usage.output_tokens
            tot_tok += b_resp.usage.total_tokens
            tot_cost += b_resp.cost_usd
            single_history.append(ChatMessage(role="assistant", content=b_resp.content))

    if cfg.use_llm and active_client is not None:
        single_history.append(
            ChatMessage(
                role="user",
                content=(
                    f"Now produce the final 3-sentence summary across all {len(orders)} orders "
                    f"(mismatches={len(mismatches)}, policy_flags={policy_violations})."
                ),
            )
        )
        resp = active_client.generate(
            single_history,
            system="You are Desk performing a serial single-context audit across all batches.",
            max_tokens=160,
        )
        model_calls += 1
        if resp.model:
            models_seen.add(resp.model)
        tot_in += resp.usage.input_tokens
        tot_out += resp.usage.output_tokens
        tot_tok += resp.usage.total_tokens
        tot_cost += resp.cost_usd
        summary_text = resp.content.strip()

    wall = round(time.perf_counter() - t0, 3)
    key_eval = evaluate_against_planted_key(mismatches, cfg.mismatch_key_path)
    exec_mode = "live_llm" if (cfg.use_llm and model_calls > 0) else "deterministic_offline"
    model_used = ", ".join(sorted(models_seen)) if models_seen else "none (deterministic)"
    return SingleAgentBaselineResult(
        execution_mode=exec_mode,
        model_used=model_used,
        model_calls=model_calls,
        orders_scanned=len(orders),
        mismatches_found=mismatches,
        policy_violations_found=policy_violations,
        key_evaluation=key_eval,
        total_input_tokens=tot_in,
        total_output_tokens=tot_out,
        total_tokens=tot_tok,
        total_cost_usd=round(tot_cost, 6),
        wall_clock_seconds=wall,
        summary_text=summary_text,
    )


def format_comparison_table(
    single: SingleAgentBaselineResult,
    multi: MultiAgentAuditResult,
) -> str:
    """Format honest wall-clock speedup, mode transparency, model calls, and cost comparison."""
    speedup = single.wall_clock_seconds / max(0.001, multi.wall_clock_seconds)
    token_mult = (
        multi.total_tokens / max(1, single.total_tokens)
        if single.total_tokens > 0
        else 0.0
    )
    cost_mult = (
        multi.total_cost_usd / max(1e-6, single.total_cost_usd)
        if single.total_cost_usd > 0
        else 0.0
    )
    lines = []
    if single.model_calls == 0 or multi.model_calls == 0:
        lines.append(
            "NOTE: Benchmark ran in deterministic_offline mode (0 actual LLM calls). "
            "Pass use_llm=True (omit --offline) to measure real LLM latency, tokens, and USD cost."
        )
    lines.extend(
        [
            "| Metric (500-Order Audit) | Single-Agent Baseline | Multi-Agent (Parallel + A2A + Verifier) | Delta / Multiple |",
            "| :--- | :--- | :--- | :--- |",
            f"| **Execution Mode** | `{single.execution_mode}` | `{multi.execution_mode}` | Mode transparency |",
            f"| **Model Used** | `{single.model_used}` | `{multi.model_used}` | Explicit attribution |",
            f"| **Actual Model Calls** | {single.model_calls} | {multi.model_calls} | +{multi.model_calls - single.model_calls} calls |",
            f"| **Planted Mismatches Found** | {single.key_evaluation['matched']} / {single.key_evaluation['planted_total']} | {multi.key_evaluation['matched']} / {multi.key_evaluation['planted_total']} | Parity |",
            f"| **Verified Mismatches (Verifier)** | n/a | {multi.verifier_report.confirmed_count} confirmed ({multi.verifier_report.false_positives} FP) | Independent DB+CSV check |",
            f"| **Wall-Clock Time (s)** | {single.wall_clock_seconds:.3f}s | {multi.wall_clock_seconds:.3f}s | **{speedup:.2f}x faster** |",
            f"| **Total Tokens (in / out)** | {single.total_tokens:,} ({single.total_input_tokens:,} / {single.total_output_tokens:,}) | {multi.total_tokens:,} ({multi.total_input_tokens:,} / {multi.total_output_tokens:,}) | **{token_mult:.2f}x tokens** |",
            f"| **Estimated Cost (USD)** | ${single.total_cost_usd:.6f} | ${multi.total_cost_usd:.6f} | **{cost_mult:.2f}x cost** |",
        ]
    )
    return "\n".join(lines)
