"""Tests for Challenge 12: Multi-Agent Systems, A2A Service, Verifier & Cost/Time Tradeoffs."""

from pathlib import Path
import socket
import threading
import time

import httpx
import uvicorn

from challenges.ch12_multi_agent.a2a_server import A2APricingClient, create_a2a_app
from challenges.ch12_multi_agent.blackboard import AuditBlackboard
from challenges.ch12_multi_agent.orchestrator import (
    MultiAgentAuditConfig,
    format_comparison_table,
    run_multi_agent_audit,
    run_single_agent_audit,
)
from challenges.ch12_multi_agent.subagents import (
    PricingAuditorAgent,
    PricingMismatchFinding,
    SubagentBudget,
    VerifierAgent,
)
from models.base_client import ModelResponse, TokenUsage


class DeterministicMockAgentLLM:
    """Mock LLM tracking token multiples across single-agent vs multi-agent prompts."""

    provider_name = "mock"
    model_name = "mock-multi-agent"

    def __init__(self, delay_s: float = 0.02):
        self.delay_s = delay_s
        self.calls = 0

    def generate(self, messages, system=None, max_tokens=200, **kwargs) -> ModelResponse:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        self.calls += 1
        in_tok = max(80, len((system or "") + messages[0].content) // 4)
        out_tok = 40
        cost = (in_tok * 2.5 + out_tok * 10.0) / 1_000_000.0
        return ModelResponse(
            content="Verified concise summary from isolated subagent context.",
            model=self.model_name,
            provider=self.provider_name,
            usage=TokenUsage(input_tokens=in_tok, output_tokens=out_tok, total_tokens=in_tok + out_tok),
            cost_usd=cost,
        )


def test_multi_agent_finds_all_10_planted_mismatches_and_verifier_catches_false_positive(tmp_path: Path):
    cfg = MultiAgentAuditConfig(
        run_id="test_10_of_10",
        batch_size=100,
        concurrency_limit=4,
        use_llm=False,
        store_root=tmp_path / "store",
    )
    res = run_multi_agent_audit(cfg)

    assert res.batches_planned == 5
    assert res.batches_succeeded == 5
    assert res.key_evaluation["planted_total"] == 10
    assert res.key_evaluation["matched"] == 10
    assert res.key_evaluation["recall"] == 1.0
    assert res.verifier_report.confirmed_count == 10
    assert res.verifier_report.false_positives == 0
    assert Path(res.summary.artifact_path).exists()

    # Confirm Verifier independently rejects a fabricated false-positive finding
    bb = AuditBlackboard(run_id="test_fp", store_root=tmp_path / "store")
    verifier = VerifierAgent()
    fake = PricingMismatchFinding(
        order_id="ORD-2026-1000",
        customer="Metro Wastewater Authority",
        sku="MS-NONEXISTENT-9999",
        product_name="Imaginary Part",
        quantity=1,
        catalog_price=10.0,
        billed_price=99.0,
        difference=89.0,
    )
    vrep = verifier.verify_findings([fake], bb)
    assert vrep.confirmed_count == 0
    assert vrep.false_positives == 1


def test_a2a_agent_card_and_live_http_server_round_trip(tmp_path: Path):
    # Bind an ephemeral localhost port for a genuine uvicorn HTTP A2A round trip
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    app = create_a2a_app(
        pricing_agent_factory=lambda: PricingAuditorAgent(use_llm=False),
        base_url=f"http://127.0.0.1:{port}",
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait until server starts accepting connections
    for _ in range(40):
        try:
            with httpx.Client(timeout=1.0) as c:
                r = c.get(f"http://127.0.0.1:{port}/.well-known/agent-card.json")
                if r.status_code == 200:
                    break
        except Exception:
            time.sleep(0.05)

    try:
        client = A2APricingClient(base_url=f"http://127.0.0.1:{port}")
        card = client.fetch_agent_card()
        assert card["name"] == "Meridian Pricing Auditor Agent"
        assert card["skills"][0]["id"] == "audit-order-batch-pricing"

        res = run_multi_agent_audit(
            MultiAgentAuditConfig(
                run_id="live_tcp_a2a",
                batch_size=125,
                concurrency_limit=4,
                use_llm=False,
                store_root=tmp_path / "a2a_store",
                a2a_url=f"http://127.0.0.1:{port}",
            ),
            a2a_client=client,
        )
        assert res.key_evaluation["matched"] == 10
        assert res.batches_planned == 4
        assert res.batches_succeeded == 4
    finally:
        server.should_exit = True
        thread.join(timeout=3)


def test_worker_retry_and_graceful_partial_failure_handling(tmp_path: Path):
    # batch_01 fails once -> recovers via retry; batch_05 fails permanently -> partial report survives
    cfg = MultiAgentAuditConfig(
        run_id="retry_and_partial",
        batch_size=100,
        concurrency_limit=4,
        max_worker_retries=1,
        use_llm=False,
        store_root=tmp_path / "fail_store",
        fail_once_batches=["batch_01"],
        fail_always_batches=["batch_05"],
    )
    res = run_multi_agent_audit(cfg)
    assert res.batches_planned == 5
    assert res.batches_succeeded == 4
    assert len(res.partial_failures) == 1
    assert res.partial_failures[0]["batch_id"] == "batch_05"


def test_subagent_budget_enforcement(tmp_path: Path):
    tight_budget = SubagentBudget(max_tokens=10, max_cost_usd=0.00001)
    mock_llm = DeterministicMockAgentLLM(delay_s=0.0)
    agent = PricingAuditorAgent(client=mock_llm, use_llm=True, budget=tight_budget)
    bb = AuditBlackboard(run_id="budget_test", store_root=tmp_path / "b_store")
    bpath = bb.write_batch_slice("batch_01", [])
    try:
        agent.run_batch(bpath, bb)
        assert False, "Expected budget error"
    except RuntimeError as exc:
        assert "exceeded budget" in str(exc)


def test_single_vs_multi_agent_wall_clock_speedup_and_token_multiple(tmp_path: Path):
    mock_llm = DeterministicMockAgentLLM(delay_s=0.04)
    cfg = MultiAgentAuditConfig(
        run_id="bench_cmp",
        batch_size=100,
        concurrency_limit=4,
        use_llm=True,
        simulated_worker_delay_s=0.03,
        store_root=tmp_path / "cmp_store",
    )
    single = run_single_agent_audit(cfg, client=mock_llm)
    multi = run_multi_agent_audit(cfg, client=mock_llm)

    assert single.key_evaluation["matched"] == 10
    assert multi.key_evaluation["matched"] == 10
    # Parallel execution with concurrency=4 clearly beats serial single-agent delay
    assert multi.wall_clock_seconds < single.wall_clock_seconds
    # Multi-agent spawns isolated prompts per worker + verifier + summariser -> higher token multiple
    assert multi.total_tokens > single.total_tokens * 2

    table = format_comparison_table(single, multi)
    assert "faster" in table
    assert "tokens" in table
    assert single.execution_mode == "live_llm"
    assert multi.execution_mode == "live_llm"
    assert single.model_used == "mock-multi-agent"
    assert multi.model_used == "mock-multi-agent"
    assert single.model_calls == 6  # 5 batches + 1 summary
    assert multi.model_calls == 13  # 1 orch + 5 pricing + 5 policy + 1 verifier + 1 summariser
    assert "Actual Model Calls" in table
    assert "Verified Mismatches" in table

    # Deterministic offline mode (use_llm=False) MUST report 0 model calls and mode warning
    det_cfg = MultiAgentAuditConfig(
        run_id="bench_det",
        batch_size=100,
        concurrency_limit=4,
        use_llm=False,
        store_root=tmp_path / "det_store",
    )
    det_single = run_single_agent_audit(det_cfg)
    det_multi = run_multi_agent_audit(det_cfg)
    assert det_single.execution_mode == "deterministic_offline"
    assert det_multi.execution_mode == "deterministic_offline"
    assert det_single.model_calls == 0 and det_multi.model_calls == 0
    assert det_single.model_used == "none (deterministic)"
    det_table = format_comparison_table(det_single, det_multi)
    assert "deterministic_offline mode (0 actual LLM calls)" in det_table
