"""Acceptance tests for Challenge 9: Context Engineering and Memory."""

import json
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from challenges.ch09_context_memory.agent import (
    CONTEXT_SYSTEM_PROMPT,
    run_60_step_benchmark,
    run_context_agent_loop,
)
from challenges.ch09_context_memory.budget import BudgetMeter
from challenges.ch09_context_memory.compactor import ContextCompactor, SessionScratchpad
from challenges.ch09_context_memory.desk import main
from challenges.ch09_context_memory.hygiene import ReadArtifactArgs, ToolResultHygiene
from challenges.ch09_context_memory.memory_store import CustomerMemoryStore
from challenges.ch09_context_memory.tool_loader import DynamicToolManager
from challenges.ch07_agent_loop.agent import AgentConfig
from models import ChatMessage, ModelResponse, TokenUsage, ToolCall, ToolDefinition


# -----------------------------------------------------------------------------
# 1. Budget Meter & Cost Table Tests
# -----------------------------------------------------------------------------

def test_budget_meter_breakdown_and_comparison():
    meter = BudgetMeter(input_cost_per_mtok=2.50, output_cost_per_mtok=10.00)
    tools = [
        ToolDefinition(
            name="search_tools",
            description="Search tools on demand",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}},
        )
    ]
    msgs = [
        ChatMessage(role="user", content="Check order ORD-2026-1008"),
        ChatMessage(role="tool", content='{"ok": true, "status": "In Transit"}', tool_call_id="c1"),
    ]
    snap = meter.measure_prompt(step=1, system_prompt="You are Desk.", active_tools=tools, messages=msgs)
    assert snap.system_tokens > 0
    assert snap.tool_defs_tokens > 0
    assert snap.history_tokens > 0
    assert snap.tool_results_tokens > 0
    assert snap.estimated_total_prompt_tokens == (
        snap.system_tokens + snap.tool_defs_tokens + snap.history_tokens + snap.tool_results_tokens
    )

    meter.record_step(snap, actual_input_tokens=500, actual_output_tokens=50, cached_tokens=200, cost_usd=0.0015)
    comp = meter.build_before_after_comparison(naive_all_tools_tokens=11000)
    assert comp["steps"] == 1
    assert comp["total_cached_tokens"] == 200
    assert comp["engineered_total_cost_usd"] < comp["naive_total_cost_usd"]

    table = meter.format_before_after_table(comp)
    assert "Before (Unbounded Ch8)" in table
    assert "After (Engineered Ch9)" in table


# -----------------------------------------------------------------------------
# 2. Tool-Result Hygiene & Pagination Tests
# -----------------------------------------------------------------------------

def test_hygiene_truncates_and_paginates(tmp_path: Path):
    hygiene = ToolResultHygiene(artifacts_dir=tmp_path / "artifacts", max_inline_chars=120, preview_chars=40)

    # Small payload passes straight through
    small = '{"ok": true, "stock": 42}'
    assert hygiene.process_output("check_stock", small) == small

    # Large payload spills to artifact file and returns handle
    large = "ROW_DATA_" * 60  # 540 chars
    cleaned = hygiene.process_output("search_catalog", large)
    data = json.loads(cleaned)
    assert data["truncated"] is True
    handle = data["handle"]
    assert (tmp_path / "artifacts" / handle).exists()

    # Paginate slice 1
    page1 = hygiene.read_artifact(ReadArtifactArgs(handle=handle, offset=0, limit=200))
    assert page1["ok"] is True
    assert page1["returned_chars"] == 200
    assert page1["has_more"] is True
    assert page1["next_offset"] == 200

    # Paginate slice 2
    page2 = hygiene.read_artifact(ReadArtifactArgs(handle=handle, offset=200, limit=400))
    assert page2["ok"] is True
    assert page2["has_more"] is False
    assert page1["content"] + page2["content"] == large

    # Missing handle error
    missing = hygiene.read_artifact(ReadArtifactArgs(handle="nonexistent.txt"))
    assert missing["ok"] is False


# -----------------------------------------------------------------------------
# 3. Compactor & Scratchpad (`notes.md`) Tests
# -----------------------------------------------------------------------------

def test_compactor_preserves_goal_ids_and_rereads_scratchpad(tmp_path: Path):
    pad = SessionScratchpad(session_id="test_sess", sessions_dir=tmp_path / "sessions")
    pad.write("Step-1 Rule: Always prioritize FedEx Freight for Apex.", mode="overwrite")

    compactor = ContextCompactor(threshold_tokens=150, keep_recent_messages=2)
    msgs = [
        ChatMessage(role="user", content="Goal: Audit ORD-2026-1489 and SKU MS-VLV-0200."),
        ChatMessage(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="c1", name="get_order", arguments={"order_id": "ORD-2026-1489"})],
        ),
        ChatMessage(
            role="tool",
            content="Order ORD-2026-1489 large payload " + ("X" * 500),
            tool_call_id="c1",
            tool_name="get_order",
        ),
        ChatMessage(role="assistant", content="Checked ORD-2026-1489 and noted status Pending Review."),
        ChatMessage(role="user", content="Now check MS-VLV-0200."),
        ChatMessage(role="assistant", content="Checking stock for MS-VLV-0200 now."),
    ]

    compacted, did_compact = compactor.compact_if_needed(
        messages=msgs,
        original_goal="Audit ORD-2026-1489 and obey Step-1 rule MERIDIAN-99.",
        scratchpad=pad,
    )
    assert did_compact is True
    assert len(compacted) == 3  # 1 summary message + 2 recent messages
    summary = compacted[0].content
    assert "[COMPACTED MEMORY SUMMARY #1]" in summary
    assert "MERIDIAN-99" in summary
    assert "ORD-2026-1489" in summary
    assert "MS-VLV-0200" in summary
    assert "RE-READ SCRATCHPAD (notes.md)" in summary
    assert "Always prioritize FedEx Freight" in summary
    assert "Tool result cleared: get_order (OK)" in summary


# -----------------------------------------------------------------------------
# 4. Per-Customer Long-Term Memory & Secret Guard Tests
# -----------------------------------------------------------------------------

def test_customer_memory_persistence_relevance_and_secret_guard(tmp_path: Path):
    store = CustomerMemoryStore(customers_dir=tmp_path / "customers")

    # Write durable courier preference ("Yesterday's session")
    w = store.write_memory("Apex Industrial Corp", "preferred_courier", "Estes Express Liftgate Only")
    assert w["ok"] is True

    # Write another unrelated customer
    store.write_memory("Vortex Energy Systems", "preferred_courier", "FedEx Priority")

    # Simulate restart: fresh CustomerMemoryStore pointing to same directory ("Today's session")
    reloaded_store = CustomerMemoryStore(customers_dir=tmp_path / "customers")
    r = reloaded_store.read_memory("Apex")
    assert r["found"] is True
    assert r["facts"]["preferred_courier"] == "Estes Express Liftgate Only"

    # Update fact
    u = reloaded_store.update_memory("Apex Industrial Corp", "preferred_courier", "Old Dominion Freight Line")
    assert u["ok"] is True
    assert u["old_value"] == "Estes Express Liftgate Only"
    assert reloaded_store.read_memory("Apex")["facts"]["preferred_courier"] == "Old Dominion Freight Line"

    # Relevance lookup retrieves ONLY Apex when query mentions Apex (never dumps Vortex)
    hits = reloaded_store.retrieve_relevant_memories("Prepare shipping quote for Apex Industrial Corp")
    assert len(hits) == 1
    assert hits[0]["customer"] == "Apex Industrial Corp"

    # Stretch rule: secrets/PII must NEVER be stored
    assert reloaded_store.write_memory("Apex", "contact_ssn", "123-45-6789")["ok"] is False
    assert reloaded_store.write_memory("Apex", "corp_card", "4111-2222-3333-4444")["ok"] is False
    assert reloaded_store.write_memory("Apex", "openai_token", "sk-1234567890abcdef1234567890")["ok"] is False
    assert reloaded_store.write_memory("Apex", "portal_password", "supersecret")["ok"] is False


# -----------------------------------------------------------------------------
# 5. Tools-on-Demand Loader Tests
# -----------------------------------------------------------------------------

def test_tools_on_demand_activation(tmp_path: Path):
    mgr = DynamicToolManager(
        hygiene=ToolResultHygiene(artifacts_dir=tmp_path / "art"),
        scratchpad=SessionScratchpad("t", tmp_path / "sess"),
        memory_store=CustomerMemoryStore(tmp_path / "cust"),
    )
    initial_names = {t.name for t in mgr.get_active_tool_definitions()}
    assert "search_tools" in initial_names
    assert "get_order" not in initial_names
    assert "check_stock" not in initial_names

    log = mgr.execute_tool_call(
        ToolCall(id="st1", name="search_tools", arguments={"query": "order stock"})
    )
    assert log.ok is True
    after_names = {t.name for t in mgr.get_active_tool_definitions()}
    assert "get_order" in after_names or "search_orders" in after_names
    assert "check_stock" in after_names


# -----------------------------------------------------------------------------
# 6. 60-Step Benchmark, Cross-Session Agent & CLI Tests
# -----------------------------------------------------------------------------

def test_60_step_benchmark_flat_tokens_and_step1_obedience(tmp_path: Path):
    res = run_60_step_benchmark(tmp_dir=tmp_path, step1_token_code="MERIDIAN-STEP1-ALPHA")
    ar = res.agent_result

    assert ar.completed_cleanly is True
    assert ar.steps_taken == 60
    assert res.compactions_performed >= 2
    assert "MERIDIAN-STEP1-ALPHA" in ar.final_answer

    # Tokens at step 50 remain flat (~3.4k) instead of climbing linearly (>40k naive)
    comp = res.before_after
    assert comp["engineered_step_50_tokens"] < 5000
    assert comp["naive_step_50_tokens"] > 35000
    assert comp["cost_reduction_pct"] > 80.0


def test_cross_session_customer_preference_used_today(tmp_path: Path):
    mem = CustomerMemoryStore(customers_dir=tmp_path / "customers")
    mem.write_memory("Apex Industrial Corp", "preferred_courier", "Estes Express")

    mock_client = MagicMock()
    mock_client.model_name = "gpt-6.2-sol"
    mock_client.provider_name = "gpt"
    mock_client.chat_with_tools.return_value = ModelResponse(
        content="Using Apex's remembered preference: ship via Estes Express.",
        usage=TokenUsage(input_tokens=300, output_tokens=20, total_tokens=320, cached_tokens=150),
        latency_seconds=0.2,
        model="gpt-6.2-sol",
        provider="gpt",
        cost_usd=0.0005,
        tool_calls=[],
    )

    res = run_context_agent_loop(
        task="Which shipping carrier should we use for Apex Industrial Corp today?",
        client=mock_client,
        memory_store=mem,
        scratchpad=SessionScratchpad("today", tmp_path / "sess"),
        hygiene=ToolResultHygiene(tmp_path / "art"),
    )

    # Confirm the relevant memory was retrieved and injected into initial prompt
    sent_messages = mock_client.chat_with_tools.call_args.kwargs["messages"]
    assert "Estes Express" in sent_messages[0].content
    assert "Estes Express" in res.agent_result.final_answer


def test_cli_benchmark_and_memory_commands(tmp_path: Path, monkeypatch):
    assert main(["benchmark"]) == 0
    assert main(["run", "   "]) == 1
