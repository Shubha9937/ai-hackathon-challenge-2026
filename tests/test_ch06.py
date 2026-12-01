"""Acceptance tests for Challenge 6: Tool Calling."""

import json
from pathlib import Path
import sqlite3
from unittest.mock import MagicMock, patch
import pytest

from challenges.ch05_advanced_rag.chunker import StructuredChunk
from challenges.ch05_advanced_rag.hybrid_search import HybridSearchEngine, SearchResult
from challenges.ch06_tool_calling.calculator import SafeCalculationError, safe_evaluate
from challenges.ch06_tool_calling.desk import (
    TOOL_SYSTEM_PROMPT,
    ask_with_tools,
    format_output,
    main,
)
from challenges.ch06_tool_calling.tools import MeridianToolRegistry
from config.settings import Settings
from models import (
    ChatMessage,
    ClaudeClient,
    GPTClient,
    ModelResponse,
    TokenUsage,
    ToolCall,
)


# -----------------------------------------------------------------------------
# Helpers for Isolated Test Data
# -----------------------------------------------------------------------------

def _create_temp_orders_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute(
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
    cur.execute(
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
    cur.execute(
        """
        INSERT INTO orders VALUES (
            'ORD-2026-1008', 'Apex Industrial Corp', 'John Miller',
            'purchasing@apexind.com', 'Awaiting Shipment',
            '2026-01-14', '2026-01-23', 'FedEx Freight', 1215.40
        )
        """
    )
    cur.execute(
        """
        INSERT INTO order_items (order_id, sku, product_name, quantity, unit_price, line_total)
        VALUES ('ORD-2026-1008', 'MS-VLV-0200', 'High-Pressure Ball Valve 2"', 10, 121.54, 1215.40)
        """
    )
    conn.commit()
    conn.close()


def _create_temp_catalog(csv_path: Path) -> None:
    csv_path.write_text(
        'sku,name,category,unit_price,stock,specifications\n'
        'MS-VLV-0200,"High-Pressure Ball Valve 2""",Valves,121.54,495,"2"" ANSI 300, PTFE Seal"\n'
        'MS-PMP-0420,"Chemical Metering Pump",Pumps,461.44,0,"Diaphragm 12 GPH, PVDF"\n'
        'MS-VLV-0140,"Needle Valve 1/2""",Valves,48.43,116,"1/2"" 6000 PSI SS316"\n',
        encoding="utf-8",
    )


# -----------------------------------------------------------------------------
# 1. Safe AST Calculator Tests
# -----------------------------------------------------------------------------

def test_safe_evaluate_arithmetic():
    assert safe_evaluate("340 * 1875 * (1 - 0.12)") == pytest.approx(561000.0)
    assert safe_evaluate("340 * 1875 * 0.12") == pytest.approx(76500.0)
    assert safe_evaluate("round(121.54 * 0.9, 2)") == pytest.approx(109.39)
    assert safe_evaluate("-5 + 2 ** 3") == 3
    assert safe_evaluate("max(10, 25, 15)") == 25


@pytest.mark.parametrize(
    "bad_expr",
    [
        "",
        "   ",
        "__import__('os').system('echo pwned')",
        "(lambda x: x)(5)",
        "open('/etc/passwd').read()",
        "x + 1",
        "10 / 0",
        "2 ** 5000",
        "10 + * 2",
        "'hello'",
    ],
)
def test_safe_evaluate_rejects_unsafe_and_invalid(bad_expr: str):
    with pytest.raises(SafeCalculationError):
        safe_evaluate(bad_expr)


# -----------------------------------------------------------------------------
# 2. Tool Registry, Validation & Execution Tests
# -----------------------------------------------------------------------------

def test_tool_definitions_and_vague_override(tmp_path: Path):
    registry = MeridianToolRegistry(
        orders_db_path=tmp_path / "orders.db",
        catalog_csv_path=tmp_path / "catalog.csv",
    )
    defs = registry.get_tool_definitions()
    names = [d.name for d in defs]
    assert names == ["get_order", "search_catalog", "check_stock", "calculate", "search_policies"]
    for d in defs:
        assert len(d.description) > 40
        assert "properties" in d.parameters

    vague_defs = registry.get_tool_definitions(vague_tool="calculate")
    calc_def = next(d for d in vague_defs if d.name == "calculate")
    assert calc_def.description == "Do math."


def test_registry_get_order_found_and_unknown(tmp_path: Path):
    db_path = tmp_path / "orders.db"
    cat_path = tmp_path / "catalog.csv"
    _create_temp_orders_db(db_path)
    _create_temp_catalog(cat_path)

    registry = MeridianToolRegistry(orders_db_path=db_path, catalog_csv_path=cat_path)

    ok_log = registry.execute_tool_call(
        ToolCall(id="call_1", name="get_order", arguments={"order_id": "ord-2026-1008"})
    )
    assert ok_log.ok is True
    assert ok_log.validated is True
    payload = json.loads(ok_log.result_json)
    assert payload["customer"] == "Apex Industrial Corp"
    assert payload["status"] == "Awaiting Shipment"
    assert payload["items"][0]["sku"] == "MS-VLV-0200"

    missing_log = registry.execute_tool_call(
        ToolCall(id="call_2", name="get_order", arguments={"order_id": "ORD-DOES-NOT-EXIST"})
    )
    assert missing_log.ok is False
    assert missing_log.validated is True
    err_payload = json.loads(missing_log.result_json)
    assert "not found" in err_payload["error"].lower()


def test_registry_check_stock_and_search_catalog(tmp_path: Path):
    db_path = tmp_path / "orders.db"
    cat_path = tmp_path / "catalog.csv"
    _create_temp_orders_db(db_path)
    _create_temp_catalog(cat_path)

    registry = MeridianToolRegistry(orders_db_path=db_path, catalog_csv_path=cat_path)

    # check_stock exact hit
    stock_log = registry.execute_tool_call(
        ToolCall(id="c1", name="check_stock", arguments={"sku": "MS-VLV-0200"})
    )
    assert stock_log.ok is True
    stock_data = json.loads(stock_log.result_json)
    assert stock_data["stock"] == 495
    assert stock_data["in_stock"] is True
    assert stock_data["unit_price"] == 121.54

    # check_stock unknown SKU -> structured error
    bad_sku_log = registry.execute_tool_call(
        ToolCall(id="c2", name="check_stock", arguments={"sku": "MS-FAKE-9999"})
    )
    assert bad_sku_log.ok is False
    assert "not found" in json.loads(bad_sku_log.result_json)["error"].lower()

    # search_catalog with filters
    search_log = registry.execute_tool_call(
        ToolCall(
            id="c3",
            name="search_catalog",
            arguments={
                "query": "valve",
                "filters": {"category": "Valves", "max_price": 100.0, "in_stock": True},
            },
        )
    )
    assert search_log.ok is True
    search_data = json.loads(search_log.result_json)
    assert search_data["total_matches"] == 1
    assert search_data["items"][0]["sku"] == "MS-VLV-0140"


def test_registry_search_policies_wraps_ch05(tmp_path: Path):
    mock_engine = MagicMock(spec=HybridSearchEngine)
    mock_chunk = StructuredChunk(
        chunk_id="bulk_pricing_policy.md#tiers_1",
        doc_name="bulk_pricing_policy.md",
        title="Bulk Pricing",
        section="Discount Tiers",
        text="Tier 4: 250+ units gets 20% discount.",
        raw_content="Tier 4: 250+ units gets 20% discount.",
        effective_date="January 1, 2025",
        status="current",
        citation="[bulk_pricing_policy.md#tiers_1]",
    )
    mock_engine.chunks = [mock_chunk]
    mock_engine.hybrid_search.return_value = [
        SearchResult(chunk=mock_chunk, rrf_score=0.03, dense_rank=1, bm25_rank=1, dense_score=0.9, bm25_score=6.0)
    ]

    registry = MeridianToolRegistry(
        orders_db_path=tmp_path / "orders.db",
        catalog_csv_path=tmp_path / "catalog.csv",
        policy_engine=mock_engine,
    )
    pol_log = registry.execute_tool_call(
        ToolCall(id="p1", name="search_policies", arguments={"query": "bulk discount 250 units"})
    )
    assert pol_log.ok is True
    pol_data = json.loads(pol_log.result_json)
    assert pol_data["count"] == 1
    assert pol_data["policies"][0]["citation"] == "[bulk_pricing_policy.md#tiers_1]"


def test_registry_validation_and_unknown_tool_errors(tmp_path: Path):
    registry = MeridianToolRegistry(
        orders_db_path=tmp_path / "orders.db",
        catalog_csv_path=tmp_path / "catalog.csv",
    )

    # 1. Malformed JSON arguments (parse_error set)
    parse_err_log = registry.execute_tool_call(
        ToolCall(id="e1", name="get_order", arguments={}, raw_arguments="{bad", parse_error="Invalid JSON")
    )
    assert parse_err_log.ok is False
    assert parse_err_log.validated is False
    assert "json" in json.loads(parse_err_log.result_json)["error"].lower()

    # 2. Unknown tool
    unk_log = registry.execute_tool_call(
        ToolCall(id="e2", name="drop_database", arguments={})
    )
    assert unk_log.ok is False
    assert unk_log.validated is False
    assert "unknown tool" in json.loads(unk_log.result_json)["error"].lower()

    # 3. Pydantic validation failure (missing required order_id)
    val_log = registry.execute_tool_call(
        ToolCall(id="e3", name="get_order", arguments={"wrong_key": "ORD-1"})
    )
    assert val_log.ok is False
    assert val_log.validated is False
    assert "validation failed" in json.loads(val_log.result_json)["error"].lower()


# -----------------------------------------------------------------------------
# 3. Model Client Tool-Calling Adapter Tests (GPT & Claude)
# -----------------------------------------------------------------------------

def test_gpt_client_chat_with_tools_roundtrip():
    from types import SimpleNamespace

    mock_openai = MagicMock()

    # Round 1 response: 2 parallel function calls
    tc1 = SimpleNamespace(type="function_call", call_id="call_a", name="check_stock", arguments='{"sku": "MS-VLV-0200"}')
    tc2 = SimpleNamespace(type="function_call", call_id="call_b", name="calculate", arguments='{"expression": "10 * 121.54"}')
    resp1 = SimpleNamespace(
        output_text="",
        output=[tc1, tc2],
        status="completed",
        usage=SimpleNamespace(input_tokens=100, output_tokens=30, total_tokens=130),
    )

    mock_openai.responses.create.return_value = resp1

    settings = Settings(gpt_endpoint="https://mock.gpt", gpt_api_key="mock_key")
    client = GPTClient(settings=settings, client=mock_openai)
    defs = MeridianToolRegistry().get_tool_definitions()

    result = client.chat_with_tools(
        messages=[ChatMessage(role="user", content="Check MS-VLV-0200 and multiply by 10.")],
        tools=defs,
        system=TOOL_SYSTEM_PROMPT,
    )

    assert len(result.tool_calls) == 2
    assert result.tool_calls[0].name == "check_stock"
    assert result.tool_calls[0].arguments == {"sku": "MS-VLV-0200"}
    assert result.tool_calls[1].name == "calculate"
    assert result.stop_reason == "tool_calls"


def test_claude_client_chat_with_tools_groups_tool_results():
    mock_anthropic = MagicMock()
    block_text = MagicMock(type="text", text="Here is the combined total: $1,215.40.")
    mock_msg = MagicMock()
    mock_msg.content = [block_text]
    mock_msg.stop_reason = "end_turn"
    mock_msg.usage = MagicMock(input_tokens=120, output_tokens=20)
    mock_anthropic.messages.create.return_value = mock_msg

    settings = Settings(claude_endpoint="https://mock.claude", claude_api_key="mock_key")
    client = ClaudeClient(settings=settings, client=mock_anthropic)
    defs = MeridianToolRegistry().get_tool_definitions()

    messages = [
        ChatMessage(role="user", content="Check MS-VLV-0200 and compute 10x price"),
        ChatMessage(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(id="tu_1", name="check_stock", arguments={"sku": "MS-VLV-0200"}),
                ToolCall(id="tu_2", name="calculate", arguments={"expression": "10 * 121.54"}),
            ],
        ),
        ChatMessage(role="tool", content='{"ok": true, "stock": 495}', tool_call_id="tu_1", tool_name="check_stock"),
        ChatMessage(role="tool", content='{"ok": true, "result": 1215.4}', tool_call_id="tu_2", tool_name="calculate"),
    ]

    result = client.chat_with_tools(messages=messages, tools=defs, system=TOOL_SYSTEM_PROMPT)
    assert "1,215.40" in result.content

    sent_messages = mock_anthropic.messages.create.call_args.kwargs["messages"]
    # Two consecutive tool results must be grouped into ONE user message with 2 tool_result blocks
    assert len(sent_messages) == 3
    assert sent_messages[2]["role"] == "user"
    assert len(sent_messages[2]["content"]) == 2
    assert sent_messages[2]["content"][0]["type"] == "tool_result"
    assert sent_messages[2]["content"][1]["tool_use_id"] == "tu_2"


# -----------------------------------------------------------------------------
# 4. End-to-End Single-Round Orchestrator & CLI Tests
# -----------------------------------------------------------------------------

def test_ask_with_tools_parallel_calls_in_single_round(tmp_path: Path):
    db_path = tmp_path / "orders.db"
    cat_path = tmp_path / "catalog.csv"
    _create_temp_orders_db(db_path)
    _create_temp_catalog(cat_path)
    registry = MeridianToolRegistry(orders_db_path=db_path, catalog_csv_path=cat_path)

    mock_client = MagicMock()
    mock_client.chat_with_tools.side_effect = [
        ModelResponse(
            content="",
            usage=TokenUsage(input_tokens=150, output_tokens=35, total_tokens=185),
            latency_seconds=0.4,
            model="gpt-6.2-sol",
            provider="gpt",
            cost_usd=0.0005,
            tool_calls=[
                ToolCall(id="tc_1", name="check_stock", arguments={"sku": "MS-VLV-0200"}),
                ToolCall(id="tc_2", name="calculate", arguments={"expression": "340 * 1875 * (1 - 0.12)"}),
            ],
        ),
        ModelResponse(
            content="MS-VLV-0200 has 495 units in stock. With a 12% discount, 340 units at 1,875 cost 561,000.",
            usage=TokenUsage(input_tokens=220, output_tokens=30, total_tokens=250),
            latency_seconds=0.5,
            model="gpt-6.2-sol",
            provider="gpt",
            cost_usd=0.0007,
            tool_calls=[],
        ),
    ]

    result = ask_with_tools(
        question="Is MS-VLV-0200 in stock, and what is 340 units at 1875 each with 12% discount?",
        registry=registry,
        client=mock_client,
    )

    assert result.rounds == 2
    assert len(result.tool_logs) == 2
    assert all(log.ok for log in result.tool_logs)
    assert "495" in result.final_answer
    assert "561,000" in result.final_answer
    assert result.total_usage.total_tokens == 435
    assert result.total_cost_usd == pytest.approx(0.0012)


def test_ask_with_tools_single_round_limit_exposed(tmp_path: Path):
    registry = MeridianToolRegistry(orders_db_path=tmp_path / "orders.db", catalog_csv_path=tmp_path / "catalog.csv")

    mock_client = MagicMock()
    mock_client.chat_with_tools.side_effect = [
        ModelResponse(
            content="",
            usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
            latency_seconds=0.3,
            model="gpt-6.2-sol",
            provider="gpt",
            cost_usd=0.0004,
            tool_calls=[ToolCall(id="tc_1", name="get_order", arguments={"order_id": "ORD-MISSING"})],
        ),
        ModelResponse(
            content="",
            usage=TokenUsage(input_tokens=150, output_tokens=20, total_tokens=170),
            latency_seconds=0.3,
            model="gpt-6.2-sol",
            provider="gpt",
            cost_usd=0.0005,
            tool_calls=[ToolCall(id="tc_2", name="search_policies", arguments={"query": "delayed orders"})],
        ),
    ]

    result = ask_with_tools(question="Multi-step task", registry=registry, client=mock_client)
    assert "Single-round tool limit reached" in result.final_answer
    assert len(result.pending_additional_tool_calls) == 1
    assert result.tool_logs[0].ok is False


def test_cli_ask_command_and_empty_error():
    mock_turn = ask_with_tools.__annotations__  # unused check avoided below
    from challenges.ch06_tool_calling.desk import ToolTurnResult

    fake_result = ToolTurnResult(
        final_answer="Order ORD-2026-1008 is Awaiting Shipment.",
        provider="gpt",
        model="gpt-6.2-sol",
        tool_logs=[],
        total_usage=TokenUsage(input_tokens=90, output_tokens=15, total_tokens=105),
        total_cost_usd=0.0003,
        total_latency_seconds=0.45,
        rounds=2,
    )

    with patch("challenges.ch06_tool_calling.desk.ask_with_tools", return_value=fake_result):
        assert main(["ask", "Status of ORD-2026-1008?", "--debug"]) == 0

    assert main(["ask", "   "]) == 1
    rendered = format_output(fake_result, debug=True)
    assert "Awaiting Shipment" in rendered
    assert "Estimated Cost: $0.000300" in rendered
