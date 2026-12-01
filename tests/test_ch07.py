"""Acceptance tests for Challenge 7: The Agent Loop, From Scratch."""

import json
from pathlib import Path
import sqlite3
from unittest.mock import MagicMock, patch
import pytest

from challenges.ch07_agent_loop.agent import (
    AgentConfig,
    format_trace,
    run_agent_loop,
)
from challenges.ch07_agent_loop.desk import format_run_output, main
from challenges.ch07_agent_loop.tools import AgentToolRegistry
from models import ModelResponse, TokenUsage, ToolCall


# -----------------------------------------------------------------------------
# Helpers for Isolated DB / Catalog / Outbox
# -----------------------------------------------------------------------------

def _setup_test_env(tmp_path: Path):
    db_path = tmp_path / "orders.db"
    cat_path = tmp_path / "catalog.csv"
    outbox_dir = tmp_path / "outbox"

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
    # 1. Delayed > 5 days relative to 2026-12-01 (required_date = 2026-11-10)
    cur.execute(
        "INSERT INTO orders VALUES ('ORD-2026-1489', 'Apex Industrial Corp', 'John Miller', 'purchasing@apexind.com', 'Pending Review', '2026-10-30', '2026-11-10', 'UPS Freight', 500.0)"
    )
    cur.execute(
        "INSERT INTO order_items (order_id, sku, product_name, quantity, unit_price, line_total) VALUES ('ORD-2026-1489', 'MS-VLV-0200', 'Ball Valve 2\"', 4, 125.0, 500.0)"
    )
    # 2. Already Delivered (must be excluded when filtering delayed open orders)
    cur.execute(
        "INSERT INTO orders VALUES ('ORD-2026-1485', 'Apex Industrial Corp', 'John Miller', 'purchasing@apexind.com', 'Delivered', '2026-10-28', '2026-11-05', 'R+L Carriers', 300.0)"
    )
    # 3. Not delayed (required_date = 2026-12-10)
    cur.execute(
        "INSERT INTO orders VALUES ('ORD-2026-1499', 'Apex Industrial Corp', 'John Miller', 'purchasing@apexind.com', 'Processing', '2026-11-29', '2026-12-10', 'FedEx Freight', 200.0)"
    )
    conn.commit()
    conn.close()

    cat_path.write_text(
        'sku,name,category,unit_price,stock,specifications\n'
        'MS-VLV-0200,"Ball Valve 2""",Valves,121.54,495,"2"" ANSI 300"\n',
        encoding="utf-8",
    )

    registry = AgentToolRegistry(
        orders_db_path=db_path,
        catalog_csv_path=cat_path,
        outbox_dir=outbox_dir,
        reference_date="2026-12-01",
    )
    return registry, outbox_dir


# -----------------------------------------------------------------------------
# 1. Challenge 7 Tool Tests
# -----------------------------------------------------------------------------

def test_search_orders_delayed_and_items(tmp_path: Path):
    registry, _ = _setup_test_env(tmp_path)

    log = registry.execute_tool_call(
        ToolCall(
            id="t1",
            name="search_orders",
            arguments={"customer": "Apex", "min_days_delayed": 5, "include_items": True},
        )
    )
    assert log.ok is True
    data = json.loads(log.result_json)
    assert data["total_matching"] == 1
    assert data["orders"][0]["order_id"] == "ORD-2026-1489"
    assert data["orders"][0]["days_delayed"] == 21
    assert data["orders"][0]["items"][0]["sku"] == "MS-VLV-0200"


def test_draft_email_saves_without_sending(tmp_path: Path):
    registry, outbox_dir = _setup_test_env(tmp_path)

    log = registry.execute_tool_call(
        ToolCall(
            id="t2",
            name="draft_email",
            arguments={
                "to": "purchasing@apexind.com",
                "subject": "Update on Delayed Order ORD-2026-1489",
                "body": "Dear John, Order ORD-2026-1489 is delayed; MS-VLV-0200 is back in stock (495 units).",
            },
        )
    )
    assert log.ok is True
    payload = json.loads(log.result_json)
    assert payload["sent"] is False
    saved = Path(payload["saved_path"])
    assert saved.exists()
    assert saved.parent == outbox_dir
    content = saved.read_text(encoding="utf-8")
    assert "STATUS: DRAFT" in content.upper()
    assert "ORD-2026-1489" in content


def test_todo_tool_optional_flag(tmp_path: Path):
    reg_no_todo = AgentToolRegistry(orders_db_path=tmp_path / "o.db", enable_todo=False)
    assert "write_todo_list" not in [d.name for d in reg_no_todo.get_tool_definitions()]

    reg_todo = AgentToolRegistry(orders_db_path=tmp_path / "o.db", enable_todo=True)
    assert "write_todo_list" in [d.name for d in reg_todo.get_tool_definitions()]
    log = reg_todo.execute_tool_call(
        ToolCall(
            id="todo1",
            name="write_todo_list",
            arguments={"todos": [{"step": "Find delayed Apex orders", "status": "in_progress"}]},
        )
    )
    assert log.ok is True
    assert len(reg_todo.current_todos) == 1


# -----------------------------------------------------------------------------
# 2. Multi-Step ReAct Agent Loop & Trace Tests
# -----------------------------------------------------------------------------

def test_agent_loop_multi_step_apex_workflow(tmp_path: Path):
    registry, outbox_dir = _setup_test_env(tmp_path)

    mock_client = MagicMock()
    mock_client.model_name = "gpt-6.2-sol"
    mock_client.provider_name = "gpt"
    mock_client.chat_with_tools.side_effect = [
        # Step 1: discover delayed orders
        ModelResponse(
            content="",
            usage=TokenUsage(input_tokens=200, output_tokens=30, total_tokens=230),
            latency_seconds=0.4, model="gpt-6.2-sol", provider="gpt", cost_usd=0.001,
            tool_calls=[ToolCall(id="c1", name="search_orders", arguments={"customer": "Apex", "min_days_delayed": 5})],
        ),
        # Step 2: check stock on discovered SKU
        ModelResponse(
            content="",
            usage=TokenUsage(input_tokens=300, output_tokens=25, total_tokens=325),
            latency_seconds=0.35, model="gpt-6.2-sol", provider="gpt", cost_usd=0.0012,
            tool_calls=[ToolCall(id="c2", name="check_stock", arguments={"sku": "MS-VLV-0200"})],
        ),
        # Step 3: draft apology email into outbox
        ModelResponse(
            content="",
            usage=TokenUsage(input_tokens=400, output_tokens=60, total_tokens=460),
            latency_seconds=0.5, model="gpt-6.2-sol", provider="gpt", cost_usd=0.0018,
            tool_calls=[
                ToolCall(
                    id="c3",
                    name="draft_email",
                    arguments={
                        "to": "purchasing@apexind.com",
                        "subject": "Update on Delayed Order ORD-2026-1489",
                        "body": "We apologize for the delay on ORD-2026-1489. MS-VLV-0200 has 495 units in stock.",
                    },
                )
            ],
        ),
        # Step 4: final answer
        ModelResponse(
            content="Found 1 delayed Apex order (ORD-2026-1489). Verified MS-VLV-0200 is in stock (495 units) and saved draft email to outbox/.",
            usage=TokenUsage(input_tokens=450, output_tokens=35, total_tokens=485),
            latency_seconds=0.3, model="gpt-6.2-sol", provider="gpt", cost_usd=0.0015,
            tool_calls=[],
        ),
    ]

    result = run_agent_loop(
        task="Handle delayed Apex orders and draft apology.",
        registry=registry,
        client=mock_client,
        config=AgentConfig(max_steps=8),
    )

    assert result.completed_cleanly is True
    assert result.stop_reason == "completed"
    assert result.steps_taken == 4
    assert result.total_usage.total_tokens == 1500
    assert result.total_cost_usd == pytest.approx(0.0055)
    assert len(list(outbox_dir.glob("*.md"))) == 1

    trace_str = format_trace(result)
    assert "Step 1:" in trace_str
    assert "search_orders" in trace_str
    assert "check_stock" in trace_str
    assert "draft_email" in trace_str
    assert "result_size=" in trace_str


# -----------------------------------------------------------------------------
# 3. Stop Conditions Tests (Max Steps, Budget, Timeout, Repeat Detector)
# -----------------------------------------------------------------------------

def test_stop_condition_max_steps(tmp_path: Path):
    registry, _ = _setup_test_env(tmp_path)

    mock_client = MagicMock()
    mock_client.model_name = "gpt-6.2-sol"
    mock_client.provider_name = "gpt"
    # Unique tool args per step so repeat detector doesn't fire first
    mock_client.chat_with_tools.side_effect = [
        ModelResponse(
            content="Step 1 thinking",
            usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
            latency_seconds=0.1, model="gpt-6.2-sol", provider="gpt", cost_usd=0.001,
            tool_calls=[ToolCall(id="c1", name="calculate", arguments={"expression": "1+1"})],
        ),
        ModelResponse(
            content="Step 2 thinking",
            usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
            latency_seconds=0.1, model="gpt-6.2-sol", provider="gpt", cost_usd=0.001,
            tool_calls=[ToolCall(id="c2", name="calculate", arguments={"expression": "2+2"})],
        ),
    ]

    result = run_agent_loop(
        task="Impossible endless task",
        registry=registry,
        client=mock_client,
        config=AgentConfig(max_steps=2),
    )

    assert result.completed_cleanly is False
    assert result.stop_reason == "max_steps"
    assert result.steps_taken == 2
    assert "Progress Managed Before Stop" in result.final_answer
    assert "calculate" in result.final_answer


def test_stop_condition_token_budget(tmp_path: Path):
    registry, _ = _setup_test_env(tmp_path)

    mock_client = MagicMock()
    mock_client.model_name = "gpt-6.2-sol"
    mock_client.provider_name = "gpt"
    mock_client.chat_with_tools.return_value = ModelResponse(
        content="Consuming tokens",
        usage=TokenUsage(input_tokens=400, output_tokens=150, total_tokens=550),
        latency_seconds=0.1, model="gpt-6.2-sol", provider="gpt", cost_usd=0.01,
        tool_calls=[ToolCall(id="c1", name="calculate", arguments={"expression": "10*10"})],
    )

    result = run_agent_loop(
        task="Budget-bounded task",
        registry=registry,
        client=mock_client,
        config=AgentConfig(max_steps=10, max_tokens_budget=500),
    )

    assert result.completed_cleanly is False
    assert result.stop_reason == "budget_exceeded"
    assert result.steps_taken == 1
    assert "budget_exceeded" in result.final_answer


def test_stop_condition_timeout(tmp_path: Path):
    registry, _ = _setup_test_env(tmp_path)
    mock_client = MagicMock()
    mock_client.model_name = "gpt-6.2-sol"
    mock_client.provider_name = "gpt"

    with patch("challenges.ch07_agent_loop.agent.time.perf_counter", side_effect=[100.0, 105.0]):
        result = run_agent_loop(
            task="Timed out task",
            registry=registry,
            client=mock_client,
            config=AgentConfig(timeout_seconds=2.0),
        )

    assert result.completed_cleanly is False
    assert result.stop_reason == "timeout"
    assert mock_client.chat_with_tools.call_count == 0


def test_stop_condition_repeated_identical_tool_call(tmp_path: Path):
    registry, _ = _setup_test_env(tmp_path)

    mock_client = MagicMock()
    mock_client.model_name = "gpt-6.2-sol"
    mock_client.provider_name = "gpt"
    # Model insists on calling get_order with identical args twice
    dup_resp = ModelResponse(
        content="",
        usage=TokenUsage(input_tokens=120, output_tokens=20, total_tokens=140),
        latency_seconds=0.1, model="gpt-6.2-sol", provider="gpt", cost_usd=0.001,
        tool_calls=[ToolCall(id="c_dup", name="get_order", arguments={"order_id": "ORD-2026-1489"})],
    )
    mock_client.chat_with_tools.side_effect = [dup_resp, dup_resp]

    result = run_agent_loop(
        task="Loop trap",
        registry=registry,
        client=mock_client,
        config=AgentConfig(max_steps=5, max_repeated_calls=2),
    )

    assert result.completed_cleanly is False
    assert result.stop_reason == "repeated_tool_call"
    assert "repeated" in result.final_answer.lower()
    assert result.steps_taken == 2


# -----------------------------------------------------------------------------
# 4. CLI Tests
# -----------------------------------------------------------------------------

def test_cli_run_and_empty_task():
    from challenges.ch07_agent_loop.agent import AgentRunResult

    fake_res = AgentRunResult(
        final_answer="Done.",
        stop_reason="completed",
        completed_cleanly=True,
        provider="gpt",
        model="gpt-6.2-sol",
        steps_taken=2,
        total_usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
        total_cost_usd=0.0004,
        elapsed_seconds=1.1,
    )

    with patch("challenges.ch07_agent_loop.desk.run_agent_loop", return_value=fake_res):
        assert main(["run", "Check delayed orders"]) == 0
        assert main(["ask", "Check delayed orders", "--no-trace"]) == 0

    assert main(["run", "   "]) == 1
    rendered = format_run_output(fake_res)
    assert "stop_reason=completed" in rendered
    assert "Estimated Cost: $0.000400" in rendered
