"""Acceptance tests for Challenge 8: MCP (Model Context Protocol)."""

import asyncio
import json
from pathlib import Path
import sqlite3
from unittest.mock import AsyncMock, MagicMock
import httpx
import pytest
from starlette.testclient import TestClient

from challenges.ch07_agent_loop.agent import AgentConfig
from challenges.ch07_agent_loop.tools import AgentToolRegistry
from challenges.ch08_mcp import agent as mcp_agent_mod
from challenges.ch08_mcp.agent import run_mcp_agent_loop_async
from challenges.ch08_mcp.mcp_client import (
    DiscoveredServerInfo,
    MCPAgentToolManager,
    MCPServerConfig,
    load_mcp_config,
)
from challenges.ch08_mcp.meridian_ops_server import (
    DEFAULT_READ_TOKEN,
    DEFAULT_WRITE_TOKEN,
    MeridianTokenVerifier,
    create_meridian_mcp_server,
)
from models import ModelResponse, TokenUsage, ToolCall, ToolDefinition


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _build_temp_registry(tmp_path: Path) -> AgentToolRegistry:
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
    cur.execute(
        "INSERT INTO orders VALUES ('ORD-2026-1008', 'Apex Industrial Corp', 'John Miller', 'purchasing@apexind.com', 'Awaiting Shipment', '2026-01-14', '2026-01-23', 'FedEx Freight', 1215.40)"
    )
    cur.execute(
        "INSERT INTO order_items (order_id, sku, product_name, quantity, unit_price, line_total) VALUES ('ORD-2026-1008', 'MS-VLV-0200', 'Ball Valve 2\"', 10, 121.54, 1215.40)"
    )
    conn.commit()
    conn.close()

    cat_path.write_text(
        'sku,name,category,unit_price,stock,specifications\n'
        'MS-VLV-0200,"High-Pressure Ball Valve 2""",Valves,121.54,495,"2"" ANSI 300"\n',
        encoding="utf-8",
    )

    return AgentToolRegistry(
        orders_db_path=db_path,
        catalog_csv_path=cat_path,
        outbox_dir=outbox_dir,
        reference_date="2026-12-01",
    )


# -----------------------------------------------------------------------------
# 1. MCP Server Capabilities & Auth Unit Tests
# -----------------------------------------------------------------------------

def test_token_verifier_scopes():
    verifier = MeridianTokenVerifier(
        token_scopes={"read-only": ["read"], "admin": ["read", "write"]}
    )

    async def _check():
        bad = await verifier.verify_token("wrong")
        assert bad is None
        r = await verifier.verify_token("read-only")
        assert r is not None and r.scopes == ["read"]
        w = await verifier.verify_token("admin")
        assert w is not None and "write" in w.scopes

    asyncio.run(_check())


def test_meridian_ops_server_tools_resources_prompts(tmp_path: Path):
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()
    (policies_dir / "shipping.md").write_text("# Shipping\nCutoff is 12:00 PM EST.", encoding="utf-8")

    registry = _build_temp_registry(tmp_path)
    mcp = create_meridian_mcp_server(
        registry=registry,
        policies_dir=policies_dir,
        enable_http_auth=False,
    )

    async def _inspect():
        tools = await mcp.list_tools()
        tool_names = [t.name for t in tools]
        assert set(tool_names) == {
            "get_order",
            "search_orders",
            "search_catalog",
            "check_stock",
            "calculate",
            "search_policies",
            "draft_email",
        }
        # Stretch annotations check
        get_order_tool = next(t for t in tools if t.name == "get_order")
        assert get_order_tool.annotations.read_only_hint is True
        draft_tool = next(t for t in tools if t.name == "draft_email")
        assert draft_tool.annotations.read_only_hint is False

        resources = await mcp.list_resources()
        assert any(str(r.uri) == "meridian://policies" for r in resources)

        prompts = await mcp.list_prompts()
        assert any(p.name == "delay-apology" for p in prompts)
        rendered = await mcp.get_prompt("delay-apology", {"customer": "Apex", "order_id": "ORD-2026-1008"})
        assert "ORD-2026-1008" in str(rendered)

    asyncio.run(_inspect())


# -----------------------------------------------------------------------------
# 2. Stateless Streamable HTTP Auth & Read/Write Scope Enforcement (2026-07-28)
# -----------------------------------------------------------------------------

def _mcp_rpc(client: TestClient, method: str, params: dict, token: str | None = None):
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2026-07-28",
        "MCP-Method": method,
    }
    if "name" in params:
        headers["MCP-Name"] = str(params["name"])
    if token:
        headers["Authorization"] = f"Bearer {token}"
    # 2026-07-28 stateless HTTP requests carry protocolVersion + clientCapabilities in _meta
    full_params = dict(params)
    full_params.setdefault(
        "_meta",
        {
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
        },
    )
    return client.post(
        "/mcp",
        headers=headers,
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": full_params},
    )


def test_http_unauthenticated_rejected_and_scopes_enforced(tmp_path: Path):
    registry = _build_temp_registry(tmp_path)
    mcp = create_meridian_mcp_server(
        registry=registry,
        enable_http_auth=True,
        token_scopes={
            DEFAULT_READ_TOKEN: ["read"],
            DEFAULT_WRITE_TOKEN: ["read", "write"],
        },
        server_url="http://testserver",
    )
    app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
        host="testserver",
    )

    with TestClient(app) as client:
        # 1. Unauthenticated request MUST be rejected (401)
        unauth = _mcp_rpc(client, "tools/list", {})
        assert unauth.status_code == 401

        # 2. Invalid token MUST be rejected (401)
        bad_tok = _mcp_rpc(client, "tools/list", {}, token="invalid-token")
        assert bad_tok.status_code == 401

        # 3. Read-scoped token CAN list tools and call read tools (stateless: no session handshake!)
        ok_read = _mcp_rpc(
            client,
            "tools/call",
            {"name": "get_order", "arguments": {"order_id": "ORD-2026-1008"}},
            token=DEFAULT_READ_TOKEN,
        )
        assert ok_read.status_code == 200
        read_json = ok_read.json()
        assert read_json["result"]["isError"] is False
        assert "Apex Industrial Corp" in json.dumps(read_json)

        # 4. Read-scoped token CANNOT call write tool (draft_email)
        denied_write = _mcp_rpc(
            client,
            "tools/call",
            {
                "name": "draft_email",
                "arguments": {
                    "to": "purchasing@apexind.com",
                    "subject": "Test",
                    "body": "Unauthorized write attempt body.",
                },
            },
            token=DEFAULT_READ_TOKEN,
        )
        assert denied_write.status_code == 200
        denied_json = denied_write.json()
        assert denied_json["result"]["isError"] is True
        assert "requires 'write' scope" in json.dumps(denied_json)
        assert len(list((tmp_path / "outbox").glob("*.md"))) == 0

        # 5. Write-scoped token CAN call draft_email
        ok_write = _mcp_rpc(
            client,
            "tools/call",
            {
                "name": "draft_email",
                "arguments": {
                    "to": "purchasing@apexind.com",
                    "subject": "Authorized Update",
                    "body": "Draft authorized with write scope token.",
                },
            },
            token=DEFAULT_WRITE_TOKEN,
        )
        assert ok_write.status_code == 200
        ok_write_json = ok_write.json()
        assert ok_write_json["result"]["isError"] is False
        assert len(list((tmp_path / "outbox").glob("*.md"))) == 1


# -----------------------------------------------------------------------------
# 3. MCP Client & Agent Zero-Hardcoded-Tools Verification
# -----------------------------------------------------------------------------

def test_agent_has_zero_hardcoded_business_tools():
    src = Path(mcp_agent_mod.__file__).read_text(encoding="utf-8")
    assert "MeridianToolRegistry" not in src
    assert "AgentToolRegistry" not in src
    assert "sqlite3" not in src
    assert "catalog.csv" not in src
    assert "orders.db" not in src


def test_load_mcp_config():
    cfg = load_mcp_config()
    assert "meridian-ops" in cfg
    assert "filesystem" in cfg
    assert cfg["meridian-ops"].transport == "stdio"


def test_mcp_agent_loop_with_mocked_manager():
    mgr = MagicMock(spec=MCPAgentToolManager)
    mgr.get_tool_definitions.return_value = [
        ToolDefinition(
            name="get_order",
            description="[via MCP server: meridian-ops] Get order",
            parameters={"type": "object", "properties": {"order_id": {"type": "string"}}},
        ),
        ToolDefinition(
            name="list_directory",
            description="[via MCP server: filesystem] List directory",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        ),
    ]
    mgr.get_server_for_tool.side_effect = lambda name: "meridian-ops" if name == "get_order" else "filesystem"

    from challenges.ch06_tool_calling.tools import ToolExecutionLog
    mgr.execute_tool_call = AsyncMock(
        side_effect=[
            ToolExecutionLog(
                call_id="c1", tool_name="get_order", arguments={"order_id": "ORD-2026-1008"},
                validated=True, ok=True, duration_ms=4.0,
                result_json='{"order_id": "ORD-2026-1008", "status": "Awaiting Shipment"}',
            ),
            ToolExecutionLog(
                call_id="c2", tool_name="list_directory", arguments={"path": "/home/sp/ai-hackathon-2026/outbox"},
                validated=True, ok=True, duration_ms=2.0,
                result_json='["draft_1.md"]',
            ),
        ]
    )

    mock_client = MagicMock()
    mock_client.model_name = "gpt-6.2-sol"
    mock_client.provider_name = "gpt"
    mock_client.chat_with_tools.side_effect = [
        ModelResponse(
            content="",
            usage=TokenUsage(input_tokens=150, output_tokens=25, total_tokens=175),
            latency_seconds=0.3, model="gpt-6.2-sol", provider="gpt", cost_usd=0.0005,
            tool_calls=[
                ToolCall(id="c1", name="get_order", arguments={"order_id": "ORD-2026-1008"}),
                ToolCall(id="c2", name="list_directory", arguments={"path": "/home/sp/ai-hackathon-2026/outbox"}),
            ],
        ),
        ModelResponse(
            content="Order ORD-2026-1008 is Awaiting Shipment; outbox has draft_1.md.",
            usage=TokenUsage(input_tokens=200, output_tokens=20, total_tokens=220),
            latency_seconds=0.25, model="gpt-6.2-sol", provider="gpt", cost_usd=0.0006,
            tool_calls=[],
        ),
    ]

    result = asyncio.run(
        run_mcp_agent_loop_async(
            task="Check ORD-2026-1008 and list outbox drafts.",
            manager=mgr,
            client=mock_client,
            config=AgentConfig(max_steps=5),
        )
    )

    assert result.completed_cleanly is True
    assert result.steps_taken == 2
    assert "meridian-ops.get_order" in result.traces[0].tools[0].tool_name
    assert "filesystem.list_directory" in result.traces[0].tools[1].tool_name
    assert "Awaiting Shipment" in result.final_answer


def test_stdio_multi_server_end_to_end_zero_llm_cost():
    """Live stdio integration test across BOTH meridian-ops and third-party filesystem server."""

    async def _run():
        async with MCPAgentToolManager.from_config_file() as mgr:
            assert "meridian-ops" in mgr.server_infos
            assert "filesystem" in mgr.server_infos
            assert len(mgr.tool_definitions) >= 23

            # 1. Execute meridian-ops tool over stdio MCP
            ord_log = await mgr.execute_tool_call(
                ToolCall(id="s1", name="get_order", arguments={"order_id": "ORD-2026-1008"})
            )
            assert ord_log.ok is True
            assert "Apex Industrial Corp" in ord_log.result_json

            # 2. Execute third-party filesystem tool over stdio MCP
            fs_log = await mgr.execute_tool_call(
                ToolCall(
                    id="s2",
                    name="list_directory",
                    arguments={"path": "/home/sp/ai-hackathon-2026/data/policies"},
                )
            )
            assert fs_log.ok is True
            assert "returns_policy_2025.md" in fs_log.result_json

            # 3. Read MCP resource & prompt from meridian-ops
            res_idx = await mgr.read_resource("meridian-ops", "meridian://policies")
            assert "warranty_policy.md" in res_idx

            prompt_msgs = await mgr.get_prompt(
                "meridian-ops",
                "delay-apology",
                {"customer": "Apex", "order_id": "ORD-2026-1008"},
            )
            assert any("ORD-2026-1008" in m for m in prompt_msgs)

    asyncio.run(_run())


def test_cli_empty_task_error():
    from challenges.ch08_mcp.desk import main
    assert main(["run", "   "]) == 1


def test_live_tcp_streamable_http_client_to_server():
    """Verify full TCP HTTP round-trip: desk serve --transport http <-> MCPAgentToolManager."""
    import socket
    import subprocess
    import sys
    import time

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "challenges.ch08_mcp.desk",
            "serve",
            "--transport",
            "http",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        url = f"http://127.0.0.1:{port}/mcp"
        # Wait until uvicorn binds port
        ready = False
        for _ in range(30):
            try:
                r = httpx.post(url, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, timeout=1.0)
                assert r.status_code == 401
                ready = True
                break
            except Exception:
                time.sleep(0.2)
        assert ready, "HTTP MCP server did not start in time"

        async def _verify_client():
            cfgs = {
                "meridian-http": MCPServerConfig(
                    transport="streamable_http",
                    url=url,
                    token=DEFAULT_READ_TOKEN,
                )
            }
            async with MCPAgentToolManager(cfgs) as mgr:
                assert "get_order" in mgr.server_infos["meridian-http"].tools
                ok_log = await mgr.execute_tool_call(
                    ToolCall(id="tcp1", name="get_order", arguments={"order_id": "ORD-2026-1008"})
                )
                assert ok_log.ok is True
                assert "Apex Industrial Corp" in ok_log.result_json

                denied_log = await mgr.execute_tool_call(
                    ToolCall(
                        id="tcp2",
                        name="draft_email",
                        arguments={"to": "a@b.com", "subject": "Test", "body": "Read token must fail."},
                    )
                )
                assert denied_log.ok is False
                assert "requires 'write' scope" in (denied_log.error or "")

        asyncio.run(_verify_client())
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_independent_official_mcp_sdk_client_and_desktop_config(tmp_path: Path, monkeypatch):
    """Verify meridian-ops via official mcp ClientSession (no custom wrapper) + prod fail-closed verifier."""
    import sys
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    # 1. Off-the-shelf desktop config & acceptance report exist and validate cleanly
    cfg_path = Path(__file__).resolve().parent.parent / "challenges" / "ch08_mcp" / "claude_desktop_config.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "meridian-ops-stdio" in cfg_data["mcpServers"]
    assert "meridian-ops-http" in cfg_data["mcpServers"]

    # 2. Fail-closed HTTP token verifier in production mode
    monkeypatch.setenv("DESK_PRODUCTION_MODE", "1")
    monkeypatch.delenv("MCP_READ_TOKEN", raising=False)
    monkeypatch.delenv("MCP_WRITE_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="MCP_READ_TOKEN"):
        MeridianTokenVerifier()
    monkeypatch.delenv("DESK_PRODUCTION_MODE", raising=False)

    # 3. Connect unmodified official mcp.client.session.ClientSession directly over stdio
    async def _run_official_sdk():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "challenges.ch08_mcp.meridian_ops_server", "--transport", "stdio"],
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_res = await session.list_tools()
                assert "get_order" in {t.name for t in tools_res.tools}
                call_res = await session.call_tool("get_order", {"order_id": "ORD-2026-1008"})
                assert call_res.is_error is False
                assert "Apex Industrial Corp" in str(call_res.content)
                res_list = await session.list_resources()
                assert any(str(r.uri) == "meridian://policies" for r in res_list.resources)
                prm_list = await session.list_prompts()
                assert any(p.name == "delay-apology" for p in prm_list.prompts)

    asyncio.run(_run_official_sdk())


def test_mcp_load_balancer_health_failover_and_identity_propagation(tmp_path: Path):
    """Verify multi-instance MCP Load Balancer health checks, scope/identity propagation, and live crash failover."""
    import asyncio
    import socket
    import subprocess
    import sys
    import time

    from challenges.ch08_mcp.load_balancer import MCPLoadBalancer
    from challenges.ch15_production.storage import ProductionStore

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    p1 = _free_port()
    p2 = _free_port()
    lb_port = _free_port()

    proc1 = subprocess.Popen(
        [sys.executable, "-m", "challenges.ch08_mcp.meridian_ops_server", "--transport", "http", "--host", "127.0.0.1", "--port", str(p1), "--instance-id", "mcp-node-1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    proc2 = subprocess.Popen(
        [sys.executable, "-m", "challenges.ch08_mcp.meridian_ops_server", "--transport", "http", "--host", "127.0.0.1", "--port", str(p2), "--instance-id", "mcp-node-2"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    lb_proc = subprocess.Popen(
        [sys.executable, "-m", "challenges.ch08_mcp.desk", "serve-lb", "--host", "127.0.0.1", "--port", str(lb_port), "--backends", f"http://127.0.0.1:{p1},http://127.0.0.1:{p2}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        lb_health_url = f"http://127.0.0.1:{lb_port}/health"
        lb_mcp_url = f"http://127.0.0.1:{lb_port}/mcp"

        # Wait until both backends report healthy through LB /health
        ready = False
        for _ in range(40):
            try:
                hr = httpx.get(lb_health_url, timeout=1.0)
                if hr.status_code == 200 and hr.json().get("healthy_backends") == 2:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.25)
        assert ready, "MCP Load Balancer and 2 upstream instances did not become healthy in time"

        # 1. Unauthenticated request through LB rejected (401)
        unauth = httpx.post(lb_mcp_url, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, timeout=2.0)
        assert unauth.status_code == 401

        # 2. Verify round-robin traffic hits BOTH mcp-node-1 and mcp-node-2 and scopes are enforced
        headers_read = {
            "Authorization": f"Bearer {DEFAULT_READ_TOKEN}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2026-07-28",
        }
        seen_instances = set()
        for i in range(4):
            r = httpx.post(
                lb_mcp_url,
                headers=headers_read,
                json={
                    "jsonrpc": "2.0",
                    "id": i + 1,
                    "method": "tools/call",
                    "params": {
                        "name": "get_order",
                        "arguments": {"order_id": "ORD-2026-1008"},
                        "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}},
                    },
                },
                timeout=3.0,
            )
            assert r.status_code == 200
            assert r.json()["result"]["isError"] is False
            if "x-mcp-instance" in r.headers:
                seen_instances.add(r.headers["x-mcp-instance"])
        assert len(seen_instances) == 2

        # 3. Verify read token cannot call write tool through LB
        denied = httpx.post(
            lb_mcp_url,
            headers=headers_read,
            json={
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "draft_email",
                    "arguments": {"to": "a@b.com", "subject": "Denied", "body": "Read-only must fail"},
                    "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}},
                },
            },
            timeout=3.0,
        )
        assert denied.status_code == 200 and denied.json()["result"]["isError"] is True

        # 4. Kill instance 1 while LB runs -> passive failover routes ALL requests to instance 2 cleanly!
        proc1.terminate()
        proc1.wait(timeout=5)
        for j in range(4):
            ok_after_kill = httpx.post(
                lb_mcp_url,
                headers=headers_read,
                json={
                    "jsonrpc": "2.0",
                    "id": 200 + j,
                    "method": "tools/call",
                    "params": {
                        "name": "get_order",
                        "arguments": {"order_id": "ORD-2026-1008"},
                        "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}},
                    },
                },
                timeout=5.0,
            )
            assert ok_after_kill.status_code == 200
            assert ok_after_kill.json()["result"]["isError"] is False
            assert ok_after_kill.headers.get("x-mcp-instance") == "mcp-node-2"

        hr_after = httpx.get(lb_health_url, timeout=2.0)
        assert hr_after.status_code == 200
        assert hr_after.json()["healthy_backends"] == 1

        # 5. Direct identity header propagation check with ProductionStore
        store = ProductionStore(db_path=tmp_path / "lb_auth.db")
        lb_unit = MCPLoadBalancer([f"http://127.0.0.1:{p2}"], prod_store=store)
        hdrs, err_resp = lb_unit._build_upstream_headers({"authorization": "Bearer tok-tenant-a-ops"})
        assert err_resp is None
        assert hdrs["X-Desk-Tenant-Id"] == "tenant_a"
        assert hdrs["X-Desk-MCP-Scopes"] == "read,write"
    finally:
        for p in (lb_proc, proc1, proc2):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except Exception:
                    p.kill()


