"""Agent2Agent (A2A) Service & Client for the Meridian Pricing Auditor (Challenge 12).

Exposes `PricingAuditorAgent` over A2A HTTP + JSON-RPC 2.0 using Starlette:
- GET  /.well-known/agent-card.json  (and /.well-known/agent.json) -> A2A Agent Card
- POST /a2a -> JSON-RPC 2.0 (`tasks/send`, `tasks/get`) returning structured PricingBatchReport
"""

import asyncio
from pathlib import Path
from typing import Any, Dict, Optional
import uuid

import anyio
import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from challenges.ch12_multi_agent.blackboard import AuditBlackboard
from challenges.ch12_multi_agent.subagents import (
    PricingAuditorAgent,
    PricingBatchReport,
    SubagentBudget,
)
from models.base_client import BaseModelClient


def build_pricing_agent_card(base_url: str = "http://127.0.0.1:8767") -> Dict[str, Any]:
    """Build standard A2A Agent Card metadata describing Pricing Auditor skills."""
    clean_base = base_url.rstrip("/")
    return {
        "name": "Meridian Pricing Auditor Agent",
        "description": (
            "Audits batched Meridian Supply Co. order line items against official catalog.csv prices "
            "via blackboard artifact handles and returns compact structured findings."
        ),
        "url": f"{clean_base}/a2a",
        "version": "1.0.0",
        "protocolVersion": "0.2.5",
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": False,
        },
        "defaultInputModes": ["application/json"],
        "defaultOutputModes": ["application/json"],
        "skills": [
            {
                "id": "audit-order-batch-pricing",
                "name": "Audit Order Batch Pricing",
                "description": "Scan a blackboard batch JSON slice against catalog unit prices and emit discrepancy report.",
                "tags": ["pricing", "audit", "meridian"],
            }
        ],
    }


def create_a2a_app(
    pricing_agent_factory: Optional[Any] = None,
    base_url: str = "http://127.0.0.1:8767",
) -> Starlette:
    """Create Starlette ASGI app implementing A2A Agent Card + JSON-RPC 2.0 task dispatch."""
    tasks_store: Dict[str, Dict[str, Any]] = {}
    factory = pricing_agent_factory or (lambda: PricingAuditorAgent())

    async def agent_card_endpoint(request: Request) -> JSONResponse:
        card = build_pricing_agent_card(base_url=str(request.base_url).rstrip("/") or base_url)
        return JSONResponse(card)

    async def a2a_rpc_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception as exc:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                status_code=400,
            )

        rpc_id = payload.get("id")
        method = payload.get("method", "")
        params = payload.get("params") or {}

        if method == "tasks/get":
            tid = str(params.get("id", ""))
            task = tasks_store.get(tid)
            if not task:
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32001, "message": f"Task '{tid}' not found."}},
                    status_code=404,
                )
            return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "result": task})

        if method != "tasks/send":
            return JSONResponse(
                {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32601, "message": f"Method not found: {method}"}},
                status_code=404,
            )

        task_id = str(params.get("id") or f"task_{uuid.uuid4().hex[:10]}")
        message = params.get("message") or {}
        parts = message.get("parts") or []
        data_payload: Dict[str, Any] = {}
        for part in parts:
            if isinstance(part, dict) and part.get("type") == "data":
                data_payload = dict(part.get("data") or {})
                break

        batch_path_str = data_payload.get("batch_path")
        run_id = str(data_payload.get("run_id") or "a2a_default")
        store_root = data_payload.get("store_root")

        if not batch_path_str:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32602, "message": "Missing data.batch_path parameter."}},
                status_code=400,
            )

        if data_payload.get("simulate_error"):
            task_err = {
                "id": task_id,
                "status": {"state": "failed", "message": "Simulated remote A2A worker crash."},
            }
            tasks_store[task_id] = task_err
            return JSONResponse(
                {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32000, "message": "Simulated remote A2A worker crash."}},
                status_code=500,
            )

        def _execute_worker() -> Dict[str, Any]:
            agent = factory()
            bb = AuditBlackboard(
                run_id=run_id,
                store_root=Path(store_root) if store_root else None,
            )
            report = agent.run_batch(Path(batch_path_str), bb)
            return report.model_dump()

        try:
            report_dict = await anyio.to_thread.run_sync(_execute_worker)
        except Exception as exc:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32000, "message": str(exc)}},
                status_code=500,
            )

        task_result = {
            "id": task_id,
            "status": {"state": "completed"},
            "artifacts": [
                {
                    "name": "pricing_batch_report",
                    "parts": [{"type": "data", "data": report_dict}],
                }
            ],
        }
        tasks_store[task_id] = task_result
        return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "result": task_result})

    routes = [
        Route("/.well-known/agent-card.json", agent_card_endpoint, methods=["GET"]),
        Route("/.well-known/agent.json", agent_card_endpoint, methods=["GET"]),
        Route("/a2a", a2a_rpc_endpoint, methods=["POST"]),
    ]
    return Starlette(routes=routes)


class A2APricingClient:
    """Thread-safe A2A client communicating over live HTTP URL or in-process ASGI app."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        asgi_app: Optional[Starlette] = None,
        timeout_seconds: float = 30.0,
    ):
        if not base_url and asgi_app is None:
            raise ValueError("Provide either `base_url` or `asgi_app` to A2APricingClient.")
        self.base_url = base_url.rstrip("/") if base_url else None
        self.asgi_app = asgi_app
        self.timeout_seconds = timeout_seconds

    def fetch_agent_card(self) -> Dict[str, Any]:
        if self.base_url:
            with httpx.Client(base_url=self.base_url, timeout=self.timeout_seconds) as client:
                resp = client.get("/.well-known/agent-card.json")
                resp.raise_for_status()
                return resp.json()

        async def _get() -> Dict[str, Any]:
            transport = httpx.ASGITransport(app=self.asgi_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://a2a.local", timeout=self.timeout_seconds) as client:
                resp = await client.get("/.well-known/agent-card.json")
                resp.raise_for_status()
                return resp.json()

        return asyncio.run(_get())

    def send_pricing_batch_task(
        self,
        batch_path: Path,
        run_id: str,
        store_root: Path,
        simulate_error: bool = False,
    ) -> PricingBatchReport:
        rpc_req = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tasks/send",
            "params": {
                "id": f"a2a_{uuid.uuid4().hex[:10]}",
                "message": {
                    "role": "user",
                    "parts": [
                        {
                            "type": "data",
                            "data": {
                                "batch_path": str(batch_path),
                                "run_id": run_id,
                                "store_root": str(store_root),
                                "simulate_error": simulate_error,
                            },
                        }
                    ],
                },
            },
        }

        if self.base_url:
            with httpx.Client(base_url=self.base_url, timeout=self.timeout_seconds) as client:
                resp = client.post("/a2a", json=rpc_req)
                resp.raise_for_status()
                payload = resp.json()
        else:
            async def _post() -> Dict[str, Any]:
                transport = httpx.ASGITransport(app=self.asgi_app)
                async with httpx.AsyncClient(transport=transport, base_url="http://a2a.local", timeout=self.timeout_seconds) as client:
                    resp = await client.post("/a2a", json=rpc_req)
                    resp.raise_for_status()
                    return resp.json()

            payload = asyncio.run(_post())

        if "error" in payload:
            raise RuntimeError(f"A2A remote error: {payload['error']}")
        report_data = payload["result"]["artifacts"][0]["parts"][0]["data"]
        return PricingBatchReport.model_validate(report_data)
