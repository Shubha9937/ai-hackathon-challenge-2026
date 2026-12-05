"""Stateless MCP Server Load Balancer with Active Health Checks & Transparent Failover (Challenge 8 & 15)."""

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import anyio
import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
import uvicorn


@dataclass
class MCPBackendState:
    url: str
    healthy: bool = True
    consecutive_failures: int = 0
    total_requests: int = 0
    total_failures: int = 0
    last_checked_at: float = 0.0
    unhealthy_until: float = 0.0
    instance_id: str = ""
    last_error: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


def _validate_backend_url(url: str) -> str:
    cleaned = str(url or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid MCP backend URL: '{url}'")
    return cleaned


class MCPLoadBalancer:
    """Round-robin + health-checked proxy load balancer across multiple meridian-ops MCP instances."""

    def __init__(
        self,
        backend_urls: List[str],
        health_interval_seconds: float = 5.0,
        unhealthy_cooldown_seconds: float = 10.0,
        request_timeout_seconds: float = 10.0,
        prod_store: Optional[Any] = None,
    ):
        if not backend_urls:
            raise ValueError("At least one MCP backend URL is required.")
        self.backends: List[MCPBackendState] = [
            MCPBackendState(url=_validate_backend_url(u)) for u in backend_urls
        ]
        self.health_interval_seconds = max(0.5, float(health_interval_seconds))
        self.unhealthy_cooldown_seconds = max(0.5, float(unhealthy_cooldown_seconds))
        self.request_timeout_seconds = max(0.5, float(request_timeout_seconds))
        self.prod_store = prod_store
        self._lock = threading.Lock()
        self._rr_cursor = 0

    def _next_candidate_indices(self) -> List[int]:
        """Return backend indices in round-robin order prioritizing healthy or cooldown-expired backends."""
        now = time.time()
        with self._lock:
            n = len(self.backends)
            start = self._rr_cursor % n
            self._rr_cursor = (self._rr_cursor + 1) % n
            healthy_idxs: List[int] = []
            recovering_idxs: List[int] = []
            for offset in range(n):
                idx = (start + offset) % n
                b = self.backends[idx]
                if b.healthy:
                    healthy_idxs.append(idx)
                elif now >= b.unhealthy_until:
                    recovering_idxs.append(idx)
            # Only fall back to hard-down backends if zero healthy/recovering exist
            if healthy_idxs or recovering_idxs:
                return healthy_idxs + recovering_idxs
            return [(start + offset) % n for offset in range(n)]

    def mark_failure(self, idx: int, error: str) -> None:
        now = time.time()
        with self._lock:
            b = self.backends[idx]
            b.consecutive_failures += 1
            b.total_failures += 1
            b.healthy = False
            b.unhealthy_until = now + self.unhealthy_cooldown_seconds
            b.last_error = str(error)[:240]

    def mark_success(self, idx: int, instance_id: str = "") -> None:
        now = time.time()
        with self._lock:
            b = self.backends[idx]
            b.healthy = True
            b.consecutive_failures = 0
            b.unhealthy_until = 0.0
            b.last_error = ""
            b.last_checked_at = now
            if instance_id:
                b.instance_id = instance_id

    async def probe_backend(self, client: httpx.AsyncClient, idx: int) -> bool:
        b = self.backends[idx]
        try:
            resp = await client.get(f"{b.url}/health", timeout=min(2.0, self.request_timeout_seconds))
            if resp.status_code == 200:
                data = resp.json() if resp.content else {}
                self.mark_success(idx, instance_id=str(data.get("instance_id", "")))
                return True
            self.mark_failure(idx, f"HTTP {resp.status_code} from /health")
            return False
        except Exception as exc:
            self.mark_failure(idx, str(exc))
            return False

    async def refresh_health(self) -> Dict[str, Any]:
        async with httpx.AsyncClient() as client:
            for idx in range(len(self.backends)):
                await self.probe_backend(client, idx)
        return self.status_snapshot()

    def status_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            items = [
                {
                    "url": b.url,
                    "instance_id": b.instance_id,
                    "healthy": b.healthy,
                    "consecutive_failures": b.consecutive_failures,
                    "total_requests": b.total_requests,
                    "total_failures": b.total_failures,
                    "last_error": b.last_error,
                }
                for b in self.backends
            ]
        healthy_count = sum(1 for item in items if item["healthy"])
        return {
            "status": "ok" if healthy_count > 0 else "degraded",
            "healthy_backends": healthy_count,
            "total_backends": len(items),
            "backends": items,
        }

    def _build_upstream_headers(self, incoming_headers: Any) -> Tuple[Dict[str, str], Optional[Response]]:
        """Copy safe headers and attach verified identity/permission scopes derived strictly from token auth."""
        forwarded: Dict[str, str] = {}
        for h in ("authorization", "accept", "content-type", "mcp-session-id", "last-event-id"):
            val = incoming_headers.get(h)
            if val:
                forwarded[h] = val

        # Strip any client-supplied identity spoofing headers before verification
        auth_val = incoming_headers.get("authorization", "")
        bearer_token = ""
        if auth_val.lower().startswith("bearer "):
            bearer_token = auth_val.split(" ", 1)[1].strip()

        if self.prod_store is not None:
            if not bearer_token:
                return forwarded, JSONResponse({"error": "Unauthorized: missing Bearer token"}, status_code=401)
            principal = self.prod_store.authenticate(bearer_token)
            if principal is None:
                return forwarded, JSONResponse({"error": "Unauthorized: invalid or revoked token"}, status_code=401)
            forwarded["X-Desk-Tenant-Id"] = principal.tenant_id
            forwarded["X-Desk-User-Id"] = principal.user_id
            forwarded["X-Desk-Role"] = principal.role
            forwarded["X-Desk-Permission-Mode"] = principal.permission_mode
            forwarded["X-Desk-MCP-Scopes"] = ",".join(principal.mcp_scopes())
        return forwarded, None

    async def forward_mcp_request(
        self,
        method: str,
        body: bytes,
        incoming_headers: Any,
    ) -> Response:
        """Forward an MCP HTTP request across backends with automatic failover."""
        upstream_headers, auth_err = self._build_upstream_headers(incoming_headers)
        if auth_err is not None:
            return auth_err

        candidates = self._next_candidate_indices()
        last_error = "No healthy MCP backends available"

        async with httpx.AsyncClient(timeout=self.request_timeout_seconds) as client:
            for idx in candidates:
                b = self.backends[idx]
                with self._lock:
                    b.total_requests += 1
                try:
                    upstream_resp = await client.request(
                        method=method,
                        url=f"{b.url}/mcp",
                        content=body if body else None,
                        headers=upstream_headers,
                    )
                    if upstream_resp.status_code >= 500:
                        last_error = f"Backend {b.url} returned HTTP {upstream_resp.status_code}"
                        self.mark_failure(idx, last_error)
                        continue
                    inst = upstream_resp.headers.get("x-mcp-instance", b.instance_id)
                    self.mark_success(idx, instance_id=inst)

                    resp_headers: Dict[str, str] = {}
                    for h in ("content-type", "mcp-session-id", "www-authenticate"):
                        if h in upstream_resp.headers:
                            resp_headers[h] = upstream_resp.headers[h]
                    if inst:
                        resp_headers["X-MCP-Instance"] = inst
                    resp_headers["X-MCP-LB-Backend"] = b.url
                    return Response(
                        content=upstream_resp.content,
                        status_code=upstream_resp.status_code,
                        headers=resp_headers,
                    )
                except (httpx.HTTPError, OSError) as exc:
                    last_error = f"{b.url}: {exc}"
                    self.mark_failure(idx, last_error)
                    continue

        return JSONResponse(
            {"error": "All MCP backends unavailable", "details": last_error},
            status_code=503,
        )


def create_mcp_lb_app(
    backend_urls: List[str],
    health_interval_seconds: float = 5.0,
    unhealthy_cooldown_seconds: float = 10.0,
    prod_store: Optional[Any] = None,
) -> Tuple[Starlette, MCPLoadBalancer]:
    """Create Starlette ASGI load balancer app for multiple stateless HTTP MCP backends."""
    lb = MCPLoadBalancer(
        backend_urls=backend_urls,
        health_interval_seconds=health_interval_seconds,
        unhealthy_cooldown_seconds=unhealthy_cooldown_seconds,
        prod_store=prod_store,
    )

    @asynccontextmanager
    async def _lifespan(_app: Starlette):
        stop_ev = anyio.Event()

        async def _probe_loop() -> None:
            while not stop_ev.is_set():
                try:
                    await lb.refresh_health()
                except Exception:
                    pass
                with anyio.move_on_after(lb.health_interval_seconds):
                    await stop_ev.wait()

        async with anyio.create_task_group() as tg:
            tg.start_soon(_probe_loop)
            try:
                yield
            finally:
                stop_ev.set()

    async def health_ep(_request: Request) -> JSONResponse:
        snap = await lb.refresh_health()
        status_code = 200 if snap["healthy_backends"] > 0 else 503
        return JSONResponse(snap, status_code=status_code)

    async def mcp_proxy_ep(request: Request) -> Response:
        body = await request.body()
        return await lb.forward_mcp_request(request.method, body, request.headers)

    app = Starlette(
        routes=[
            Route("/health", health_ep, methods=["GET"]),
            Route("/mcp", mcp_proxy_ep, methods=["GET", "POST", "DELETE", "OPTIONS"]),
        ],
        lifespan=_lifespan,
    )
    return app, lb


def run_mcp_lb(
    host: str = "127.0.0.1",
    port: int = 8760,
    backend_urls: Optional[List[str]] = None,
) -> None:
    """Launch MCP Load Balancer HTTP server."""
    urls = backend_urls or [
        u.strip()
        for u in os.getenv("MCP_BACKEND_URLS", "http://127.0.0.1:8765,http://127.0.0.1:8766").split(",")
        if u.strip()
    ]
    app, _ = create_mcp_lb_app(urls)
    uvicorn.run(app, host=host, port=port, log_level="warning")
