"""Meridian Ops MCP Server (Challenge 8).

Exposes Meridian Supply Co. business capabilities behind the Model Context Protocol:
- Tools: get_order, search_orders, search_catalog, check_stock, calculate,
         search_policies (read scope), and draft_email (write scope)
- Resources: meridian://policies and meridian://policies/{filename}
- Prompt: delay-apology

Transports:
- stdio: local transport for IDE assistants and MCP Inspector
- streamable-http: stateless HTTP transport targeting MCP 2026-07-28 revision
                   with Bearer token authentication and read/write scopes.
"""

import argparse
import hmac
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
import uvicorn

from challenges.ch07_agent_loop.tools import AgentToolRegistry
from models.base_client import ToolCall

# All logging MUST go to stderr so stdio JSON-RPC pipe remains uncorrupted.
logging.basicConfig(
    level=logging.WARNING,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
POLICIES_DIR = BASE_DIR / "data" / "policies"

DEFAULT_READ_TOKEN = "meridian-read-token"
DEFAULT_WRITE_TOKEN = "meridian-write-token"


class MeridianTokenVerifier(TokenVerifier):
    """Bearer token verifier enforcing read and write scopes for HTTP transport.

    Supports both static MCP tokens and Challenge 15 `ProductionStore` principals
    (propagating OIDC/API tenant identity and permission scopes into MCP tools).
    """

    def __init__(
        self,
        token_scopes: Optional[Dict[str, List[str]]] = None,
        prod_store: Optional[Any] = None,
    ):
        self.prod_store = prod_store
        if token_scopes is not None:
            self.token_scopes = token_scopes
        else:
            prod_mode = (
                os.getenv("DESK_PRODUCTION_MODE", "").strip() == "1"
                or os.getenv("DESK_ENV", "").strip().lower() == "production"
            )
            read_tok = os.getenv("MCP_READ_TOKEN", "").strip()
            write_tok = os.getenv("MCP_WRITE_TOKEN", "").strip()
            if prod_mode:
                if not read_tok and not write_tok and prod_store is None:
                    raise RuntimeError(
                        "MCP_READ_TOKEN/MCP_WRITE_TOKEN or prod_store must be configured when production mode is active."
                    )
                self.token_scopes = {}
                if read_tok:
                    self.token_scopes[read_tok] = ["read"]
                if write_tok:
                    self.token_scopes[write_tok] = ["read", "write"]
            else:
                self.token_scopes = {
                    read_tok or DEFAULT_READ_TOKEN: ["read"],
                    write_tok or DEFAULT_WRITE_TOKEN: ["read", "write"],
                }

    async def verify_token(self, token: str) -> Optional[AccessToken]:
        if self.prod_store is not None:
            principal = self.prod_store.authenticate(token)
            if principal is not None:
                return AccessToken(
                    token=token,
                    client_id=f"{principal.tenant_id}:{principal.user_id}",
                    scopes=principal.mcp_scopes(),
                )
        matched_scopes: Optional[List[str]] = None
        for known_tok, scopes in self.token_scopes.items():
            if hmac.compare_digest(token, known_tok):
                matched_scopes = list(scopes)
        if not matched_scopes:
            return None
        return AccessToken(
            token=token,
            client_id="meridian-client",
            scopes=matched_scopes,
        )


def _require_scope(required_scope: str, tool_name: str) -> None:
    """Enforce read/write scope when an HTTP AccessToken is present."""
    token = get_access_token()
    if token is None:
        # Local stdio transport has no HTTP bearer token; allow full local execution.
        return
    if required_scope not in token.scopes:
        raise ToolError(
            f"Forbidden: tool '{tool_name}' requires '{required_scope}' scope "
            f"(token scopes={token.scopes})."
        )


def create_meridian_mcp_server(
    registry: Optional[AgentToolRegistry] = None,
    policies_dir: Optional[Path] = None,
    enable_http_auth: bool = False,
    token_scopes: Optional[Dict[str, List[str]]] = None,
    server_url: str = "http://127.0.0.1:8765",
    prod_store: Optional[Any] = None,
) -> MCPServer:
    """Create and configure the `meridian-ops` MCPServer instance."""
    active_registry = registry or AgentToolRegistry()
    active_policies_dir = policies_dir or POLICIES_DIR

    server_kwargs: Dict[str, Any] = {
        "name": "meridian-ops",
        "title": "Meridian Supply Co. Operations MCP Server",
        "description": "Orders, catalog, stock, safe arithmetic calculator, policies RAG, and outbox drafting.",
        "version": "1.0.0",
        "log_level": "WARNING",
    }

    if enable_http_auth:
        server_kwargs["token_verifier"] = MeridianTokenVerifier(
            token_scopes=token_scopes,
            prod_store=prod_store,
        )
        server_kwargs["auth"] = AuthSettings(
            issuer_url=server_url,
            resource_server_url=server_url,
            required_scopes=["read"],
            validate_token_resource=False,
        )

    mcp = MCPServer(**server_kwargs)

    def _dispatch(tool_name: str, arguments: Dict[str, Any], required_scope: str) -> Dict[str, Any]:
        _require_scope(required_scope, tool_name)
        log = active_registry.execute_tool_call(
            ToolCall(id=f"mcp_{tool_name}", name=tool_name, arguments=arguments)
        )
        payload = json.loads(log.result_json)
        if not log.ok:
            raise ToolError(payload.get("error", f"Tool '{tool_name}' failed"))
        return payload

    # -------------------------------------------------------------------------
    # Tools (Read Scope)
    # -------------------------------------------------------------------------

    @mcp.tool(
        name="get_order",
        description="Look up a customer order in live SQLite orders.db by order_id (e.g., ORD-2026-1008).",
        annotations=ToolAnnotations(title="Get Order", read_only_hint=True, idempotent_hint=True),
    )
    def get_order(order_id: str) -> Dict[str, Any]:
        return _dispatch("get_order", {"order_id": order_id}, "read")

    @mcp.tool(
        name="search_orders",
        description="Filter customer orders by customer name, status, and min_days_delayed with line items.",
        annotations=ToolAnnotations(title="Search Orders", read_only_hint=True, idempotent_hint=True),
    )
    def search_orders(
        customer: Optional[str] = None,
        status: Optional[str] = None,
        min_days_delayed: Optional[int] = None,
        include_items: bool = True,
        limit: int = 5,
    ) -> Dict[str, Any]:
        args = {
            "customer": customer,
            "status": status,
            "min_days_delayed": min_days_delayed,
            "include_items": include_items,
            "limit": limit,
        }
        return _dispatch("search_orders", args, "read")

    @mcp.tool(
        name="search_catalog",
        description="Search Meridian's 200-item industrial catalog by keywords and optional filters.",
        annotations=ToolAnnotations(title="Search Catalog", read_only_hint=True, idempotent_hint=True),
    )
    def search_catalog(
        query: str = "",
        category: Optional[str] = None,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
        in_stock: Optional[bool] = None,
    ) -> Dict[str, Any]:
        filters: Dict[str, Any] = {}
        if category is not None:
            filters["category"] = category
        if min_price is not None:
            filters["min_price"] = min_price
        if max_price is not None:
            filters["max_price"] = max_price
        if in_stock is not None:
            filters["in_stock"] = in_stock
        args: Dict[str, Any] = {"query": query, "filters": filters or None}
        return _dispatch("search_catalog", args, "read")

    @mcp.tool(
        name="check_stock",
        description="Check warehouse stock level and unit price for an exact SKU (e.g., MS-VLV-0200).",
        annotations=ToolAnnotations(title="Check Stock", read_only_hint=True, idempotent_hint=True),
    )
    def check_stock(sku: str) -> Dict[str, Any]:
        return _dispatch("check_stock", {"sku": sku}, "read")

    @mcp.tool(
        name="calculate",
        description="Safely evaluate arithmetic expressions (+, -, *, /, //, %, **) with no eval().",
        annotations=ToolAnnotations(title="Safe Calculator", read_only_hint=True, idempotent_hint=True),
    )
    def calculate(expression: str) -> Dict[str, Any]:
        return _dispatch("calculate", {"expression": expression}, "read")

    @mcp.tool(
        name="search_policies",
        description="Search Meridian official policies using Challenge 5 Hybrid RAG + temporal reranking.",
        annotations=ToolAnnotations(title="Search Policies", read_only_hint=True, idempotent_hint=True),
    )
    def search_policies(query: str) -> Dict[str, Any]:
        return _dispatch("search_policies", {"query": query}, "read")

    # -------------------------------------------------------------------------
    # Tools (Write Scope)
    # -------------------------------------------------------------------------

    @mcp.tool(
        name="draft_email",
        description="Save a drafted customer email to outbox/ without sending. Requires 'write' scope.",
        annotations=ToolAnnotations(
            title="Draft Outbox Email",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
        ),
    )
    def draft_email(to: str, subject: str, body: str) -> Dict[str, Any]:
        return _dispatch("draft_email", {"to": to, "subject": subject, "body": body}, "write")

    # -------------------------------------------------------------------------
    # Resources: Policy Documents
    # -------------------------------------------------------------------------

    @mcp.resource(
        "meridian://policies",
        name="policy-index",
        title="Meridian Policy Documents Index",
        description="JSON index of all available Meridian Supply Co. policy Markdown files.",
        mime_type="application/json",
    )
    def list_policy_index() -> str:
        files = sorted(p.name for p in active_policies_dir.glob("*.md"))
        return json.dumps(
            {
                "count": len(files),
                "policies": [
                    {"filename": name, "uri": f"meridian://policies/{name}"} for name in files
                ],
            },
            indent=2,
        )

    @mcp.resource(
        "meridian://policies/{filename}",
        name="policy-document",
        title="Meridian Policy Markdown Document",
        description="Read the full Markdown content of a specific policy document by filename.",
        mime_type="text/markdown",
    )
    def read_policy_document(filename: str) -> str:
        safe_name = Path(filename).name
        target = active_policies_dir / safe_name
        if not target.exists() or target.suffix != ".md":
            raise FileNotFoundError(f"Policy document '{safe_name}' not found.")
        return target.read_text(encoding="utf-8")

    # -------------------------------------------------------------------------
    # Prompt: delay-apology
    # -------------------------------------------------------------------------

    @mcp.prompt(
        name="delay-apology",
        title="Delayed Order Apology Prompt",
        description="Structured prompt for drafting a customer apology quoting Meridian shipping policy and stock status.",
    )
    def delay_apology(customer: str, order_id: str, stock_summary: str = "verified in stock") -> str:
        return (
            f"Draft a concise, empathetic B2B customer apology email to {customer} regarding delayed "
            f"order {order_id}. State the current inventory status ({stock_summary}), quote the "
            f"exact relevant clause from Meridian's governing policy document (meridian://policies/"
            f"standard_shipping_policy.md), and confirm next steps without fabricating ship dates."
        )

    return mcp


def create_meridian_http_app(
    host: str = "127.0.0.1",
    port: int = 8765,
    instance_id: Optional[str] = None,
    token_scopes: Optional[Dict[str, List[str]]] = None,
    prod_store: Optional[Any] = None,
):
    """Build Starlette HTTP MCP app exposing authenticated `/mcp` and liveness `/health`."""
    from starlette.applications import Starlette
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Mount, Route

    resolved_instance = instance_id or os.getenv("MCP_INSTANCE_ID", f"mcp-{port}")
    mcp = create_meridian_mcp_server(
        enable_http_auth=True,
        token_scopes=token_scopes,
        server_url=f"http://{host}:{port}",
        prod_store=prod_store,
    )
    mcp_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
        host=host,
    )

    async def _health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "meridian-ops-mcp", "instance_id": resolved_instance})

    outer = Starlette(
        routes=[
            Route("/health", _health, methods=["GET"]),
            Mount("/", app=mcp_app),
        ],
        lifespan=mcp_app.router.lifespan_context,
    )

    class _InstanceHeaderMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            resp = await call_next(request)
            resp.headers.setdefault("X-MCP-Instance", resolved_instance)
            return resp

    outer.add_middleware(_InstanceHeaderMiddleware)
    return outer


def run_http_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    instance_id: Optional[str] = None,
) -> None:
    """Launch stateless Streamable HTTP MCP server with Bearer auth (2026-07-28 spec)."""
    app = create_meridian_http_app(host=host, port=port, instance_id=instance_id)
    uvicorn.run(app, host=host, port=port, log_level="warning")


def main(args: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Meridian Ops MCP Server (stdio or stateless HTTP)")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="Transport protocol: stdio (default) or stateless Streamable HTTP",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP bind port (default: 8765)")
    parser.add_argument("--instance-id", default=None, help="Optional MCP instance identifier for load balancing")
    parsed = parser.parse_args(args)

    if parsed.transport == "http":
        run_http_server(host=parsed.host, port=parsed.port, instance_id=parsed.instance_id)
    else:
        mcp = create_meridian_mcp_server(enable_http_auth=False)
        mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
