"""Operational tools, argument validators, and execution registry for Challenge 6.

Implements the five core Meridian Supply Co. tools:
1. get_order(order_id)              - Live order lookup in data/orders.db
2. search_catalog(query, filters)   - Product catalog search across data/catalog.csv
3. check_stock(sku)                 - Exact SKU inventory check
4. calculate(expression)            - Safe AST-based arithmetic calculator
5. search_policies(query)           - Wraps Challenge 5 hybrid RAG policy retriever

All arguments are validated with Pydantic before execution. Failures are caught and
returned as structured JSON error payloads so the model can recover gracefully.
"""

import csv
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional
from pydantic import BaseModel, Field, ValidationError

from challenges.ch06_tool_calling.calculator import SafeCalculationError, safe_evaluate
from models.base_client import ToolCall, ToolDefinition

if TYPE_CHECKING:
    from challenges.ch05_advanced_rag.hybrid_search import HybridSearchEngine
    from challenges.ch05_advanced_rag.reranker import AdvancedReranker

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
ORDERS_DB_PATH = DATA_DIR / "orders.db"
CATALOG_CSV_PATH = DATA_DIR / "catalog.csv"


# -----------------------------------------------------------------------------
# Pydantic Argument Schemas (Validation & JSON Schema Generation)
# -----------------------------------------------------------------------------

class GetOrderArgs(BaseModel):
    order_id: str = Field(
        ...,
        min_length=1,
        description="Exact Meridian order ID (for example: 'ORD-2026-1008' or 'MS-10422').",
    )


class CatalogFilters(BaseModel):
    category: Optional[str] = Field(
        default=None,
        description="Filter by exact or partial category name (e.g., 'Valves', 'Pumps', 'Gaskets').",
    )
    min_price: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Minimum unit price in USD (inclusive).",
    )
    max_price: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Maximum unit price in USD (inclusive).",
    )
    in_stock: Optional[bool] = Field(
        default=None,
        description="If true, return only items with stock > 0; if false, return only out-of-stock items.",
    )


class SearchCatalogArgs(BaseModel):
    query: str = Field(
        default="",
        description="Keywords, SKU fragment, product name, or technical spec (e.g., 'ball valve 2 inch', 'ANSI 300', 'slurry pump'). Can be empty when filtering solely by category/price.",
    )
    filters: Optional[CatalogFilters] = Field(
        default=None,
        description="Optional structured filters for category, price range, and stock availability.",
    )


class CheckStockArgs(BaseModel):
    sku: str = Field(
        ...,
        min_length=1,
        description="Exact Meridian SKU code in format MS-XXX-YYYY (for example: 'MS-VLV-0200').",
    )


class CalculateArgs(BaseModel):
    expression: str = Field(
        ...,
        min_length=1,
        description="Pure arithmetic expression using +, -, *, /, //, %, **, parentheses, and numbers without commas or currency symbols (e.g., '340 * 1875 * (1 - 0.12)').",
    )


class SearchPoliciesArgs(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Natural-language policy search query (e.g., 'bulk discount tiers for 340 units', 'delayed order apology policy', '2025 return window').",
    )


# -----------------------------------------------------------------------------
# Execution Log Record
# -----------------------------------------------------------------------------

class ToolExecutionLog(BaseModel):
    """Structured telemetry record for every tool invocation."""
    call_id: str
    tool_name: str
    arguments: Dict[str, Any]
    validated: bool
    ok: bool
    duration_ms: float
    result_json: str
    error: Optional[str] = None


# -----------------------------------------------------------------------------
# Tool Registry & Execution Implementations
# -----------------------------------------------------------------------------

class MeridianToolRegistry:
    """Provides validated tool definitions and executes them safely against Meridian data."""

    def __init__(
        self,
        orders_db_path: Optional[Path] = None,
        catalog_csv_path: Optional[Path] = None,
        policy_engine: Optional["HybridSearchEngine"] = None,
    ):
        self.orders_db_path = orders_db_path or ORDERS_DB_PATH
        self.catalog_csv_path = catalog_csv_path or CATALOG_CSV_PATH
        self._policy_engine = policy_engine
        self._reranker: Optional["AdvancedReranker"] = None

        self._specs: Dict[str, Dict[str, Any]] = {
            "get_order": {
                "schema": GetOrderArgs,
                "handler": self._run_get_order,
                "description": (
                    "Look up a customer order in the live SQLite order database by its order ID "
                    "(e.g., 'ORD-2026-1008'). Returns order status (Processing, Awaiting Shipment, "
                    "In Transit, Delivered, Cancelled, Pending Review), customer details, order/required "
                    "dates, shipping carrier, total amount, and line items with SKUs and quantities. "
                    "Use this whenever the user asks about the status, carrier, dates, or contents of a specific order."
                ),
                "vague_description": "Get order info.",
            },
            "search_catalog": {
                "schema": SearchCatalogArgs,
                "handler": self._run_search_catalog,
                "description": (
                    "Search Meridian Supply Co.'s 200-item industrial product catalog by keywords "
                    "(product name, specs, material, pressure rating) and optional filters "
                    "(category, min_price, max_price, in_stock). Returns up to 10 matching products "
                    "with SKU, name, category, unit_price, stock, and specifications. Use this when the user "
                    "describes an item in words or asks for products matching criteria rather than an exact SKU."
                ),
                "vague_description": "Search products.",
            },
            "check_stock": {
                "schema": CheckStockArgs,
                "handler": self._run_check_stock,
                "description": (
                    "Check real-time warehouse stock level and unit price for ONE exact product SKU "
                    "(format: 'MS-XXX-YYYY', e.g., 'MS-VLV-0200'). Returns stock quantity, unit price, "
                    "in_stock boolean, and specifications. Prefer this over search_catalog when you already have an exact SKU."
                ),
                "vague_description": "Check item.",
            },
            "calculate": {
                "schema": CalculateArgs,
                "handler": self._run_calculate,
                "description": (
                    "Safely evaluate deterministic arithmetic expressions (totals, percentages, bulk discounts, "
                    "taxes, freight fees, margins). ALWAYS call this tool for any arithmetic rather than doing "
                    "mental math. Input must be a valid math expression using numbers, +, -, *, /, **, parentheses "
                    "(no currency symbols like '$' or '₹', and no commas inside numbers)."
                ),
                "vague_description": "Do math.",
            },
            "search_policies": {
                "schema": SearchPoliciesArgs,
                "handler": self._run_search_policies,
                "description": (
                    "Search Meridian Supply Co.'s official company policy documents (returns, restocking fees, "
                    "warranties, bulk discount tiers, credit terms, emergency expedited fees, hazmat, cancellations, "
                    "damaged freight claims). Automatically prioritizes current governing 2025/2026 policies over "
                    "superseded 2024 editions. Always cite returned chunk citations in your final answer."
                ),
                "vague_description": "Search text.",
            },
        }

    def get_tool_definitions(self, vague_tool: Optional[str] = None) -> List[ToolDefinition]:
        """Return canonical ToolDefinition objects for model APIs.

        Args:
            vague_tool: Optional tool name whose description is intentionally replaced
                        with a vague description (for the Challenge 6 Stretch experiment).
        """
        defs: List[ToolDefinition] = []
        for name, spec in self._specs.items():
            schema_cls: type[BaseModel] = spec["schema"]
            desc = spec["vague_description"] if vague_tool == name else spec["description"]
            defs.append(
                ToolDefinition(
                    name=name,
                    description=desc,
                    parameters=schema_cls.model_json_schema(),
                )
            )
        return defs

    def _get_policy_engine(self) -> "HybridSearchEngine":
        """Lazily initialize and ingest Challenge 5 hybrid search engine."""
        from challenges.ch05_advanced_rag.hybrid_search import HybridSearchEngine

        if self._policy_engine is None:
            engine = HybridSearchEngine()
            engine.ingest(index_catalog=False)
            self._policy_engine = engine
        elif not self._policy_engine.chunks:
            self._policy_engine.ingest(index_catalog=False)
        return self._policy_engine

    def _get_reranker(self) -> "AdvancedReranker":
        if self._reranker is None:
            from challenges.ch05_advanced_rag.reranker import AdvancedReranker

            self._reranker = AdvancedReranker(filter_superseded=True)
        return self._reranker

    def _load_catalog(self) -> List[Dict[str, str]]:
        """Read catalog rows from CSV."""
        if not self.catalog_csv_path.exists():
            raise FileNotFoundError(f"Catalog file not found at {self.catalog_csv_path}")
        with open(self.catalog_csv_path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    # -------------------------------------------------------------------------
    # Concrete Tool Implementations
    # -------------------------------------------------------------------------

    def _run_get_order(self, args: GetOrderArgs) -> Dict[str, Any]:
        if not self.orders_db_path.exists():
            return {"ok": False, "error": f"Orders database not found at {self.orders_db_path}"}

        order_id = args.order_id.strip()
        conn = sqlite3.connect(str(self.orders_db_path))
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT order_id, customer, customer_contact, customer_email,
                       status, order_date, required_date, shipping_carrier, total_amount
                FROM orders
                WHERE UPPER(order_id) = UPPER(?)
                """,
                (order_id,),
            )
            order_row = cur.fetchone()
            if not order_row:
                return {
                    "ok": False,
                    "error": f"Order '{order_id}' was not found in the database.",
                }

            cur.execute(
                """
                SELECT sku, product_name, quantity, unit_price, line_total
                FROM order_items
                WHERE order_id = ?
                ORDER BY id ASC
                """,
                (order_row["order_id"],),
            )
            items = [dict(r) for r in cur.fetchall()]
            result = dict(order_row)
            result["items"] = items
            result["ok"] = True
            return result
        finally:
            conn.close()

    def _run_search_catalog(self, args: SearchCatalogArgs) -> Dict[str, Any]:
        rows = self._load_catalog()
        query_terms = [t for t in args.query.lower().split() if t]
        filters = args.filters

        matches: List[Dict[str, Any]] = []
        for row in rows:
            sku = (row.get("sku") or "").strip()
            name = (row.get("name") or "").strip()
            category = (row.get("category") or "").strip()
            specs = (row.get("specifications") or "").strip()
            unit_price = float(row.get("unit_price") or 0.0)
            stock = int(float(row.get("stock") or 0))

            if filters:
                if filters.category and filters.category.lower() not in category.lower():
                    continue
                if filters.min_price is not None and unit_price < filters.min_price:
                    continue
                if filters.max_price is not None and unit_price > filters.max_price:
                    continue
                if filters.in_stock is True and stock <= 0:
                    continue
                if filters.in_stock is False and stock > 0:
                    continue

            haystack = f"{sku} {name} {category} {specs}".lower()
            matched_terms = sum(1 for term in query_terms if term in haystack)
            if query_terms and matched_terms == 0:
                continue
            score = matched_terms
            if query_terms and matched_terms == len(query_terms):
                score += 5
            if args.query and args.query.lower() in sku.lower():
                score += 10

            matches.append({
                "sku": sku,
                "name": name,
                "category": category,
                "unit_price": unit_price,
                "stock": stock,
                "specifications": specs,
                "_score": score,
            })

        matches.sort(key=lambda x: (-x["_score"], x["sku"]))
        total_matches = len(matches)
        top_matches = [{k: v for k, v in m.items() if k != "_score"} for m in matches[:10]]

        return {
            "ok": True,
            "query": args.query,
            "total_matches": total_matches,
            "returned_count": len(top_matches),
            "items": top_matches,
        }

    def _run_check_stock(self, args: CheckStockArgs) -> Dict[str, Any]:
        target_sku = args.sku.strip().upper()
        rows = self._load_catalog()

        for row in rows:
            sku = (row.get("sku") or "").strip()
            if sku.upper() == target_sku:
                stock = int(float(row.get("stock") or 0))
                unit_price = float(row.get("unit_price") or 0.0)
                return {
                    "ok": True,
                    "sku": sku,
                    "name": (row.get("name") or "").strip(),
                    "category": (row.get("category") or "").strip(),
                    "unit_price": unit_price,
                    "stock": stock,
                    "in_stock": stock > 0,
                    "specifications": (row.get("specifications") or "").strip(),
                }

        return {
            "ok": False,
            "error": f"SKU '{args.sku}' was not found in the product catalog.",
        }

    def _run_calculate(self, args: CalculateArgs) -> Dict[str, Any]:
        try:
            result = safe_evaluate(args.expression)
            rounded = round(result, 4) if isinstance(result, float) else result
            return {
                "ok": True,
                "expression": args.expression,
                "result": rounded,
            }
        except SafeCalculationError as err:
            return {
                "ok": False,
                "expression": args.expression,
                "error": str(err),
            }

    def _run_search_policies(self, args: SearchPoliciesArgs) -> Dict[str, Any]:
        engine = self._get_policy_engine()
        candidates = engine.hybrid_search(query=args.query, top_k=20)
        top_chunks = self._get_reranker().rerank(candidates=candidates, query=args.query, top_n=4)

        excerpts = []
        for res in top_chunks:
            c = res.chunk
            excerpts.append({
                "citation": c.citation,
                "document": c.doc_name,
                "title": c.title,
                "section": c.section,
                "status": c.status,
                "effective_date": c.effective_date,
                "content": c.raw_content,
            })

        return {
            "ok": True,
            "query": args.query,
            "count": len(excerpts),
            "policies": excerpts,
        }

    # -------------------------------------------------------------------------
    # Validated Execution Dispatcher
    # -------------------------------------------------------------------------

    def execute_tool_call(self, tool_call: ToolCall) -> ToolExecutionLog:
        """Validate arguments, execute the requested tool, and return a structured log."""
        start = time.perf_counter()

        def _finish(ok: bool, payload: Dict[str, Any], validated: bool, err: Optional[str] = None) -> ToolExecutionLog:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            serialized = json.dumps(payload, ensure_ascii=False)
            if ok:
                logger.info(
                    "TOOL CALL OK name=%s id=%s args=%s duration_ms=%.2f",
                    tool_call.name, tool_call.id, tool_call.arguments, duration_ms,
                )
            else:
                logger.warning(
                    "TOOL CALL ERR name=%s id=%s args=%s error=%s duration_ms=%.2f",
                    tool_call.name, tool_call.id, tool_call.arguments, err or payload.get("error"), duration_ms,
                )
            return ToolExecutionLog(
                call_id=tool_call.id,
                tool_name=tool_call.name,
                arguments=tool_call.arguments,
                validated=validated,
                ok=ok,
                duration_ms=duration_ms,
                result_json=serialized,
                error=err,
            )

        if tool_call.parse_error:
            msg = f"Argument JSON parsing failed: {tool_call.parse_error}"
            return _finish(False, {"ok": False, "error": msg}, validated=False, err=msg)

        spec = self._specs.get(tool_call.name)
        if spec is None:
            msg = f"Unknown tool '{tool_call.name}'. Available tools: {sorted(self._specs)}"
            return _finish(False, {"ok": False, "error": msg}, validated=False, err=msg)

        schema_cls: type[BaseModel] = spec["schema"]
        handler: Callable[[Any], Dict[str, Any]] = spec["handler"]

        try:
            validated_args = schema_cls.model_validate(tool_call.arguments)
        except ValidationError as exc:
            msg = f"Argument validation failed for '{tool_call.name}': {exc}"
            return _finish(False, {"ok": False, "error": msg}, validated=False, err=msg)

        try:
            result_payload = handler(validated_args)
            is_ok = bool(result_payload.get("ok", True))
            err_msg = None if is_ok else str(result_payload.get("error", "Tool reported failure"))
            return _finish(is_ok, result_payload, validated=True, err=err_msg)
        except Exception as exc:
            msg = f"Unexpected tool execution error in '{tool_call.name}': {exc}"
            return _finish(False, {"ok": False, "error": msg}, validated=True, err=msg)
