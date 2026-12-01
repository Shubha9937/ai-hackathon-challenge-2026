"""Agent tool registry extending Challenge 6 tools with search_orders, draft_email, and todo_plan.

Reuses all Challenge 6 tools (get_order, search_catalog, check_stock, calculate, search_policies)
and adds multi-step workflow capabilities needed for autonomous ReAct execution.
"""

from datetime import date, datetime
import json
from pathlib import Path
import re
import sqlite3
from typing import TYPE_CHECKING, Any, Dict, List, Optional
from pydantic import BaseModel, Field

from challenges.ch06_tool_calling.tools import MeridianToolRegistry
from models.base_client import ToolDefinition

if TYPE_CHECKING:
    from challenges.ch05_advanced_rag.hybrid_search import HybridSearchEngine

BASE_DIR = Path(__file__).resolve().parent.parent.parent
OUTBOX_DIR = BASE_DIR / "outbox"


# -----------------------------------------------------------------------------
# New Pydantic Argument Schemas for Challenge 7 Tools
# -----------------------------------------------------------------------------

class SearchOrdersArgs(BaseModel):
    customer: Optional[str] = Field(
        default=None,
        description="Customer company name or partial name filter (e.g., 'Apex', 'Apex Industrial Corp').",
    )
    status: Optional[str] = Field(
        default=None,
        description="Optional status filter (e.g., 'Processing', 'Awaiting Shipment', 'In Transit', 'Pending Review', 'Delivered', 'Cancelled').",
    )
    min_days_delayed: Optional[int] = Field(
        default=None,
        ge=0,
        description="If provided (e.g., 5), returns only open (non-Delivered, non-Cancelled) orders whose required_date is more than N days past due relative to today.",
    )
    include_items: bool = Field(
        default=True,
        description="If true, includes each order's line items (SKU, product_name, quantity) so you don't need separate get_order calls for every order.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=25,
        description="Maximum number of matching orders to return (default 5, max 25).",
    )


class DraftEmailArgs(BaseModel):
    to: str = Field(
        ...,
        min_length=3,
        description="Recipient email address (e.g., 'purchasing@apexind.com').",
    )
    subject: str = Field(
        ...,
        min_length=3,
        description="Concise, professional email subject line.",
    )
    body: str = Field(
        ...,
        min_length=10,
        description="Complete email body referencing exact order IDs, SKU stock status, and policy citations.",
    )


class TodoItem(BaseModel):
    step: str = Field(..., min_length=1, description="Short description of the planned step.")
    status: str = Field(default="pending", description="One of: pending, in_progress, done.")


class WriteTodoArgs(BaseModel):
    todos: List[TodoItem] = Field(
        ...,
        min_length=1,
        description="Ordered checklist of steps to complete the user task.",
    )


# -----------------------------------------------------------------------------
# Extended Tool Registry
# -----------------------------------------------------------------------------

class AgentToolRegistry(MeridianToolRegistry):
    """Extends MeridianToolRegistry with customer order discovery, outbox drafting, and planning."""

    def __init__(
        self,
        orders_db_path: Optional[Path] = None,
        catalog_csv_path: Optional[Path] = None,
        policy_engine: Optional["HybridSearchEngine"] = None,
        outbox_dir: Optional[Path] = None,
        reference_date: Optional[str] = None,
        enable_todo: bool = False,
    ):
        super().__init__(
            orders_db_path=orders_db_path,
            catalog_csv_path=catalog_csv_path,
            policy_engine=policy_engine,
        )
        self.outbox_dir = outbox_dir or OUTBOX_DIR
        self.reference_date = reference_date or date.today().isoformat()
        self.enable_todo = enable_todo
        self.current_todos: List[Dict[str, str]] = []

        self._specs["search_orders"] = {
            "schema": SearchOrdersArgs,
            "handler": self._run_search_orders,
            "description": (
                "Search or filter orders in the live SQLite order database by customer name, status, "
                "or delay threshold (min_days_delayed). Automatically excludes Delivered and Cancelled orders "
                "when min_days_delayed is specified. Includes customer email, required_date, days_delayed, "
                "and (by default) line items so you can inspect SKUs immediately."
            ),
            "vague_description": "Find orders.",
        }
        self._specs["draft_email"] = {
            "schema": DraftEmailArgs,
            "handler": self._run_draft_email,
            "description": (
                "Save a drafted customer email to the local outbox/ folder WITHOUT actually sending it. "
                "Always inspect orders, verify stock levels, and search policies BEFORE calling draft_email "
                "so the draft contains accurate order IDs, stock details, and policy references."
            ),
            "vague_description": "Write email.",
        }
        if self.enable_todo:
            self._specs["write_todo_list"] = {
                "schema": WriteTodoArgs,
                "handler": self._run_write_todo_list,
                "description": (
                    "Create or update a short step-by-step plan for solving a multi-step task before "
                    "executing other tools. Helps keep complex workflows organized."
                ),
                "vague_description": "Plan.",
            }

    def _run_search_orders(self, args: SearchOrdersArgs) -> Dict[str, Any]:
        if not self.orders_db_path.exists():
            return {"ok": False, "error": f"Orders database not found at {self.orders_db_path}"}

        clauses: List[str] = ["1=1"]
        params: List[Any] = []

        if args.customer:
            clauses.append("LOWER(customer) LIKE LOWER(?)")
            params.append(f"%{args.customer.strip()}%")

        if args.status:
            clauses.append("LOWER(status) = LOWER(?)")
            params.append(args.status.strip())

        if args.min_days_delayed is not None:
            clauses.append("status NOT IN ('Delivered', 'Cancelled')")
            clauses.append("CAST(julianday(?) - julianday(required_date) AS INTEGER) > ?")
            params.extend([self.reference_date, args.min_days_delayed])

        where_sql = " AND ".join(clauses)
        query_sql = f"""
            SELECT order_id, customer, customer_contact, customer_email,
                   status, order_date, required_date, shipping_carrier, total_amount,
                   CAST(julianday(?) - julianday(required_date) AS INTEGER) AS days_delayed
            FROM orders
            WHERE {where_sql}
            ORDER BY required_date DESC
            LIMIT ?
        """
        full_params = [self.reference_date] + params + [args.limit]

        count_sql = f"SELECT COUNT(*) FROM orders WHERE {where_sql}"

        conn = sqlite3.connect(str(self.orders_db_path))
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.cursor()
            cur.execute(count_sql, params)
            total_matching = int(cur.fetchone()[0])

            cur.execute(query_sql, full_params)
            orders = [dict(r) for r in cur.fetchall()]

            if args.include_items and orders:
                order_ids = [o["order_id"] for o in orders]
                placeholders = ",".join("?" for _ in order_ids)
                cur.execute(
                    f"""
                    SELECT order_id, sku, product_name, quantity, unit_price
                    FROM order_items
                    WHERE order_id IN ({placeholders})
                    ORDER BY id ASC
                    """,
                    order_ids,
                )
                items_by_order: Dict[str, List[Dict[str, Any]]] = {}
                for row in cur.fetchall():
                    d = dict(row)
                    oid = d.pop("order_id")
                    items_by_order.setdefault(oid, []).append(d)

                for o in orders:
                    o["items"] = items_by_order.get(o["order_id"], [])

            return {
                "ok": True,
                "reference_date": self.reference_date,
                "total_matching": total_matching,
                "returned_count": len(orders),
                "orders": orders,
            }
        finally:
            conn.close()

    def _run_draft_email(self, args: DraftEmailArgs) -> Dict[str, Any]:
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_recipient = re.sub(r"[^a-zA-Z0-9._-]", "_", args.to.split("@")[0])[:30] or "customer"
        filename = f"draft_{ts}_{safe_recipient}.md"
        file_path = self.outbox_dir / filename

        draft_content = (
            f"To: {args.to}\n"
            f"Subject: {args.subject}\n"
            f"Status: DRAFT (Not Sent)\n"
            f"Created: {datetime.now().isoformat(timespec='seconds')}\n"
            f"{'-' * 60}\n\n"
            f"{args.body.strip()}\n"
        )
        file_path.write_text(draft_content, encoding="utf-8")

        return {
            "ok": True,
            "sent": False,
            "saved_path": str(file_path),
            "to": args.to,
            "subject": args.subject,
            "note": "Draft email saved to outbox/ only. No email was transmitted.",
        }

    def _run_write_todo_list(self, args: WriteTodoArgs) -> Dict[str, Any]:
        self.current_todos = [t.model_dump() for t in args.todos]
        return {
            "ok": True,
            "todo_count": len(self.current_todos),
            "todos": self.current_todos,
        }
