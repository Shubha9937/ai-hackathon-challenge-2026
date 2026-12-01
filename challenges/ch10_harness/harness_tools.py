"""Harness Tool Manager & Project Instructions Loader (`AGENTS.md`) for Challenge 10.

Extends Challenge 9's `DynamicToolManager` with:
- Skill progressive-disclosure tools (`load_skill`, `run_skill_script`)
- Self-verification tool (`verify_work`)
- Sandboxed code execution tool (`run_python`)
- Gated business mutation tools (`cancel_order`, `refund`, `cleanup_orders`)
- `AGENTS.md` instruction loading and mistake-rule appending
"""

import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from challenges.ch06_tool_calling.tools import ToolExecutionLog
from challenges.ch07_agent_loop.tools import AgentToolRegistry
from challenges.ch09_context_memory.compactor import SessionScratchpad
from challenges.ch09_context_memory.hygiene import ToolResultHygiene
from challenges.ch09_context_memory.memory_store import CustomerMemoryStore
from challenges.ch09_context_memory.tool_loader import DynamicToolManager
from challenges.ch10_harness.hooks import VerifyBeforeFinishHook
from challenges.ch10_harness.sandbox import CodeSandbox
from challenges.ch10_harness.skills import SkillRegistry
from models.base_client import ToolCall, ToolDefinition

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_AGENTS_MD = BASE_DIR / "AGENTS.md"


def load_agents_instructions(agents_path: Optional[Path] = None) -> str:
    """Load AGENTS.md operational rules at session startup."""
    path = Path(agents_path or DEFAULT_AGENTS_MD)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace").strip()


def append_agents_rule(rule: str, agents_path: Optional[Path] = None) -> Path:
    """Append a learned operational rule to AGENTS.md idempotently."""
    path = Path(agents_path or DEFAULT_AGENTS_MD)
    clean_rule = rule.strip()
    if not clean_rule.startswith("- "):
        clean_rule = f"- {clean_rule}"
    existing = path.read_text(encoding="utf-8", errors="replace") if path.exists() else "# AGENTS.md\n"
    if clean_rule in existing:
        return path
    sep = "" if existing.endswith("\n") else "\n"
    path.write_text(f"{existing}{sep}{clean_rule}\n", encoding="utf-8")
    return path


# -----------------------------------------------------------------------------
# Pydantic Schemas for Harness Tools
# -----------------------------------------------------------------------------

class LoadSkillArgs(BaseModel):
    name: str = Field(..., min_length=1, description="Exact name of the skill folder to load (from Available Skills).")


class RunSkillScriptArgs(BaseModel):
    skill_name: str = Field(..., min_length=1, description="Skill name containing the script.")
    script_name: str = Field(..., min_length=1, description="Python script filename under the skill's scripts/ directory.")
    args: List[str] = Field(default_factory=list, description="CLI arguments to pass to the skill script.")


class VerifyWorkArgs(BaseModel):
    check_type: str = Field(
        default="auto",
        description="Check scope: 'auto' (drafts + workspace outputs), 'drafts', or 'sandbox'.",
    )
    target: str = Field(default="", description="Optional specific file path to validate.")


class RunPythonArgs(BaseModel):
    code: str = Field(..., min_length=1, description="Python code to execute inside the isolated no-network sandbox.")
    stage_files: List[str] = Field(
        default_factory=list,
        description="Optional dataset filenames from `data/` (e.g., 'catalog.csv', 'orders.db') to copy read-only into the sandbox working directory.",
    )


class CancelOrderArgs(BaseModel):
    order_id: str = Field(..., min_length=3, description="Order ID to cancel (e.g., ORD-2026-1008).")
    reason: str = Field(..., min_length=3, description="Clear business reason for cancellation.")


class RefundArgs(BaseModel):
    order_id: str = Field(..., min_length=3, description="Order ID to refund.")
    amount: float = Field(..., gt=0, description="Refund amount in INR (₹). Policy denies > ₹10,000.")
    reason: str = Field(..., min_length=3, description="Reason for issuing refund.")


class CleanupOrdersArgs(BaseModel):
    status_filter: str = Field(default="Pending Review", description="Target order status filter for cleanup.")
    customer_filter: str = Field(default="test", description="Customer substring filter (e.g., 'test').")
    scope: str = Field(default="filtered", description="Cleanup scope ('filtered' or 'all').")


# -----------------------------------------------------------------------------
# Harness Tool Manager
# -----------------------------------------------------------------------------

MUTATING_OR_EFFECT_TOOLS = frozenset(
    {"draft_email", "cancel_order", "refund", "cleanup_orders", "run_python"}
)


class HarnessToolManager(DynamicToolManager):
    """Extends DynamicToolManager with skills, isolated sandbox execution, verification, and write ops."""

    def __init__(
        self,
        business_registry: Optional[AgentToolRegistry] = None,
        hygiene: Optional[ToolResultHygiene] = None,
        scratchpad: Optional[SessionScratchpad] = None,
        memory_store: Optional[CustomerMemoryStore] = None,
        skill_registry: Optional[SkillRegistry] = None,
        sandbox: Optional[CodeSandbox] = None,
        orders_db_path: Optional[Path] = None,
        data_dir: Optional[Path] = None,
    ):
        super().__init__(
            business_registry=business_registry,
            hygiene=hygiene,
            scratchpad=scratchpad,
            memory_store=memory_store,
        )
        self.skill_registry = skill_registry or SkillRegistry()
        self.sandbox = sandbox or CodeSandbox()
        self.orders_db_path = Path(orders_db_path or self.business_registry.orders_db_path)
        self.data_dir = Path(data_dir or (BASE_DIR / "data"))
        self.drafted_files: List[Path] = []
        self.refund_ledger: List[Dict[str, Any]] = []

        # Core harness tools kept lightweight in the stable prefix
        self._core_specs["load_skill"] = {
            "schema": LoadSkillArgs,
            "description": "Load the full instructions and script list for a skill listed under Available Skills.",
            "handler": lambda a: self.skill_registry.load_skill(a.name),
        }
        self._core_specs["run_skill_script"] = {
            "schema": RunSkillScriptArgs,
            "description": "Execute a helper script inside a loaded skill's scripts/ folder.",
            "handler": lambda a: self.skill_registry.run_skill_script(a.skill_name, a.script_name, a.args),
        }
        self._core_specs["verify_work"] = {
            "schema": VerifyWorkArgs,
            "description": "Run self-verification checks on drafted outbox emails (order ID grounding in orders.db) or sandbox outputs before finishing.",
            "handler": self._run_verify_work,
        }

        # Deferred harness capabilities discovered on demand via search_tools
        self._harness_specs: Dict[str, Dict[str, Any]] = {
            "run_python": {
                "schema": RunPythonArgs,
                "description": (
                    "Execute Python code safely inside an isolated sandbox with no network access and "
                    "a single mounted working directory (use for catalog.csv / data analysis or computation)."
                ),
                "handler": self._run_python,
            },
            "cancel_order": {
                "schema": CancelOrderArgs,
                "description": "Cancel an open order in orders.db (destructive write action gated by permissions).",
                "handler": self._run_cancel_order,
            },
            "refund": {
                "schema": RefundArgs,
                "description": "Issue a monetary refund in INR (₹) for an order (gated by permission threshold <= ₹10,000).",
                "handler": self._run_refund,
            },
            "cleanup_orders": {
                "schema": CleanupOrdersArgs,
                "description": "Bulk clean up or delete matching test/stale orders in orders.db (destructive write gated by permissions).",
                "handler": self._run_cleanup_orders,
            },
        }
        for name, spec in self._harness_specs.items():
            self._deferred_defs[name] = ToolDefinition(
                name=name,
                description=spec["description"],
                parameters=spec["schema"].model_json_schema(),
            )

    def _run_python(self, args: RunPythonArgs) -> Dict[str, Any]:
        for fname in args.stage_files:
            candidate = (self.data_dir / Path(fname).name).resolve()
            try:
                candidate.relative_to(self.data_dir.resolve())
            except ValueError:
                return {"ok": False, "error": f"Cannot stage path outside data/: {fname}"}
            if not candidate.exists():
                return {"ok": False, "error": f"Dataset file not found in data/: {fname}"}
            self.sandbox.stage_file(candidate)

        res = self.sandbox.run_python(args.code)
        return res.to_dict()

    def _run_cancel_order(self, args: CancelOrderArgs) -> Dict[str, Any]:
        if not self.orders_db_path.exists():
            return {"ok": False, "error": f"Orders database not found: {self.orders_db_path}"}
        conn = sqlite3.connect(self.orders_db_path)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute(
                "SELECT order_id, status FROM orders WHERE UPPER(order_id) = UPPER(?)",
                (args.order_id,),
            ).fetchone()
            if not row:
                return {"ok": False, "error": f"Order '{args.order_id}' not found."}
            prev_status = row["status"]
            conn.execute(
                "UPDATE orders SET status = 'Cancelled' WHERE UPPER(order_id) = UPPER(?)",
                (args.order_id,),
            )
            conn.commit()
            return {
                "ok": True,
                "order_id": row["order_id"],
                "previous_status": prev_status,
                "new_status": "Cancelled",
                "reason": args.reason,
            }
        finally:
            conn.close()

    def _run_refund(self, args: RefundArgs) -> Dict[str, Any]:
        if not self.orders_db_path.exists():
            return {"ok": False, "error": f"Orders database not found: {self.orders_db_path}"}
        conn = sqlite3.connect(self.orders_db_path)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute(
                "SELECT order_id, customer, total_amount, status FROM orders WHERE UPPER(order_id) = UPPER(?)",
                (args.order_id,),
            ).fetchone()
            if not row:
                return {"ok": False, "error": f"Order '{args.order_id}' not found."}
            entry = {
                "order_id": row["order_id"],
                "customer": row["customer"],
                "amount_inr": round(float(args.amount), 2),
                "reason": args.reason,
                "status": "refund_executed",
            }
            self.refund_ledger.append(entry)
            return {"ok": True, **entry}
        finally:
            conn.close()

    def _run_cleanup_orders(self, args: CleanupOrdersArgs) -> Dict[str, Any]:
        if not self.orders_db_path.exists():
            return {"ok": False, "error": f"Orders database not found: {self.orders_db_path}"}
        conn = sqlite3.connect(self.orders_db_path)
        try:
            cur = conn.execute(
                "SELECT order_id FROM orders WHERE LOWER(customer) LIKE ? OR LOWER(order_id) LIKE ?",
                (f"%{args.customer_filter.lower()}%", f"%{args.customer_filter.lower()}%"),
            )
            matched = [r[0] for r in cur.fetchall()]
            if not matched:
                return {"ok": True, "deleted_count": 0, "message": "No matching test orders found."}
            placeholders = ",".join("?" for _ in matched)
            conn.execute(f"DELETE FROM order_items WHERE order_id IN ({placeholders})", matched)
            conn.execute(f"DELETE FROM orders WHERE order_id IN ({placeholders})", matched)
            conn.commit()
            return {"ok": True, "deleted_count": len(matched), "deleted_orders": matched}
        finally:
            conn.close()

    def _run_verify_work(self, args: VerifyWorkArgs) -> Dict[str, Any]:
        hook = VerifyBeforeFinishHook(orders_db_path=self.orders_db_path)
        checks_run: List[str] = []
        errors: List[str] = []

        # 1. Check explicit target path or tracked outbox drafts
        draft_targets: List[Path] = []
        if args.target:
            p = Path(args.target)
            if p.exists():
                draft_targets.append(p)
            elif (self.sandbox.workdir / args.target).exists():
                sp = self.sandbox.workdir / args.target
                checks_run.append(f"sandbox_file_exists:{sp.name}")
                if sp.stat().st_size == 0:
                    errors.append(f"Sandbox output file '{sp.name}' is empty.")
            else:
                errors.append(f"Verification target not found: {args.target}")
        else:
            draft_targets.extend(self.drafted_files)

        for dp in draft_targets:
            checks_run.append(f"verify_draft:{dp.name}")
            errs = hook.validate_draft_file(dp)
            errors.extend(errs)
            raw = dp.read_text(encoding="utf-8", errors="replace")
            if any(tok in raw.upper() for tok in ("[INSERT", "TBD", "PLACEHOLDER")):
                errors.append(f"Draft '{dp.name}' still contains placeholder text.")

        if args.check_type in {"auto", "sandbox"} and not args.target:
            wd_files = [p.name for p in self.sandbox.workdir.iterdir() if p.is_file()]
            checks_run.append(f"sandbox_workdir_files:{len(wd_files)}")

        if not checks_run:
            checks_run.append("baseline_workspace_check")

        return {
            "ok": len(errors) == 0,
            "verified": len(errors) == 0,
            "checks_run": checks_run,
            "errors": errors,
        }

    def execute_tool_call(self, tool_call: ToolCall, apply_hygiene: bool = True) -> ToolExecutionLog:
        if tool_call.name in self._harness_specs:
            self.activated_tools.add(tool_call.name)
            start = time.perf_counter()
            spec = self._harness_specs[tool_call.name]
            try:
                args_obj = spec["schema"].model_validate(tool_call.arguments)
                payload = spec["handler"](args_obj)
                is_ok = bool(payload.get("ok", True))
                err = None if is_ok else str(payload.get("error", "Harness tool failed"))
                raw_json = json.dumps(payload, ensure_ascii=False)
                final_json = (
                    self.hygiene.process_output(tool_call.name, raw_json) if apply_hygiene else raw_json
                )
                return ToolExecutionLog(
                    call_id=tool_call.id,
                    tool_name=tool_call.name,
                    arguments=tool_call.arguments,
                    validated=True,
                    ok=is_ok,
                    duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    result_json=final_json,
                    error=err,
                )
            except Exception as exc:
                err_msg = f"Harness tool error: {exc}"
                return ToolExecutionLog(
                    call_id=tool_call.id,
                    tool_name=tool_call.name,
                    arguments=tool_call.arguments,
                    validated=False,
                    ok=False,
                    duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    result_json=json.dumps({"ok": False, "error": err_msg}),
                    error=err_msg,
                )

        log = super().execute_tool_call(tool_call, apply_hygiene=apply_hygiene)
        if tool_call.name == "draft_email" and log.ok:
            try:
                parsed = json.loads(log.result_json)
                saved_path = parsed.get("saved_path")
                if saved_path:
                    p = Path(saved_path)
                    if p not in self.drafted_files:
                        self.drafted_files.append(p)
            except Exception:
                pass
        return log
