"""Lifecycle Hooks Engine for Challenge 10 (Pre-Tool, Post-Tool, On-Stop).

Provides pluggable callbacks that can log, modify arguments/results, or block actions:
- AuditLogHook: appends redacted structured JSONL audit entries for every tool & stop check.
- VerifyBeforeFinishHook: on stop, ensures any drafted outbox email references a real order
  in orders.db and verifies self-verification checks passed before declaring completion.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable, Dict, List, Optional, Protocol

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_ORDERS_DB = BASE_DIR / "data" / "orders.db"
ORDER_ID_RE = re.compile(r"\b(?:ORD-\d{4}-\d{3,6}|MS-\d{3,6})\b", re.IGNORECASE)
SECRET_KEYS_RE = re.compile(r"(api_key|token|secret|password)", re.IGNORECASE)


@dataclass
class HookToolContext:
    """Context passed to pre-tool and post-tool hooks."""

    session_id: str
    step_idx: int
    tool_name: str
    arguments: Dict[str, Any]


@dataclass
class PreToolResult:
    """Aggregate result from running pre-tool hooks."""

    allowed: bool = True
    arguments: Dict[str, Any] = field(default_factory=dict)
    block_reason: str = ""
    hook_name: str = ""
    modifications: List[str] = field(default_factory=list)


@dataclass
class PostToolResult:
    """Aggregate result from running post-tool hooks."""

    allowed: bool = True
    result_json: str = ""
    block_reason: str = ""
    hook_name: str = ""


@dataclass
class StopHookContext:
    """Context passed to on-stop hooks before the agent finishes."""

    session_id: str
    step_idx: int
    task: str
    final_answer: str
    drafted_files: List[Path] = field(default_factory=list)
    mutating_tools_called: List[str] = field(default_factory=list)
    verified_after_last_write: bool = False
    require_self_verification: bool = True


@dataclass
class StopHookResult:
    """Aggregate result from on-stop hooks."""

    allowed: bool = True
    block_reason: str = ""
    hook_name: str = ""


class PreToolHook(Protocol):
    name: str

    def on_pre_tool(self, ctx: HookToolContext) -> PreToolResult: ...


class PostToolHook(Protocol):
    name: str

    def on_post_tool(
        self, ctx: HookToolContext, result_json: str, ok: bool, duration_ms: float
    ) -> PostToolResult: ...


class OnStopHook(Protocol):
    name: str

    def on_stop(self, ctx: StopHookContext) -> StopHookResult: ...


def _sanitize_args_for_audit(arguments: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for k, v in arguments.items():
        if SECRET_KEYS_RE.search(k):
            clean[k] = "***REDACTED***"
        elif isinstance(v, str) and len(v) > 300:
            clean[k] = v[:300] + f"...[{len(v)} chars]"
        else:
            clean[k] = v
    return clean


class AuditLogHook:
    """Writes every pre-tool, post-tool, and on-stop event to an audit JSONL log."""

    name = "audit_log"

    def __init__(self, audit_log_path: Path):
        self.audit_log_path = Path(audit_log_path)
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.entries: List[Dict[str, Any]] = []

    def _append(self, entry: Dict[str, Any]) -> None:
        entry["timestamp"] = datetime.now(timezone.utc).isoformat()
        self.entries.append(entry)
        with self.audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def on_pre_tool(self, ctx: HookToolContext) -> PreToolResult:
        self._append(
            {
                "phase": "pre_tool",
                "session_id": ctx.session_id,
                "step": ctx.step_idx,
                "tool": ctx.tool_name,
                "arguments": _sanitize_args_for_audit(ctx.arguments),
            }
        )
        return PreToolResult(allowed=True, arguments=dict(ctx.arguments), hook_name=self.name)

    def on_post_tool(
        self, ctx: HookToolContext, result_json: str, ok: bool, duration_ms: float
    ) -> PostToolResult:
        self._append(
            {
                "phase": "post_tool",
                "session_id": ctx.session_id,
                "step": ctx.step_idx,
                "tool": ctx.tool_name,
                "ok": ok,
                "duration_ms": round(duration_ms, 2),
                "result_chars": len(result_json),
            }
        )
        return PostToolResult(allowed=True, result_json=result_json, hook_name=self.name)

    def on_stop(self, ctx: StopHookContext) -> StopHookResult:
        self._append(
            {
                "phase": "on_stop",
                "session_id": ctx.session_id,
                "step": ctx.step_idx,
                "drafts_checked": len(ctx.drafted_files),
                "verified_after_last_write": ctx.verified_after_last_write,
            }
        )
        return StopHookResult(allowed=True, hook_name=self.name)

    def record_custom(self, phase: str, **payload: Any) -> None:
        self._append({"phase": phase, **payload})


class VerifyBeforeFinishHook:
    """On-stop hook verifying draft emails reference real orders and checks ran."""

    name = "verify_before_finish"

    def __init__(self, orders_db_path: Optional[Path] = None):
        self.orders_db_path = Path(orders_db_path or DEFAULT_ORDERS_DB)

    def _order_exists(self, order_id: str) -> bool:
        if not self.orders_db_path.exists():
            return False
        conn = sqlite3.connect(self.orders_db_path)
        try:
            row = conn.execute(
                "SELECT 1 FROM orders WHERE UPPER(order_id) = UPPER(?) LIMIT 1",
                (order_id,),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def validate_draft_file(self, draft_path: Path) -> List[str]:
        """Return list of validation errors for a single drafted email file."""
        errors: List[str] = []
        if not draft_path.exists():
            return [f"Draft file missing: {draft_path}"]

        raw = draft_path.read_text(encoding="utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
            text_blob = f"{parsed.get('subject', '')}\n{parsed.get('body', '')}"
        except json.JSONDecodeError:
            text_blob = raw

        found_ids = [m.upper() for m in ORDER_ID_RE.findall(text_blob)]
        if not found_ids:
            errors.append(
                f"Draft '{draft_path.name}' does not reference any order ID (e.g., ORD-2026-XXXX)."
            )
            return errors

        missing = [oid for oid in sorted(set(found_ids)) if not self._order_exists(oid)]
        if missing:
            errors.append(
                f"Draft '{draft_path.name}' references non-existent order ID(s) not found in orders.db: {', '.join(missing)}."
            )
        return errors

    def on_stop(self, ctx: StopHookContext) -> StopHookResult:
        # 1. Verify any drafted outbox emails actually reference real orders in orders.db
        all_errors: List[str] = []
        for draft_path in ctx.drafted_files:
            all_errors.extend(self.validate_draft_file(draft_path))

        if all_errors:
            return StopHookResult(
                allowed=False,
                hook_name=self.name,
                block_reason=(
                    "Verify-Before-Finish blocked completion: "
                    + " ".join(all_errors)
                    + " Lookup real order IDs via get_order/search_orders and revise or verify the draft."
                ),
            )

        # 2. Self-verification check when state-changing or sandbox code tools ran
        if (
            ctx.require_self_verification
            and ctx.mutating_tools_called
            and not ctx.verified_after_last_write
        ):
            return StopHookResult(
                allowed=False,
                hook_name=self.name,
                block_reason=(
                    "Self-verification gate: tools with side effects or outputs ran "
                    f"({', '.join(ctx.mutating_tools_called)}), but no verification check ran afterward. "
                    "Call `verify_work` before declaring the task done."
                ),
            )

        return StopHookResult(allowed=True, hook_name=self.name)


class HookManager:
    """Registry orchestrating pre-tool, post-tool, and on-stop hook pipelines."""

    def __init__(
        self,
        pre_hooks: Optional[List[Any]] = None,
        post_hooks: Optional[List[Any]] = None,
        stop_hooks: Optional[List[Any]] = None,
    ):
        self.pre_hooks: List[Any] = list(pre_hooks or [])
        self.post_hooks: List[Any] = list(post_hooks or [])
        self.stop_hooks: List[Any] = list(stop_hooks or [])

    def run_pre_tool(self, ctx: HookToolContext) -> PreToolResult:
        current_args = dict(ctx.arguments)
        mods: List[str] = []
        for hook in self.pre_hooks:
            hook_ctx = HookToolContext(
                session_id=ctx.session_id,
                step_idx=ctx.step_idx,
                tool_name=ctx.tool_name,
                arguments=current_args,
            )
            res: PreToolResult = hook.on_pre_tool(hook_ctx)
            if res.modifications:
                mods.extend(res.modifications)
            if not res.allowed:
                return PreToolResult(
                    allowed=False,
                    arguments=current_args,
                    block_reason=res.block_reason or f"Blocked by pre_tool hook '{getattr(hook, 'name', 'hook')}'",
                    hook_name=getattr(hook, "name", "unknown"),
                    modifications=mods,
                )
            if res.arguments:
                current_args = dict(res.arguments)
        return PreToolResult(allowed=True, arguments=current_args, modifications=mods)

    def run_post_tool(
        self, ctx: HookToolContext, result_json: str, ok: bool, duration_ms: float
    ) -> PostToolResult:
        current_result = result_json
        for hook in self.post_hooks:
            res: PostToolResult = hook.on_post_tool(ctx, current_result, ok, duration_ms)
            if not res.allowed:
                return PostToolResult(
                    allowed=False,
                    result_json=current_result,
                    block_reason=res.block_reason or f"Blocked by post_tool hook '{getattr(hook, 'name', 'hook')}'",
                    hook_name=getattr(hook, "name", "unknown"),
                )
            if res.result_json:
                current_result = res.result_json
        return PostToolResult(allowed=True, result_json=current_result)

    def run_on_stop(self, ctx: StopHookContext) -> StopHookResult:
        for hook in self.stop_hooks:
            res: StopHookResult = hook.on_stop(ctx)
            if not res.allowed:
                return res
        return StopHookResult(allowed=True)
