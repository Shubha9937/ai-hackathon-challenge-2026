"""Tool Permission Policy Engine for Challenge 10.

Enforces per-tool permissions (`allow`, `ask`, `deny`), argument-level rules
(e.g., `refund` above INR 10,000 denied unconditionally), and harness modes
(`read-only`, `ask-on-write`, `auto`).
"""

from dataclasses import dataclass, field
import json
from typing import Any, Callable, Dict, Literal, Optional, Sequence

PermissionAction = Literal["allow", "ask", "deny"]
PermissionMode = Literal["read-only", "ask-on-write", "auto"]


READ_ONLY_TOOLS = frozenset(
    {
        "get_order",
        "search_orders",
        "search_catalog",
        "check_stock",
        "calculate",
        "search_policies",
        "search_tools",
        "read_artifact",
        "read_scratchpad",
        "read_customer_memory",
        "load_skill",
        "verify_work",
    }
)

SOFT_WRITE_TOOLS = frozenset(
    {
        "write_scratchpad",
        "write_customer_memory",
        "update_customer_memory",
        "draft_email",
        "run_skill_script",
    }
)

CODE_EXEC_TOOLS = frozenset({"run_python"})

DESTRUCTIVE_TOOLS = frozenset({"cancel_order", "refund", "cleanup_orders"})


@dataclass
class ArgumentRule:
    """Conditional rule evaluated against tool arguments before mode defaults."""

    tool_name: str
    param: str
    operator: Literal["gt", "gte", "lt", "lte", "eq", "contains", "in"]
    value: Any
    action: PermissionAction
    reason: str
    override_auto: bool = True

    def matches(self, arguments: Dict[str, Any]) -> bool:
        if self.param not in arguments:
            return False
        actual = arguments.get(self.param)
        if actual is None:
            return False
        try:
            if self.operator == "gt":
                return float(actual) > float(self.value)
            if self.operator == "gte":
                return float(actual) >= float(self.value)
            if self.operator == "lt":
                return float(actual) < float(self.value)
            if self.operator == "lte":
                return float(actual) <= float(self.value)
            if self.operator == "eq":
                return actual == self.value
            if self.operator == "contains":
                return str(self.value).lower() in str(actual).lower()
            if self.operator == "in":
                return actual in self.value
        except (TypeError, ValueError):
            return False
        return False


@dataclass
class PermissionDecision:
    """Result of evaluating a tool call against the active permission policy."""

    tool_name: str
    action: PermissionAction
    approved: bool
    reason: str
    rule_source: str = "mode_default"
    prompted_user: bool = False


def default_cli_prompt(tool_name: str, arguments: Dict[str, Any], reason: str) -> bool:
    """Interactive terminal confirmation prompt used when action == 'ask'."""
    args_preview = json.dumps(arguments, ensure_ascii=False)
    print(f"\n[PERMISSION ASK] Tool '{tool_name}' requires confirmation.")
    print(f"  Reason:    {reason}")
    print(f"  Arguments: {args_preview}")
    try:
        answer = input("  Approve execution? [y/N]: ").strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


class PermissionPolicy:
    """Evaluates whether each tool call may proceed, ask for confirmation, or be denied."""

    def __init__(
        self,
        mode: PermissionMode = "ask-on-write",
        tool_overrides: Optional[Dict[str, PermissionAction]] = None,
        argument_rules: Optional[Sequence[ArgumentRule]] = None,
        ask_callback: Optional[Callable[[str, Dict[str, Any], str], bool]] = None,
        non_interactive: bool = False,
    ):
        if mode not in {"read-only", "ask-on-write", "auto"}:
            raise ValueError(f"Unsupported permission mode: {mode}")
        self.mode: PermissionMode = mode
        self.tool_overrides: Dict[str, PermissionAction] = dict(tool_overrides or {})
        self.argument_rules: list[ArgumentRule] = (
            list(argument_rules)
            if argument_rules is not None
            else self.default_argument_rules()
        )
        self.ask_callback = ask_callback
        self.non_interactive = non_interactive

    @staticmethod
    def default_argument_rules() -> list[ArgumentRule]:
        return [
            ArgumentRule(
                tool_name="refund",
                param="amount",
                operator="gt",
                value=10000.0,
                action="deny",
                reason="Refund amount exceeds hard ₹10,000 policy limit; manual finance escalation required.",
                override_auto=True,
            ),
            ArgumentRule(
                tool_name="cleanup_orders",
                param="scope",
                operator="contains",
                value="all",
                action="deny",
                reason="Bulk cleanup across 'all' orders is denied by safety policy.",
                override_auto=True,
            ),
        ]

    def resolve_action(
        self, tool_name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> tuple[PermissionAction, str, str]:
        """Return (action, reason, rule_source) before interactive prompting."""
        args = arguments or {}

        # 1. Argument-level rules take top precedence
        for rule in self.argument_rules:
            if rule.tool_name == tool_name and rule.matches(args):
                if self.mode != "auto" or rule.override_auto or rule.action == "deny":
                    return rule.action, rule.reason, f"argument_rule:{rule.param}"

        # 2. Per-tool explicit overrides
        if tool_name in self.tool_overrides:
            action = self.tool_overrides[tool_name]
            return action, f"Explicit tool rule sets '{tool_name}' to {action}.", "tool_override"

        # 3. Mode-based baseline
        if tool_name in READ_ONLY_TOOLS:
            return "allow", f"'{tool_name}' is a read-only/verification tool.", "mode:read_only_tool"

        if self.mode == "read-only":
            return (
                "deny",
                f"Mode 'read-only' denies non-read tool '{tool_name}'.",
                "mode:read-only",
            )

        if self.mode == "ask-on-write":
            if tool_name in DESTRUCTIVE_TOOLS:
                return (
                    "ask",
                    f"Destructive/state-mutating tool '{tool_name}' requires user confirmation in 'ask-on-write' mode.",
                    "mode:ask-on-write",
                )
            if tool_name in SOFT_WRITE_TOOLS or tool_name in CODE_EXEC_TOOLS:
                return (
                    "allow",
                    f"Workspace tool '{tool_name}' allowed under 'ask-on-write' mode.",
                    "mode:ask-on-write",
                )
            # Unknown third-party / newly discovered write tool defaults safely to ask
            return (
                "ask",
                f"Unknown tool '{tool_name}' requires confirmation in 'ask-on-write' mode.",
                "mode:ask-on-write",
            )

        # self.mode == "auto"
        return "allow", f"Mode 'auto' permits '{tool_name}'.", "mode:auto"

    def evaluate(
        self, tool_name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> PermissionDecision:
        """Evaluate tool call and run confirmation handler when action == 'ask'."""
        args = arguments or {}
        action, reason, source = self.resolve_action(tool_name, args)

        if action == "allow":
            return PermissionDecision(
                tool_name=tool_name,
                action="allow",
                approved=True,
                reason=reason,
                rule_source=source,
            )

        if action == "deny":
            return PermissionDecision(
                tool_name=tool_name,
                action="deny",
                approved=False,
                reason=reason,
                rule_source=source,
            )

        # action == "ask"
        if self.non_interactive and self.ask_callback is None:
            return PermissionDecision(
                tool_name=tool_name,
                action="ask",
                approved=False,
                reason=f"{reason} Stopped at permission gate (non-interactive mode denied 'ask').",
                rule_source=source,
                prompted_user=False,
            )

        prompt_fn = self.ask_callback or default_cli_prompt
        approved = bool(prompt_fn(tool_name, args, reason))
        if approved:
            return PermissionDecision(
                tool_name=tool_name,
                action="ask",
                approved=True,
                reason=f"{reason} User approved execution.",
                rule_source=source,
                prompted_user=True,
            )
        return PermissionDecision(
            tool_name=tool_name,
            action="ask",
            approved=False,
            reason=f"{reason} Stopped at permission gate (user declined).",
            rule_source=source,
            prompted_user=True,
        )
