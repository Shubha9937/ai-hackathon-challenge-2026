"""Challenge 6 – Tool Calling: Single-round tool execution with live DB, catalog, calculator, and RAG.

Implements the Challenge 6 round-trip:
1. Send user question + tool definitions to model.
2. Model emits zero, one, or multiple (parallel) tool calls.
3. Validate arguments with Pydantic, execute tools safely, log every call.
4. Return tool results (including structured errors) to the model for its final answer.

NOTE: Intentionally restricted to a SINGLE round of tool calling (multi-step loops
are built in Challenge 7).
"""

import argparse
from dataclasses import dataclass, field
import logging
import sys
from typing import List, Optional

from challenges.ch06_tool_calling.tools import MeridianToolRegistry, ToolExecutionLog
from config.settings import ConfigurationError
from models import (
    BaseModelClient,
    ChatMessage,
    ModelClientError,
    ModelResponse,
    TokenUsage,
    ToolCall,
    get_client,
)

TOOL_SYSTEM_PROMPT = """You are Desk, the customer operations assistant for Meridian Supply Co.

You have access to operational tools to look up live orders in SQLite, search the product catalog, check SKU stock levels, run exact arithmetic calculations, and search Meridian policy documents.

RULES:
1. Never guess live order statuses, stock quantities, product prices, or policy numbers from memory—call the appropriate tool.
2. Never do mental arithmetic for discounts, totals, or percentages—ALWAYS call the `calculate` tool.
3. You may call multiple tools in the same turn when you need independent facts at once (for example, checking policy and calculating, or checking two SKUs).
4. If a tool returns an error (such as an unknown order ID or missing SKU), explain the issue clearly and politely without inventing data.
5. Cite policy document tags (e.g., [returns_policy_2025.md#...]) whenever quoting policy rules.
"""


@dataclass
class ToolTurnResult:
    """Complete result of a Challenge 6 single-round tool interaction."""
    final_answer: str
    provider: str
    model: str
    tool_logs: List[ToolExecutionLog] = field(default_factory=list)
    total_usage: TokenUsage = field(default_factory=TokenUsage)
    total_cost_usd: float = 0.0
    total_latency_seconds: float = 0.0
    rounds: int = 1
    pending_additional_tool_calls: List[ToolCall] = field(default_factory=list)


def ask_with_tools(
    question: str,
    registry: Optional[MeridianToolRegistry] = None,
    client: Optional[BaseModelClient] = None,
    provider: Optional[str] = None,
    vague_tool: Optional[str] = None,
    max_tokens: int = 800,
) -> ToolTurnResult:
    """Execute one round-trip of tool calling: prompt -> tool calls -> tool results -> answer."""
    active_registry = registry or MeridianToolRegistry()
    active_client = client or get_client(provider=provider)
    tool_defs = active_registry.get_tool_definitions(vague_tool=vague_tool)

    messages: List[ChatMessage] = [ChatMessage(role="user", content=question)]

    # Round 1: Ask model (it may emit 0, 1, or multiple parallel tool calls)
    resp1: ModelResponse = active_client.chat_with_tools(
        messages=messages,
        tools=tool_defs,
        system=TOOL_SYSTEM_PROMPT,
        max_tokens=max_tokens,
    )

    total_in = resp1.usage.input_tokens
    total_out = resp1.usage.output_tokens
    total_tok = resp1.usage.total_tokens
    total_cost = resp1.cost_usd
    total_latency = resp1.latency_seconds

    if not resp1.tool_calls:
        return ToolTurnResult(
            final_answer=resp1.content.strip(),
            provider=resp1.provider,
            model=resp1.model,
            tool_logs=[],
            total_usage=TokenUsage(input_tokens=total_in, output_tokens=total_out, total_tokens=total_tok),
            total_cost_usd=total_cost,
            total_latency_seconds=total_latency,
            rounds=1,
        )

    # Record assistant message with requested tool calls
    messages.append(
        ChatMessage(
            role="assistant",
            content=resp1.content,
            tool_calls=resp1.tool_calls,
        )
    )

    # Execute every requested tool call (supports 1 or 2+ calls in a single round)
    tool_logs: List[ToolExecutionLog] = []
    for tc in resp1.tool_calls:
        log_entry = active_registry.execute_tool_call(tc)
        tool_logs.append(log_entry)
        messages.append(
            ChatMessage(
                role="tool",
                content=log_entry.result_json,
                tool_call_id=tc.id,
                tool_name=tc.name,
                is_error=not log_entry.ok,
            )
        )

    # Round 2: Send tool results back to model to write the final answer
    resp2: ModelResponse = active_client.chat_with_tools(
        messages=messages,
        tools=tool_defs,
        system=TOOL_SYSTEM_PROMPT,
        max_tokens=max_tokens,
    )

    total_in += resp2.usage.input_tokens
    total_out += resp2.usage.output_tokens
    total_tok += resp2.usage.total_tokens
    total_cost += resp2.cost_usd
    total_latency += resp2.latency_seconds

    answer_text = resp2.content.strip()
    if not answer_text and resp2.tool_calls:
        requested = ", ".join(f"{tc.name}({tc.arguments})" for tc in resp2.tool_calls)
        answer_text = (
            "[Single-round tool limit reached in Challenge 6] "
            f"The model requested an additional dependent round of tools: {requested}"
        )

    return ToolTurnResult(
        final_answer=answer_text,
        provider=resp2.provider,
        model=resp2.model,
        tool_logs=tool_logs,
        total_usage=TokenUsage(input_tokens=total_in, output_tokens=total_out, total_tokens=total_tok),
        total_cost_usd=total_cost,
        total_latency_seconds=total_latency,
        rounds=2,
        pending_additional_tool_calls=resp2.tool_calls,
    )


def format_tool_logs(logs: List[ToolExecutionLog]) -> str:
    """Format detailed tool call trace for debug inspection."""
    lines = ["", "=== [DEBUG] Tool Execution Log ==="]
    if not logs:
        lines.append("  (No tool calls were made)")
    for idx, log in enumerate(logs, 1):
        status = "OK" if log.ok else f"ERROR ({log.error})"
        preview = log.result_json[:180] + ("..." if len(log.result_json) > 180 else "")
        lines.append(f"[{idx}] {log.tool_name} (id={log.call_id})")
        lines.append(f"    Args:       {log.arguments}")
        lines.append(f"    Validated:  {log.validated} | Status: {status} | Duration: {log.duration_ms:.2f} ms")
        lines.append(f"    Output:     {preview}")
        lines.append("-" * 60)
    lines.append("=== [DEBUG] End Tool Log ===\n")
    return "\n".join(lines)


def format_output(result: ToolTurnResult, debug: bool = False) -> str:
    """Format final response and telemetry footer."""
    lines: List[str] = []
    if debug:
        lines.append(format_tool_logs(result.tool_logs))

    tool_summary = ", ".join(
        f"{log.tool_name}({'OK' if log.ok else 'ERR'})" for log in result.tool_logs
    ) or "none"

    lines.extend([
        "=" * 60,
        "Desk Response (Tool-Augmented):",
        "=" * 60,
        result.final_answer,
        "-" * 60,
        f"Provider:       {result.provider} (Model: {result.model})",
        f"Model Rounds:   {result.rounds}",
        f"Tools Called:   {len(result.tool_logs)} [{tool_summary}]",
        f"Latency:        {result.total_latency_seconds:.3f} s",
        f"Input Tokens:   {result.total_usage.input_tokens}",
        f"Output Tokens:  {result.total_usage.output_tokens}",
        f"Total Tokens:   {result.total_usage.total_tokens}",
        f"Estimated Cost: ${result.total_cost_usd:.6f}",
        "=" * 60,
    ])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Challenge 6."""
    parser = argparse.ArgumentParser(
        prog="python -m challenges.ch06_tool_calling.desk",
        description="Desk Assistant - Challenge 6: Single-Round Tool Calling",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Subcommand to execute")

    ask_p = subparsers.add_parser("ask", help="Ask Desk a question with tool calling enabled")
    ask_p.add_argument("question", type=str, help="Question to ask Desk")
    ask_p.add_argument("--provider", "-p", type=str, choices=["gpt", "claude"], default=None)
    ask_p.add_argument("--debug", action="store_true", default=False, help="Print full tool call log")
    ask_p.add_argument(
        "--vague-tool",
        type=str,
        default=None,
        help="Optional tool name to intentionally degrade with a vague description (Stretch experiment)",
    )
    ask_p.add_argument("--max-tokens", type=int, default=800, help="Max output tokens per model call")

    return parser


def main(args: Optional[list[str]] = None) -> int:
    """CLI entry point for Challenge 6."""
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = build_parser()
    parsed = parser.parse_args(args)

    if parsed.subcommand == "ask":
        question = parsed.question.strip()
        if not question:
            print("Error: Question cannot be empty.", file=sys.stderr)
            return 1
        if parsed.debug:
            logging.getLogger("challenges.ch06_tool_calling").setLevel(logging.INFO)

        try:
            result = ask_with_tools(
                question=question,
                provider=parsed.provider,
                vague_tool=parsed.vague_tool,
                max_tokens=parsed.max_tokens,
            )
            print(format_output(result, debug=parsed.debug))
            return 0
        except ConfigurationError as e:
            print(f"\nConfiguration Error: {e}", file=sys.stderr)
            return 2
        except ModelClientError as e:
            print(f"\nModel Call Failed: {e}", file=sys.stderr)
            return 3
        except Exception as e:
            print(f"\nUnexpected Error: {e}", file=sys.stderr)
            return 4
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
