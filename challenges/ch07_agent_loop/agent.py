"""Challenge 7: The Agent Loop, From Scratch (Zero Frameworks).

Implements an iterative ReAct agent loop over raw provider SDKs (`BaseModelClient.chat_with_tools`):
- Iteratively executes tool calls, appends results to conversation history, and lets the model plan next steps.
- Enforces 4 explicit stop conditions:
  1. Max steps (`max_steps`)
  2. Token & USD cost budget (`max_tokens_budget`, `max_cost_usd`)
  3. Wall-clock timeout (`timeout_seconds`)
  4. Repeated identical tool call detector (`max_repeated_calls`)
- Produces a readable per-step trace (tool, arguments, result size, tokens used, cost).
"""

from collections import Counter
from dataclasses import dataclass, field
import json
import time
from typing import Any, Dict, List, Optional, Tuple

from challenges.ch07_agent_loop.tools import AgentToolRegistry
from models import (
    BaseModelClient,
    ChatMessage,
    ModelResponse,
    TokenUsage,
    get_client,
)

AGENT_SYSTEM_PROMPT = """You are Desk, the autonomous customer operations assistant for Meridian Supply Co.

You operate in an iterative tool-calling loop. Plan carefully, execute tools to inspect facts, verify inventory or policy documents, and continue until the task is complete.

OPERATIONAL GUIDELINES:
1. Search & Verify First: Never guess order IDs, customer emails, stock levels, math, or policy terms. Use `search_orders`, `get_order`, `check_stock`, `search_catalog`, `calculate`, and `search_policies`.
2. Agentic RAG: `search_policies` is your retrieval tool. If an initial search doesn't return the exact policy clause you need, refine your query and search again (avoid calling the exact same query twice).
3. Safe Drafting: Use `draft_email(to, subject, body)` to save drafted emails to `outbox/` ONLY after verifying the relevant orders, SKU stock availability, and policy clauses. Do not fabricate policy clauses—quote only clauses retrieved from `search_policies` with their citations, or note explicitly if no specific delay-apology clause exists in policies.
4. No Duplicate Calls: Do not call the exact same tool with identical arguments more than once—reuse results already in your conversation history.
5. Efficiency: Batch independent checks (for example checking stock for multiple SKUs at once) in parallel when possible, and keep answers concise and actionable.
"""


@dataclass
class AgentConfig:
    """Guardrail configuration for the ReAct loop."""
    max_steps: int = 10
    max_tokens_budget: int = 30000
    max_cost_usd: float = 0.25
    timeout_seconds: float = 90.0
    max_repeated_calls: int = 2
    max_output_tokens: int = 1500
    enable_todo: bool = False


@dataclass
class ToolStepTrace:
    """Readable trace entry for a single tool invocation."""
    tool_name: str
    arguments: Dict[str, Any]
    ok: bool
    result_size_chars: int
    duration_ms: float
    error: Optional[str] = None


@dataclass
class AgentStepTrace:
    """Readable trace entry for one model round in the loop."""
    step: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float
    latency_seconds: float
    tools: List[ToolStepTrace] = field(default_factory=list)
    assistant_preview: str = ""


@dataclass
class AgentRunResult:
    """Final output and complete telemetry for an agent run."""
    final_answer: str
    stop_reason: str  # completed | max_steps | budget_exceeded | timeout | repeated_tool_call
    completed_cleanly: bool
    provider: str
    model: str
    steps_taken: int
    traces: List[AgentStepTrace] = field(default_factory=list)
    total_usage: TokenUsage = field(default_factory=TokenUsage)
    total_cost_usd: float = 0.0
    elapsed_seconds: float = 0.0


def _build_partial_report(
    stop_reason: str,
    detail: str,
    traces: List[AgentStepTrace],
    last_text: str,
) -> str:
    """Build a clear summary of what the agent managed before hitting a stop condition."""
    executed_tools: List[str] = []
    for st in traces:
        for t in st.tools:
            status = "OK" if t.ok else f"ERR: {t.error}"
            executed_tools.append(f"  - Step {st.step}: {t.tool_name}({t.arguments}) -> {status} [{t.result_size_chars} chars]")

    lines = [
        f"Agent stopped early due to: {stop_reason} ({detail}).",
        "",
        "Progress Managed Before Stop:",
    ]
    if executed_tools:
        lines.extend(executed_tools)
    else:
        lines.append("  - No tools completed execution.")

    if last_text:
        lines.extend(["", "Last Model Note:", last_text.strip()])

    return "\n".join(lines)


def run_agent_loop(
    task: str,
    registry: Optional[AgentToolRegistry] = None,
    client: Optional[BaseModelClient] = None,
    provider: Optional[str] = None,
    config: Optional[AgentConfig] = None,
    system_prompt: str = AGENT_SYSTEM_PROMPT,
) -> AgentRunResult:
    """Run an autonomous multi-step ReAct loop until completion or stop condition."""
    cfg = config or AgentConfig()
    active_registry = registry or AgentToolRegistry(enable_todo=cfg.enable_todo)
    active_client = client or get_client(provider=provider)
    tool_defs = active_registry.get_tool_definitions()

    messages: List[ChatMessage] = [ChatMessage(role="user", content=task)]
    traces: List[AgentStepTrace] = []
    call_counts: Counter[Tuple[str, str]] = Counter()

    start_wall = time.perf_counter()
    total_in = 0
    total_out = 0
    total_tok = 0
    total_cost = 0.0
    last_text = ""
    active_model = active_client.model_name
    active_provider = active_client.provider_name

    for step_idx in range(1, cfg.max_steps + 1):
        elapsed = time.perf_counter() - start_wall
        if elapsed >= cfg.timeout_seconds:
            return AgentRunResult(
                final_answer=_build_partial_report(
                    "timeout",
                    f"{elapsed:.2f}s >= {cfg.timeout_seconds:.2f}s limit",
                    traces,
                    last_text,
                ),
                stop_reason="timeout",
                completed_cleanly=False,
                provider=active_provider,
                model=active_model,
                steps_taken=len(traces),
                traces=traces,
                total_usage=TokenUsage(input_tokens=total_in, output_tokens=total_out, total_tokens=total_tok),
                total_cost_usd=total_cost,
                elapsed_seconds=elapsed,
            )

        if total_tok >= cfg.max_tokens_budget or total_cost >= cfg.max_cost_usd:
            detail = (
                f"tokens={total_tok}/{cfg.max_tokens_budget}, "
                f"cost=${total_cost:.4f}/${cfg.max_cost_usd:.4f}"
            )
            return AgentRunResult(
                final_answer=_build_partial_report("budget_exceeded", detail, traces, last_text),
                stop_reason="budget_exceeded",
                completed_cleanly=False,
                provider=active_provider,
                model=active_model,
                steps_taken=len(traces),
                traces=traces,
                total_usage=TokenUsage(input_tokens=total_in, output_tokens=total_out, total_tokens=total_tok),
                total_cost_usd=total_cost,
                elapsed_seconds=elapsed,
            )

        response: ModelResponse = active_client.chat_with_tools(
            messages=messages,
            tools=tool_defs,
            system=system_prompt,
            max_tokens=cfg.max_output_tokens,
        )

        active_model = response.model
        active_provider = response.provider
        total_in += response.usage.input_tokens
        total_out += response.usage.output_tokens
        total_tok += response.usage.total_tokens
        total_cost += response.cost_usd
        if response.content.strip():
            last_text = response.content.strip()

        step_trace = AgentStepTrace(
            step=step_idx,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            total_tokens=response.usage.total_tokens,
            cost_usd=response.cost_usd,
            latency_seconds=response.latency_seconds,
            assistant_preview=(response.content.strip()[:120] if response.content else ""),
        )

        # Model finished without requesting further tools
        if not response.tool_calls:
            traces.append(step_trace)
            return AgentRunResult(
                final_answer=response.content.strip() or last_text,
                stop_reason="completed",
                completed_cleanly=True,
                provider=active_provider,
                model=active_model,
                steps_taken=len(traces),
                traces=traces,
                total_usage=TokenUsage(input_tokens=total_in, output_tokens=total_out, total_tokens=total_tok),
                total_cost_usd=total_cost,
                elapsed_seconds=time.perf_counter() - start_wall,
            )

        # Repeat-call detection before running tool batch
        for tc in response.tool_calls:
            canonical_args = json.dumps(tc.arguments, sort_keys=True)
            sig = (tc.name, canonical_args)
            call_counts[sig] += 1
            if call_counts[sig] >= cfg.max_repeated_calls:
                traces.append(step_trace)
                detail = f"tool '{tc.name}' repeated {call_counts[sig]}x with identical args {canonical_args}"
                return AgentRunResult(
                    final_answer=_build_partial_report("repeated_tool_call", detail, traces, last_text),
                    stop_reason="repeated_tool_call",
                    completed_cleanly=False,
                    provider=active_provider,
                    model=active_model,
                    steps_taken=len(traces),
                    traces=traces,
                    total_usage=TokenUsage(input_tokens=total_in, output_tokens=total_out, total_tokens=total_tok),
                    total_cost_usd=total_cost,
                    elapsed_seconds=time.perf_counter() - start_wall,
                )

        # Append assistant turn with tool requests
        messages.append(
            ChatMessage(
                role="assistant",
                content=response.content,
                tool_calls=response.tool_calls,
            )
        )

        # Execute each requested tool and append tool results
        for tc in response.tool_calls:
            log = active_registry.execute_tool_call(tc)
            step_trace.tools.append(
                ToolStepTrace(
                    tool_name=log.tool_name,
                    arguments=log.arguments,
                    ok=log.ok,
                    result_size_chars=len(log.result_json),
                    duration_ms=log.duration_ms,
                    error=log.error,
                )
            )
            messages.append(
                ChatMessage(
                    role="tool",
                    content=log.result_json,
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    is_error=not log.ok,
                )
            )

        traces.append(step_trace)

    # Max steps exhausted
    elapsed = time.perf_counter() - start_wall
    return AgentRunResult(
        final_answer=_build_partial_report(
            "max_steps",
            f"reached max_steps={cfg.max_steps}",
            traces,
            last_text,
        ),
        stop_reason="max_steps",
        completed_cleanly=False,
        provider=active_provider,
        model=active_model,
        steps_taken=len(traces),
        traces=traces,
        total_usage=TokenUsage(input_tokens=total_in, output_tokens=total_out, total_tokens=total_tok),
        total_cost_usd=total_cost,
        elapsed_seconds=elapsed,
    )


def format_trace(result: AgentRunResult) -> str:
    """Format a readable per-step execution trace."""
    lines = ["", "=== [TRACE] Agent Loop Execution Steps ==="]
    for st in result.traces:
        lines.append(
            f"Step {st.step}: tokens={st.total_tokens} (in={st.input_tokens}, out={st.output_tokens}) "
            f"| cost=${st.cost_usd:.6f} | latency={st.latency_seconds:.2f}s"
        )
        if st.tools:
            for t in st.tools:
                status = "OK" if t.ok else f"ERR ({t.error})"
                lines.append(
                    f"   -> {t.tool_name}({t.arguments}) | {status} | "
                    f"result_size={t.result_size_chars} chars | {t.duration_ms:.2f} ms"
                )
        else:
            lines.append("   -> Final Answer (no tool calls)")
    lines.append("=== [TRACE] End ===")
    return "\n".join(lines)
