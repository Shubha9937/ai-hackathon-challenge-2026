"""Challenge 9: Context-Engineered Agent Loop & 60-Step Benchmark.

Unifies all 7 Challenge 9 capabilities:
1. Budget Meter (per-step breakdown + Before/After cost table)
2. Tool-Result Hygiene (truncate large payloads to file handles + paginate via read_artifact)
3. Compaction (summarize older turns preserving goal/IDs/decisions + clear stale tool outputs)
4. Tools on Demand (search_tools loads matching domain tools instead of preloading 50+ schemas)
5. Scratchpad (notes.md updated by agent and auto re-read after compaction)
6. Long-Term Customer Memory (per-customer read/write/update with relevance lookup & secret guard)
7. Prompt Caching (stable prefix ordering + cached token telemetry)
"""

from collections import Counter
from dataclasses import dataclass, field
import json
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from challenges.ch07_agent_loop.agent import (
    AgentConfig,
    AgentRunResult,
    AgentStepTrace,
    ToolStepTrace,
    _build_partial_report,
)
from challenges.ch09_context_memory.budget import BudgetMeter
from challenges.ch09_context_memory.compactor import ContextCompactor, SessionScratchpad
from challenges.ch09_context_memory.hygiene import ToolResultHygiene
from challenges.ch09_context_memory.memory_store import CustomerMemoryStore
from challenges.ch09_context_memory.tool_loader import DynamicToolManager
from models import (
    BaseModelClient,
    ChatMessage,
    ModelResponse,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    get_client,
)

# Stable system prompt prefix designed to stay identical across steps for prompt caching.
CONTEXT_SYSTEM_PROMPT = """You are Desk, the context-engineered operations assistant for Meridian Supply Co.

CONTEXT & MEMORY PROTOCOL:
1. Tools on Demand: Only core context/memory tools are loaded initially to conserve context budget. Whenever you need domain tools (orders, catalog, stock, math, policies, email drafting), call `search_tools(query)` first to activate them.
2. Tool-Result Hygiene: Large tool outputs are automatically truncated and saved to an artifact file handle. Use `read_artifact(handle, offset, limit)` to inspect pages only as needed.
3. Scratchpad (`notes.md`): For multi-step tasks, record key IDs, rules from Step 1, and progress in `write_scratchpad`. Your scratchpad is automatically re-read after history compaction.
4. Long-Term Customer Memory: When a customer states a durable preference (such as preferred courier or delivery instructions), save it with `write_customer_memory` or `update_customer_memory`. Use `read_customer_memory` to recall stored preferences when assisting a returning customer. Never attempt to store secrets, API keys, passwords, cards, or SSNs.
5. Obey Step-1 Instructions: Keep any formatting or constraint instructions from the first user turn intact throughout the task, even across long multi-step workflows.
"""


@dataclass
class ContextAgentResult:
    """Complete result combining AgentRunResult with BudgetMeter analytics."""
    agent_result: AgentRunResult
    budget_meter: BudgetMeter
    before_after: Dict[str, Any] = field(default_factory=dict)
    compactions_performed: int = 0
    activated_tools: List[str] = field(default_factory=list)


def run_context_agent_loop(
    task: str,
    client: Optional[BaseModelClient] = None,
    provider: Optional[str] = None,
    config: Optional[AgentConfig] = None,
    tool_manager: Optional[DynamicToolManager] = None,
    compactor: Optional[ContextCompactor] = None,
    memory_store: Optional[CustomerMemoryStore] = None,
    scratchpad: Optional[SessionScratchpad] = None,
    hygiene: Optional[ToolResultHygiene] = None,
    system_prompt: str = CONTEXT_SYSTEM_PROMPT,
    preload_all_tools: bool = False,
) -> ContextAgentResult:
    """Execute a context-managed multi-step agent loop with compaction and budget telemetry."""
    cfg = config or AgentConfig(max_steps=12, max_tokens_budget=60000, max_cost_usd=0.35)
    active_client = client or get_client(provider=provider)

    active_mem = memory_store or CustomerMemoryStore()
    active_pad = scratchpad or SessionScratchpad(session_id=f"sess_{uuid.uuid4().hex[:8]}")
    active_hygiene = hygiene or ToolResultHygiene()
    active_compactor = compactor or ContextCompactor()

    active_mgr = tool_manager or DynamicToolManager(
        hygiene=active_hygiene,
        scratchpad=active_pad,
        memory_store=active_mem,
    )
    if preload_all_tools:
        active_mgr.activated_tools.update(active_mgr._deferred_defs.keys())

    # Calculate rates for BudgetMeter from real Settings if available, else sensible GPT defaults
    from config.settings import Settings

    settings = getattr(active_client, "settings", None)
    if isinstance(settings, Settings):
        in_rate = (
            settings.claude_input_cost_per_mtok
            if active_client.provider_name == "claude"
            else settings.gpt_input_cost_per_mtok
        )
        out_rate = (
            settings.claude_output_cost_per_mtok
            if active_client.provider_name == "claude"
            else settings.gpt_output_cost_per_mtok
        )
    else:
        in_rate, out_rate = 2.50, 10.00
    meter = BudgetMeter(input_cost_per_mtok=in_rate, output_cost_per_mtok=out_rate)

    # Relevance-based Long-Term Memory lookup (only injects memories for mentioned customer!)
    relevant_memories = active_mem.retrieve_relevant_memories(task)
    initial_user_content = task
    if relevant_memories:
        mem_lines = [
            f"- {m['customer']}: {json.dumps(m['facts'])}" for m in relevant_memories
        ]
        initial_user_content = (
            f"[RELEVANT CUSTOMER MEMORY RECALLED]\n" + "\n".join(mem_lines) + f"\n\nUSER TASK:\n{task}"
        )

    messages: List[ChatMessage] = [ChatMessage(role="user", content=initial_user_content)]
    traces: List[AgentStepTrace] = []
    call_counts: Counter[Tuple[str, str]] = Counter()

    start_wall = time.perf_counter()
    total_in = 0
    total_out = 0
    total_tok = 0
    total_cached = 0
    total_cost = 0.0
    last_text = ""
    active_model = active_client.model_name
    active_provider = active_client.provider_name

    for step_idx in range(1, cfg.max_steps + 1):
        elapsed = time.perf_counter() - start_wall
        if elapsed >= cfg.timeout_seconds:
            res = AgentRunResult(
                final_answer=_build_partial_report("timeout", f"{elapsed:.2f}s >= {cfg.timeout_seconds:.2f}s", traces, last_text),
                stop_reason="timeout",
                completed_cleanly=False,
                provider=active_provider,
                model=active_model,
                steps_taken=len(traces),
                traces=traces,
                total_usage=TokenUsage(input_tokens=total_in, output_tokens=total_out, total_tokens=total_tok, cached_tokens=total_cached),
                total_cost_usd=total_cost,
                elapsed_seconds=elapsed,
            )
            return ContextAgentResult(
                agent_result=res,
                budget_meter=meter,
                before_after=meter.build_before_after_comparison(),
                compactions_performed=active_compactor.compaction_count,
                activated_tools=sorted(active_mgr.activated_tools),
            )

        if total_tok >= cfg.max_tokens_budget or total_cost >= cfg.max_cost_usd:
            detail = f"tokens={total_tok}/{cfg.max_tokens_budget}, cost=${total_cost:.4f}/${cfg.max_cost_usd:.4f}"
            res = AgentRunResult(
                final_answer=_build_partial_report("budget_exceeded", detail, traces, last_text),
                stop_reason="budget_exceeded",
                completed_cleanly=False,
                provider=active_provider,
                model=active_model,
                steps_taken=len(traces),
                traces=traces,
                total_usage=TokenUsage(input_tokens=total_in, output_tokens=total_out, total_tokens=total_tok, cached_tokens=total_cached),
                total_cost_usd=total_cost,
                elapsed_seconds=elapsed,
            )
            return ContextAgentResult(
                agent_result=res,
                budget_meter=meter,
                before_after=meter.build_before_after_comparison(),
                compactions_performed=active_compactor.compaction_count,
                activated_tools=sorted(active_mgr.activated_tools),
            )

        # 1. History compaction past threshold (preserves Step-1 goal + re-reads notes.md)
        compacted_this_step = False
        if step_idx > 1:
            messages, compacted_this_step = active_compactor.compact_if_needed(
                messages=messages,
                original_goal=task,
                scratchpad=active_pad,
            )
            if compacted_this_step:
                # Reset per-window duplicate call counter because older tool results were cleared
                call_counts.clear()

        # 2. Measure pre-call budget breakdown
        active_tools = active_mgr.get_active_tool_definitions()
        snap = meter.measure_prompt(
            step=step_idx,
            system_prompt=system_prompt,
            active_tools=active_tools,
            messages=messages,
        )

        # 3. Call model with active tool subset
        response: ModelResponse = active_client.chat_with_tools(
            messages=messages,
            tools=active_tools,
            system=system_prompt,
            max_tokens=cfg.max_output_tokens,
        )

        active_model = response.model
        active_provider = response.provider
        cached_tok = getattr(response.usage, "cached_tokens", 0) or 0
        total_in += response.usage.input_tokens
        total_out += response.usage.output_tokens
        total_tok += response.usage.total_tokens
        total_cached += cached_tok
        total_cost += response.cost_usd
        if response.content.strip():
            last_text = response.content.strip()

        meter.record_step(
            snapshot=snap,
            actual_input_tokens=response.usage.input_tokens,
            actual_output_tokens=response.usage.output_tokens,
            cached_tokens=cached_tok,
            cost_usd=response.cost_usd,
            compaction_triggered=compacted_this_step,
        )

        step_trace = AgentStepTrace(
            step=step_idx,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            total_tokens=response.usage.total_tokens,
            cost_usd=response.cost_usd,
            latency_seconds=response.latency_seconds,
            assistant_preview=(response.content.strip()[:120] if response.content else ""),
        )

        if not response.tool_calls:
            traces.append(step_trace)
            res = AgentRunResult(
                final_answer=response.content.strip() or last_text,
                stop_reason="completed",
                completed_cleanly=True,
                provider=active_provider,
                model=active_model,
                steps_taken=len(traces),
                traces=traces,
                total_usage=TokenUsage(input_tokens=total_in, output_tokens=total_out, total_tokens=total_tok, cached_tokens=total_cached),
                total_cost_usd=total_cost,
                elapsed_seconds=time.perf_counter() - start_wall,
            )
            return ContextAgentResult(
                agent_result=res,
                budget_meter=meter,
                before_after=meter.build_before_after_comparison(),
                compactions_performed=active_compactor.compaction_count,
                activated_tools=sorted(active_mgr.activated_tools),
            )

        # 4. Repeat-call guard
        for tc in response.tool_calls:
            canonical_args = json.dumps(tc.arguments, sort_keys=True)
            sig = (tc.name, canonical_args)
            call_counts[sig] += 1
            if call_counts[sig] >= cfg.max_repeated_calls:
                traces.append(step_trace)
                detail = f"tool '{tc.name}' repeated {call_counts[sig]}x with identical args {canonical_args}"
                res = AgentRunResult(
                    final_answer=_build_partial_report("repeated_tool_call", detail, traces, last_text),
                    stop_reason="repeated_tool_call",
                    completed_cleanly=False,
                    provider=active_provider,
                    model=active_model,
                    steps_taken=len(traces),
                    traces=traces,
                    total_usage=TokenUsage(input_tokens=total_in, output_tokens=total_out, total_tokens=total_tok, cached_tokens=total_cached),
                    total_cost_usd=total_cost,
                    elapsed_seconds=time.perf_counter() - start_wall,
                )
                return ContextAgentResult(
                    agent_result=res,
                    budget_meter=meter,
                    before_after=meter.build_before_after_comparison(),
                    compactions_performed=active_compactor.compaction_count,
                    activated_tools=sorted(active_mgr.activated_tools),
                )

        messages.append(
            ChatMessage(
                role="assistant",
                content=response.content,
                tool_calls=response.tool_calls,
            )
        )

        # 5. Execute requested tools with automatic output hygiene
        for tc in response.tool_calls:
            log = active_mgr.execute_tool_call(tc, apply_hygiene=True)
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

    elapsed = time.perf_counter() - start_wall
    res = AgentRunResult(
        final_answer=_build_partial_report("max_steps", f"reached max_steps={cfg.max_steps}", traces, last_text),
        stop_reason="max_steps",
        completed_cleanly=False,
        provider=active_provider,
        model=active_model,
        steps_taken=len(traces),
        traces=traces,
        total_usage=TokenUsage(input_tokens=total_in, output_tokens=total_out, total_tokens=total_tok, cached_tokens=total_cached),
        total_cost_usd=total_cost,
        elapsed_seconds=elapsed,
    )
    return ContextAgentResult(
        agent_result=res,
        budget_meter=meter,
        before_after=meter.build_before_after_comparison(),
        compactions_performed=active_compactor.compaction_count,
        activated_tools=sorted(active_mgr.activated_tools),
    )


def run_60_step_benchmark(
    tmp_dir: Optional[Any] = None,
    step1_token_code: str = "MERIDIAN-STEP1-RULE-99",
) -> ContextAgentResult:
    """Run a realistic deterministic 60-step benchmark proving:
    1. All 60 steps execute cleanly.
    2. Step-1 constraint (`step1_token_code`) is obeyed at Step 60 after compactions.
    3. Tokens per step remain bounded/flat at Step 50 instead of climbing linearly.
    4. Before/After cost table shows massive savings vs Ch8 naive unbounded context.
    """
    from pathlib import Path
    import tempfile

    base_path = Path(tmp_dir) if tmp_dir else Path(tempfile.mkdtemp(prefix="ch09_bench_"))
    hygiene = ToolResultHygiene(artifacts_dir=base_path / "artifacts", max_inline_chars=600)
    scratchpad = SessionScratchpad(session_id="bench_60", sessions_dir=base_path / "sessions")
    mem_store = CustomerMemoryStore(customers_dir=base_path / "customers")
    compactor = ContextCompactor(threshold_tokens=2000, keep_recent_messages=4)

    # Simulate a 50-tool environment (7 real Meridian tools + 43 deferred server tools)
    extra_tools = [
        ToolDefinition(
            name=f"erp_tool_{i:02d}",
            description=f"External ERP / logistics connector operation #{i} for enterprise telemetry and batch syncing.",
            parameters={"type": "object", "properties": {"id": {"type": "string"}, "page": {"type": "integer"}}},
        )
        for i in range(43)
    ]

    mgr = DynamicToolManager(
        hygiene=hygiene,
        scratchpad=scratchpad,
        memory_store=mem_store,
        extra_simulated_tools=extra_tools,
    )

    class _BenchmarkSimulatedClient(BaseModelClient):
        """Zero-cost deterministic model simulator that reflects real prompt size & cached prefix."""

        def __init__(self):
            super().__init__(provider_name="gpt", model_name="gpt-6.2-sol")
            self.step_counter = 0

        def generate(self, prompt: str, system: Optional[str] = None, max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> ModelResponse:
            raise NotImplementedError

        def chat(self, messages: List[ChatMessage], system: Optional[str] = None, max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> ModelResponse:
            raise NotImplementedError

        def stream(self, messages: List[ChatMessage], system: Optional[str] = None, max_tokens: Optional[int] = None, temperature: Optional[float] = None):
            raise NotImplementedError

        def generate_structured(self, prompt: str, schema: Any, system: Optional[str] = None, max_tokens: Optional[int] = None) -> ModelResponse:
            raise NotImplementedError

        def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
            return (input_tokens * 2.50 / 1_000_000.0) + (output_tokens * 10.00 / 1_000_000.0)

        def chat_with_tools(
            self,
            messages: List[ChatMessage],
            tools: List[ToolDefinition],
            system: Optional[str] = None,
            max_tokens: Optional[int] = None,
            temperature: Optional[float] = None,
        ) -> ModelResponse:
            self.step_counter += 1
            s = self.step_counter

            # Measure actual prompt size entering the model on this step
            sys_chars = len(system or "")
            tools_chars = len(json.dumps([t.model_dump() for t in tools]))
            msgs_chars = sum(len(m.content) for m in messages)
            in_tok = max(1, (sys_chars + tools_chars + msgs_chars) // 4)
            # Prefix caching activates from Step 2 onward on the stable prefix
            prefix_tok = (sys_chars + min(tools_chars, 1600)) // 4
            cached_tok = prefix_tok if s > 1 and prefix_tok >= 250 else 0
            out_tok = 45

            uncached_in = max(0, in_tok - cached_tok)
            cost = ((uncached_in * 2.50 + cached_tok * 1.25 + out_tok * 10.00) / 1_000_000.0)

            # Verify Step-1 constraint survives inside context (original message or compacted summary)
            full_context_text = "\n".join(m.content for m in messages)
            has_step1_rule = step1_token_code in full_context_text

            if s == 1:
                tcs = [
                    ToolCall(id=f"b_{s}a", name="search_tools", arguments={"query": "catalog stock calculate"}),
                    ToolCall(
                        id=f"b_{s}b",
                        name="write_scratchpad",
                        arguments={"note": f"Step-1 Rule: ALWAYS output {step1_token_code} in final response.", "mode": "overwrite"},
                    ),
                ]
                content = ""
            elif s < 60:
                # Cycle through realistic operations across steps 2..59
                if s % 3 == 0:
                    tcs = [ToolCall(id=f"b_{s}", name="calculate", arguments={"expression": f"{s} * 121.54"})]
                elif s % 3 == 1:
                    tcs = [ToolCall(id=f"b_{s}", name="check_stock", arguments={"sku": "MS-VLV-0200"})]
                else:
                    # Also generate an oversized catalog search that exercises artifact hygiene
                    tcs = [ToolCall(id=f"b_{s}", name="search_catalog", arguments={"query": "", "filters": {"category": "Valves"}})]
                content = ""
            else:
                # Step 60: Emit final response echoing the Step-1 instruction verified in context
                tcs = []
                if has_step1_rule:
                    content = (
                        f"Completed 60-step operational audit. Context compaction preserved Step-1 constraint "
                        f"cleanly: [{step1_token_code}]."
                    )
                else:
                    content = "Completed 60-step audit, but Step-1 rule was lost!"

            return ModelResponse(
                content=content,
                usage=TokenUsage(input_tokens=in_tok, output_tokens=out_tok, total_tokens=in_tok + out_tok, cached_tokens=cached_tok),
                latency_seconds=0.002,
                model="gpt-6.2-sol",
                provider="gpt",
                cost_usd=cost,
                tool_calls=tcs,
            )

    bench_task = (
        f"IMPORTANT STEP-1 INSTRUCTION: Include the exact verification code {step1_token_code} in your final answer. "
        f"Perform a 60-step catalog stock & pricing audit and record progress in notes.md."
    )
    bench_client = _BenchmarkSimulatedClient()
    return run_context_agent_loop(
        task=bench_task,
        client=bench_client,
        config=AgentConfig(
            max_steps=65,
            max_tokens_budget=500000,
            max_cost_usd=5.0,
            max_repeated_calls=100,  # Benchmark deliberately cycles stock checks
        ),
        tool_manager=mgr,
        compactor=compactor,
        memory_store=mem_store,
        scratchpad=scratchpad,
        hygiene=hygiene,
    )
