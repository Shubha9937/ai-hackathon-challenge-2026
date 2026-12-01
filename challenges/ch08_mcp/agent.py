"""Challenge 8: MCP Client Agent Loop.

Contains ZERO hard-coded business tools. All tools are discovered dynamically at runtime
from configured MCP servers (`mcp_servers.json`) via MCPAgentToolManager.
"""

import asyncio
from collections import Counter
import json
from pathlib import Path
import time
from typing import List, Optional, Tuple

from challenges.ch07_agent_loop.agent import (
    AgentConfig,
    AgentRunResult,
    AgentStepTrace,
    ToolStepTrace,
    _build_partial_report,
)
from challenges.ch08_mcp.mcp_client import MCPAgentToolManager
from models import (
    BaseModelClient,
    ChatMessage,
    ModelResponse,
    TokenUsage,
    get_client,
)

MCP_AGENT_SYSTEM_PROMPT = """You are Desk, the customer operations assistant for Meridian Supply Co.

All of your tools are provided dynamically via connected Model Context Protocol (MCP) servers.
You must discover and use the provided MCP tools to answer questions, inspect files, verify stock,
compute math, check policies, or draft customer emails.

RULES:
1. Never guess order statuses, stock quantities, file contents, arithmetic results, or policy terms—call the discovered MCP tools.
2. Quote exact policy citations when referencing policy documents.
3. Never repeat the exact same tool call with identical arguments twice.
4. Keep answers concise, accurate, and grounded strictly in tool outputs.
"""


async def run_mcp_agent_loop_async(
    task: str,
    config_path: Optional[Path] = None,
    manager: Optional[MCPAgentToolManager] = None,
    client: Optional[BaseModelClient] = None,
    provider: Optional[str] = None,
    config: Optional[AgentConfig] = None,
    system_prompt: str = MCP_AGENT_SYSTEM_PROMPT,
) -> AgentRunResult:
    """Execute the ReAct loop using tools dynamically discovered from MCP servers."""
    cfg = config or AgentConfig()
    active_client = client or get_client(provider=provider)

    async def _run_with_manager(active_mgr: MCPAgentToolManager) -> AgentRunResult:
        tool_defs = active_mgr.get_tool_definitions()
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

            # Execute blocking model call without blocking event loop if needed
            response: ModelResponse = await asyncio.to_thread(
                active_client.chat_with_tools,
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

            messages.append(
                ChatMessage(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )

            for tc in response.tool_calls:
                log = await active_mgr.execute_tool_call(tc)
                server_name = active_mgr.get_server_for_tool(tc.name) or "unknown"
                step_trace.tools.append(
                    ToolStepTrace(
                        tool_name=f"{server_name}.{log.tool_name}",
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
        return AgentRunResult(
            final_answer=_build_partial_report("max_steps", f"reached max_steps={cfg.max_steps}", traces, last_text),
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

    if manager is not None:
        return await _run_with_manager(manager)

    async with MCPAgentToolManager.from_config_file(config_path) as active_mgr:
        return await _run_with_manager(active_mgr)


def run_mcp_agent_loop(
    task: str,
    config_path: Optional[Path] = None,
    manager: Optional[MCPAgentToolManager] = None,
    client: Optional[BaseModelClient] = None,
    provider: Optional[str] = None,
    config: Optional[AgentConfig] = None,
    system_prompt: str = MCP_AGENT_SYSTEM_PROMPT,
) -> AgentRunResult:
    """Synchronous entry point wrapping `run_mcp_agent_loop_async`."""
    return asyncio.run(
        run_mcp_agent_loop_async(
            task=task,
            config_path=config_path,
            manager=manager,
            client=client,
            provider=provider,
            config=config,
            system_prompt=system_prompt,
        )
    )
