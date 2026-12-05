"""Context- & Harness-Engineered ReAct Agent Loop for Challenge 10.

Wraps the Challenge 9 context-engineered loop with a complete production harness:
1. Tool Permissions (`allow`, `ask`, `deny`) + argument rules + modes (`read-only`, `ask-on-write`, `auto`)
2. Hooks (`pre_tool`, `post_tool`, `on_stop`) including `AuditLogHook` and `VerifyBeforeFinishHook`
3. Isolated Sandbox execution (`run_python` with `--network none` and single mounted workdir)
4. Progressive Skills (`SKILL.md` 1-line index -> `load_skill` + `run_skill_script`)
5. Project Instructions (`AGENTS.md`) loaded at startup
6. Append-only JSONL session log with `--resume <id>` recovery after `kill -9`
7. Self-verification gate (`verify_work` before finishing writes/drafts)
"""

from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Tuple

from challenges.ch07_agent_loop.agent import AgentRunResult, AgentStepTrace, ToolStepTrace, _build_partial_report
from challenges.ch07_agent_loop.tools import AgentToolRegistry
from challenges.ch09_context_memory.budget import BudgetMeter
from challenges.ch09_context_memory.compactor import ContextCompactor, SessionScratchpad
from challenges.ch09_context_memory.hygiene import ToolResultHygiene
from challenges.ch09_context_memory.memory_store import CustomerMemoryStore
from challenges.ch10_harness.harness_tools import (
    DEFAULT_AGENTS_MD,
    MUTATING_OR_EFFECT_TOOLS,
    HarnessToolManager,
    load_agents_instructions,
)
from challenges.ch10_harness.hooks import (
    AuditLogHook,
    HookManager,
    HookToolContext,
    StopHookContext,
    VerifyBeforeFinishHook,
)
from challenges.ch10_harness.permissions import PermissionDecision, PermissionMode, PermissionPolicy
from challenges.ch10_harness.sandbox import CodeSandbox, SandboxBackend
from challenges.ch10_harness.sessions import DEFAULT_SESSIONS_DIR, JSONLSessionStore
from challenges.ch10_harness.skills import SkillRegistry
from config.settings import Settings
from models import get_client
from models.base_client import BaseModelClient, ChatMessage, ModelResponse, TokenUsage, ToolCall


@dataclass
class HarnessConfig:
    """Operational and harness policy settings."""

    session_id: str = "harness_default"
    resume: bool = False
    mode: PermissionMode = "ask-on-write"
    non_interactive: bool = False
    sandbox_backend: SandboxBackend = "auto"
    allow_insecure_sandbox_fallback: bool = False
    allow_sandbox_network: bool = False
    sandbox_workdir: Optional[Path] = None
    sessions_root: Optional[Path] = None
    agents_md_path: Optional[Path] = None
    skills_dir: Optional[Path] = None
    require_self_verification: bool = True
    max_stop_blocks: int = 2
    max_steps: int = 15
    max_tokens_budget: int = 60000
    max_cost_usd: float = 0.50
    timeout_seconds: float = 120.0
    max_repeated_calls: int = 2
    max_output_tokens: int = 1200
    compaction_threshold_tokens: int = 2200
    max_inline_tool_chars: int = 750
    on_step_complete: Optional[Callable[[int], None]] = None


@dataclass
class HarnessAgentResult:
    """Complete result with context metrics, permission blocks, hooks, and resume metadata."""

    agent_result: AgentRunResult
    budget_meter: BudgetMeter
    permission_decisions: List[PermissionDecision] = field(default_factory=list)
    permission_blocks: List[PermissionDecision] = field(default_factory=list)
    stop_blocks: List[str] = field(default_factory=list)
    audit_log_path: Optional[Path] = None
    events_log_path: Optional[Path] = None
    resumed_from_events: int = 0
    compactions_performed: int = 0
    activated_tools: List[str] = field(default_factory=list)


def build_harness_system_prompt(
    skill_registry: SkillRegistry,
    agents_md_path: Optional[Path] = None,
) -> str:
    """Build deterministic prefix system prompt + AGENTS.md rules + 1-line skills index."""
    base_rules = (
        "You are Desk, Meridian Supply Co.'s B2B customer-operations AI assistant running inside a governed harness.\n"
        "Core Harness Protocol:\n"
        "1. Only minimal core context/skill tools are loaded initially. Use `search_tools` to activate business tools "
        "(get_order, search_orders, check_stock, search_catalog, search_policies, calculate, draft_email, "
        "run_python, cancel_order, refund, cleanup_orders).\n"
        "2. Large tool results are spilled to files and returned as artifact handles. Use `read_artifact` to paginate.\n"
        "3. Update `write_scratchpad` cleanly with progress notes and Step-1 constraints.\n"
        "4. Respect all permission gates cleanly: if a tool is blocked or denied, stop attempting mutations and explain why.\n"
        "5. Never fabricate data. All drafted emails go to outbox/ only.\n"
    )

    skills_index = skill_registry.build_prompt_index()
    agents_rules = load_agents_instructions(agents_md_path)
    sections = [base_rules, skills_index]
    if agents_rules:
        sections.append(f"Project Instructions (AGENTS.md):\n{agents_rules}")
    return "\n\n".join(sections)


def run_harness_loop(
    task: str = "",
    client: Optional[BaseModelClient] = None,
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    config: Optional[HarnessConfig] = None,
    tool_manager: Optional[HarnessToolManager] = None,
    permission_policy: Optional[PermissionPolicy] = None,
    hook_manager: Optional[HookManager] = None,
) -> HarnessAgentResult:
    """Execute or resume a governed Desk agent session with full harness controls."""
    cfg = config or HarnessConfig()
    active_client = client or get_client(provider=provider)

    sessions_root = Path(cfg.sessions_root or DEFAULT_SESSIONS_DIR)
    session_store = JSONLSessionStore(session_id=cfg.session_id, sessions_root=sessions_root)
    audit_path = session_store.session_dir / "audit.jsonl"

    skill_registry = SkillRegistry(skills_dir=cfg.skills_dir)
    workdir = Path(
        cfg.sandbox_workdir
        or (sessions_root.parent / "workdirs" / cfg.session_id)
    )
    sandbox = CodeSandbox(
        workdir=workdir,
        allow_network=cfg.allow_sandbox_network,
        backend=cfg.sandbox_backend,
        allow_insecure_dev_fallback=cfg.allow_insecure_sandbox_fallback,
    )
    scratchpad = SessionScratchpad(session_id=cfg.session_id)
    hygiene = ToolResultHygiene(max_inline_chars=cfg.max_inline_tool_chars)
    memory_store = CustomerMemoryStore()

    active_mgr = tool_manager or HarnessToolManager(
        business_registry=AgentToolRegistry(),
        hygiene=hygiene,
        scratchpad=scratchpad,
        memory_store=memory_store,
        skill_registry=skill_registry,
        sandbox=sandbox,
    )

    active_policy = permission_policy or PermissionPolicy(
        mode=cfg.mode,
        non_interactive=cfg.non_interactive,
    )

    audit_hook = AuditLogHook(audit_log_path=audit_path)
    verify_hook = VerifyBeforeFinishHook(orders_db_path=active_mgr.orders_db_path)
    active_hooks = hook_manager or HookManager(
        pre_hooks=[audit_hook],
        post_hooks=[audit_hook],
        stop_hooks=[verify_hook, audit_hook],
    )

    compactor = ContextCompactor(threshold_tokens=cfg.compaction_threshold_tokens)
    settings_obj = getattr(active_client, "settings", None)
    if isinstance(settings_obj, Settings):
        in_rate = (
            settings_obj.claude_input_cost_per_mtok
            if active_client.provider_name == "claude"
            else settings_obj.gpt_input_cost_per_mtok
        )
        out_rate = (
            settings_obj.claude_output_cost_per_mtok
            if active_client.provider_name == "claude"
            else settings_obj.gpt_output_cost_per_mtok
        )
    else:
        in_rate, out_rate = 2.50, 10.00
    meter = BudgetMeter(input_cost_per_mtok=in_rate, output_cost_per_mtok=out_rate)

    # Restore from JSONL log if resuming; otherwise start fresh session
    resumed_events_count = 0
    start_step_idx = 1
    total_in = 0
    total_out = 0
    total_tok = 0
    total_cached = 0
    total_cost = 0.0
    mutating_tools_called: List[str] = []
    verified_after_last_write = False
    pending_tool_calls: List[ToolCall] = []

    if cfg.resume and session_store.exists():
        resumed = session_store.reconstruct()
        resumed_events_count = resumed.events_replayed
        task = resumed.task or task
        messages = list(resumed.messages)
        start_step_idx = resumed.next_step_idx
        total_in = resumed.total_in
        total_out = resumed.total_out
        total_tok = resumed.total_tok
        total_cached = resumed.total_cached
        total_cost = resumed.total_cost_usd
        compactor.compaction_count = resumed.compactions_performed
        active_mgr.activated_tools.update(resumed.activated_tools)
        for dp in resumed.drafted_files:
            if dp not in active_mgr.drafted_files:
                active_mgr.drafted_files.append(dp)
        mutating_tools_called = list(resumed.mutating_tools_called)
        verified_after_last_write = resumed.verified_after_last_write
        pending_tool_calls = list(resumed.pending_tool_calls)

        if resumed.already_completed:
            res = AgentRunResult(
                final_answer=resumed.last_final_answer,
                stop_reason="completed",
                completed_cleanly=True,
                provider=active_client.provider_name,
                model=active_client.model_name,
                steps_taken=max(0, start_step_idx - 1),
                traces=[],
                total_usage=TokenUsage(
                    input_tokens=total_in,
                    output_tokens=total_out,
                    total_tokens=total_tok,
                    cached_tokens=total_cached,
                ),
                total_cost_usd=total_cost,
                elapsed_seconds=0.0,
            )
            return HarnessAgentResult(
                agent_result=res,
                budget_meter=meter,
                audit_log_path=audit_path,
                events_log_path=session_store.events_path,
                resumed_from_events=resumed_events_count,
                compactions_performed=compactor.compaction_count,
                activated_tools=sorted(active_mgr.activated_tools),
            )
    else:
        if not task:
            raise ValueError("A non-empty `task` is required when starting a new session.")
        session_store.append_event(
            "session_start",
            session_id=cfg.session_id,
            task=task,
            mode=active_policy.mode,
        )
        messages = [ChatMessage(role="user", content=task)]

    system_prompt = build_harness_system_prompt(
        skill_registry=active_mgr.skill_registry,
        agents_md_path=cfg.agents_md_path or DEFAULT_AGENTS_MD,
    )

    start_wall = time.perf_counter()
    traces: List[AgentStepTrace] = []
    call_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    permission_decisions: List[PermissionDecision] = []
    permission_blocks: List[PermissionDecision] = []
    stop_blocks: List[str] = []
    last_text = ""
    active_model = active_client.model_name
    active_provider = active_client.provider_name

    def _execute_tool_batch(
        tool_calls: List[ToolCall], step_num: int, trace_obj: Optional[AgentStepTrace]
    ) -> None:
        nonlocal verified_after_last_write
        for tc in tool_calls:
            # A. Permission Gate
            perm = active_policy.evaluate(tc.name, tc.arguments)
            permission_decisions.append(perm)
            session_store.append_event(
                "permission_decision",
                step=step_num,
                tool=tc.name,
                action=perm.action,
                approved=perm.approved,
                reason=perm.reason,
                rule_source=perm.rule_source,
            )
            audit_hook.record_custom(
                "permission",
                session_id=cfg.session_id,
                step=step_num,
                tool=tc.name,
                action=perm.action,
                approved=perm.approved,
                reason=perm.reason,
            )

            if not perm.approved:
                permission_blocks.append(perm)
                denied_payload = json.dumps(
                    {
                        "ok": False,
                        "blocked_by_permission": True,
                        "action": perm.action,
                        "reason": perm.reason,
                    },
                    ensure_ascii=False,
                )
                if trace_obj is not None:
                    trace_obj.tools.append(
                        ToolStepTrace(
                            tool_name=tc.name,
                            arguments=tc.arguments,
                            ok=False,
                            result_size_chars=len(denied_payload),
                            duration_ms=0.0,
                            error=perm.reason,
                        )
                    )
                messages.append(
                    ChatMessage(
                        role="tool",
                        content=denied_payload,
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        is_error=True,
                    )
                )
                session_store.append_event(
                    "tool_result",
                    step=step_num,
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    arguments=tc.arguments,
                    result_json=denied_payload,
                    ok=False,
                    duration_ms=0.0,
                    blocked_by_permission=True,
                )
                continue

            # B. Pre-Tool Hooks
            hook_ctx = HookToolContext(
                session_id=cfg.session_id,
                step_idx=step_num,
                tool_name=tc.name,
                arguments=dict(tc.arguments),
            )
            pre_res = active_hooks.run_pre_tool(hook_ctx)
            if not pre_res.allowed:
                blocked_payload = json.dumps(
                    {
                        "ok": False,
                        "blocked_by_hook": pre_res.hook_name,
                        "error": pre_res.block_reason,
                    },
                    ensure_ascii=False,
                )
                if trace_obj is not None:
                    trace_obj.tools.append(
                        ToolStepTrace(
                            tool_name=tc.name,
                            arguments=tc.arguments,
                            ok=False,
                            result_size_chars=len(blocked_payload),
                            duration_ms=0.0,
                            error=pre_res.block_reason,
                        )
                    )
                messages.append(
                    ChatMessage(
                        role="tool",
                        content=blocked_payload,
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        is_error=True,
                    )
                )
                session_store.append_event(
                    "tool_result",
                    step=step_num,
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    arguments=tc.arguments,
                    result_json=blocked_payload,
                    ok=False,
                    duration_ms=0.0,
                )
                continue

            exec_tc = ToolCall(id=tc.id, name=tc.name, arguments=pre_res.arguments)
            pre_activated = set(active_mgr.activated_tools)
            log = active_mgr.execute_tool_call(exec_tc, apply_hygiene=True)
            post_activated = set(active_mgr.activated_tools)
            if post_activated != pre_activated:
                session_store.append_event(
                    "tools_activated",
                    step=step_num,
                    tools=sorted(post_activated - pre_activated),
                )

            # C. Post-Tool Hooks
            post_res = active_hooks.run_post_tool(hook_ctx, log.result_json, log.ok, log.duration_ms)
            final_result_json = post_res.result_json if post_res.allowed else json.dumps(
                {"ok": False, "blocked_by_hook": post_res.hook_name, "error": post_res.block_reason},
                ensure_ascii=False,
            )
            final_ok = log.ok and post_res.allowed
            final_err = log.error if post_res.allowed else post_res.block_reason

            # D. Track self-verification & draft state
            is_mutating = tc.name in MUTATING_OR_EFFECT_TOOLS and final_ok
            draft_path_str = ""
            verified_ok = False
            if final_ok:
                try:
                    parsed_out = json.loads(final_result_json)
                    if tc.name == "draft_email" and parsed_out.get("saved_path"):
                        draft_path_str = str(parsed_out["saved_path"])
                    if is_mutating:
                        mutating_tools_called.append(tc.name)
                        verified_after_last_write = False
                    if tc.name == "verify_work" and parsed_out.get("verified"):
                        verified_after_last_write = True
                        verified_ok = True
                    elif tc.name == "run_skill_script" and parsed_out.get("ok"):
                        verified_after_last_write = True
                        verified_ok = True
                except Exception:
                    if is_mutating:
                        mutating_tools_called.append(tc.name)
                        verified_after_last_write = False

            if trace_obj is not None:
                trace_obj.tools.append(
                    ToolStepTrace(
                        tool_name=tc.name,
                        arguments=exec_tc.arguments,
                        ok=final_ok,
                        result_size_chars=len(final_result_json),
                        duration_ms=log.duration_ms,
                        error=final_err,
                    )
                )
            messages.append(
                ChatMessage(
                    role="tool",
                    content=final_result_json,
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    is_error=not final_ok,
                )
            )
            session_store.append_event(
                "tool_result",
                step=step_num,
                tool_call_id=tc.id,
                tool_name=tc.name,
                arguments=exec_tc.arguments,
                result_json=final_result_json,
                ok=final_ok,
                duration_ms=log.duration_ms,
                draft_path=draft_path_str,
                is_mutating=is_mutating,
                verified_ok=verified_ok,
            )

    def _finish(stop_reason: str, answer: str, cleanly: bool) -> HarnessAgentResult:
        session_store.append_event(
            "session_finished",
            stop_reason=stop_reason,
            final_answer=answer,
            completed_cleanly=cleanly,
        )
        res = AgentRunResult(
            final_answer=answer,
            stop_reason=stop_reason,
            completed_cleanly=cleanly,
            provider=active_provider,
            model=active_model,
            steps_taken=len(traces) if traces else max(0, start_step_idx - 1),
            traces=traces,
            total_usage=TokenUsage(
                input_tokens=total_in,
                output_tokens=total_out,
                total_tokens=total_tok,
                cached_tokens=total_cached,
            ),
            total_cost_usd=total_cost,
            elapsed_seconds=time.perf_counter() - start_wall,
        )
        return HarnessAgentResult(
            agent_result=res,
            budget_meter=meter,
            permission_decisions=permission_decisions,
            permission_blocks=permission_blocks,
            stop_blocks=stop_blocks,
            audit_log_path=audit_path,
            events_log_path=session_store.events_path,
            resumed_from_events=resumed_events_count,
            compactions_performed=compactor.compaction_count,
            activated_tools=sorted(active_mgr.activated_tools),
        )

    # Replay interrupted tool batch if process died mid-step before tool_results completed
    if pending_tool_calls:
        _execute_tool_batch(pending_tool_calls, max(1, start_step_idx - 1), None)

    for step_idx in range(start_step_idx, cfg.max_steps + 1):
        elapsed = time.perf_counter() - start_wall
        if elapsed >= cfg.timeout_seconds:
            return _finish(
                "timeout",
                _build_partial_report("timeout", f"{elapsed:.2f}s >= {cfg.timeout_seconds:.2f}s", traces, last_text),
                False,
            )

        if total_tok >= cfg.max_tokens_budget or total_cost >= cfg.max_cost_usd:
            detail = f"tokens={total_tok}/{cfg.max_tokens_budget}, cost=${total_cost:.4f}/${cfg.max_cost_usd:.4f}"
            return _finish(
                "budget_exceeded",
                _build_partial_report("budget_exceeded", detail, traces, last_text),
                False,
            )

        # 1. Context compaction past threshold
        compacted_this_step = False
        if step_idx > 1:
            messages, compacted_this_step = compactor.compact_if_needed(
                messages=messages,
                original_goal=task,
                scratchpad=scratchpad,
            )
            if compacted_this_step:
                call_counts.clear()
                session_store.append_event(
                    "compaction",
                    step=step_idx,
                    messages=[m.model_dump() for m in messages],
                )

        session_store.append_event("step_start", step=step_idx)
        active_tools = active_mgr.get_active_tool_definitions()
        snap = meter.measure_prompt(
            step=step_idx,
            system_prompt=system_prompt,
            active_tools=active_tools,
            messages=messages,
        )

        # 2. Call Model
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

        session_store.append_event(
            "assistant_message",
            step=step_idx,
            content=response.content,
            tool_calls=[tc.model_dump() for tc in response.tool_calls],
            usage=response.usage.model_dump(),
            cost_usd=response.cost_usd,
        )

        # 3. Stop / Self-Verification Gate
        if not response.tool_calls:
            stop_ctx = StopHookContext(
                session_id=cfg.session_id,
                step_idx=step_idx,
                task=task,
                final_answer=response.content.strip() or last_text,
                drafted_files=list(active_mgr.drafted_files),
                mutating_tools_called=list(mutating_tools_called),
                verified_after_last_write=verified_after_last_write,
                require_self_verification=cfg.require_self_verification,
            )
            stop_res = active_hooks.run_on_stop(stop_ctx)
            if not stop_res.allowed and len(stop_blocks) < cfg.max_stop_blocks:
                stop_blocks.append(stop_res.block_reason)
                messages.append(ChatMessage(role="assistant", content=response.content))
                messages.append(ChatMessage(role="user", content=stop_res.block_reason))
                session_store.append_event(
                    "stop_blocked",
                    step=step_idx,
                    hook=stop_res.hook_name,
                    feedback=stop_res.block_reason,
                )
                traces.append(step_trace)
                continue

            traces.append(step_trace)
            return _finish("completed", response.content.strip() or last_text, True)

        # 4. Repeat-call guard
        for tc in response.tool_calls:
            sig = (tc.name, json.dumps(tc.arguments, sort_keys=True))
            call_counts[sig] += 1
            if call_counts[sig] >= cfg.max_repeated_calls:
                traces.append(step_trace)
                detail = f"tool '{tc.name}' repeated {call_counts[sig]}x with identical args"
                return _finish("repeated_tool_call", _build_partial_report("repeated_tool_call", detail, traces, last_text), False)

        messages.append(
            ChatMessage(
                role="assistant",
                content=response.content,
                tool_calls=response.tool_calls,
            )
        )

        # 5. Execute Tool Calls through Permissions + Hooks
        _execute_tool_batch(response.tool_calls, step_idx, step_trace)
        traces.append(step_trace)

        if cfg.on_step_complete is not None:
            cfg.on_step_complete(step_idx)

    return _finish(
        "max_steps",
        _build_partial_report("max_steps", f"Reached max_steps={cfg.max_steps}", traces, last_text),
        False,
    )
