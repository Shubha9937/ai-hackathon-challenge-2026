"""Challenge 10 CLI: Governed Desk Harness (`run`, `--resume`, `skills`, `rules`, `sandbox-check`)."""

import argparse
import json
from pathlib import Path
import sys

from challenges.ch07_agent_loop.agent import format_trace
from challenges.ch10_harness.agent import HarnessConfig, HarnessAgentResult, run_harness_loop
from challenges.ch10_harness.harness_tools import append_agents_rule, load_agents_instructions
from challenges.ch10_harness.sandbox import CodeSandbox
from challenges.ch10_harness.skills import SkillRegistry


def _print_result(hres: HarnessAgentResult, quiet_trace: bool = False) -> None:
    res = hres.agent_result
    if not quiet_trace and res.traces:
        print(format_trace(res))
        print("\n=== [BUDGET METER] Per-Step Breakdown ===")
        print(hres.budget_meter.format_breakdown_table())
        print("\n=== [BEFORE / AFTER] Cost Comparison ===")
        print(hres.budget_meter.format_before_after_table(hres.budget_meter.build_before_after_comparison()))

    if hres.permission_blocks:
        print("\n=== [PERMISSION GATE] Blocked Actions ===")
        for dec in hres.permission_blocks:
            print(f"  - tool={dec.tool_name} | action={dec.action} | {dec.reason}")

    if hres.stop_blocks:
        print("\n=== [VERIFY-BEFORE-FINISH HOOK] Interceptions ===")
        for msg in hres.stop_blocks:
            print(f"  - {msg}")

    print("\n" + "=" * 68)
    print(f"Desk Harness Result (stop_reason={res.stop_reason}):")
    print("=" * 68)
    print(res.final_answer)
    print("-" * 68)
    print(
        f"Provider:          {res.provider} (Model: {res.model})\n"
        f"Steps Taken:       {res.steps_taken} | Compactions: {hres.compactions_performed}\n"
        f"Resumed Events:    {hres.resumed_from_events}\n"
        f"Activated Tools:   {hres.activated_tools}\n"
        f"Input Tokens:      {res.total_usage.input_tokens} (Cached: {res.total_usage.cached_tokens})\n"
        f"Output Tokens:     {res.total_usage.output_tokens}\n"
        f"Estimated Cost:    ${res.total_cost_usd:.6f}\n"
        f"Audit Log:         {hres.audit_log_path}\n"
        f"Events JSONL:      {hres.events_log_path}"
    )
    print("=" * 68)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Meridian Supply Co. - Desk Challenge 10 Agent Harness CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run (supports --resume <id> and all permission/sandbox flags)
    p_run = sub.add_parser("run", help="Run or resume a governed Desk harness session.")
    p_run.add_argument("prompt", nargs="?", default="", help="Task prompt for Desk (optional with --resume).")
    p_run.add_argument("--provider", choices=["gpt", "claude"], default=None)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--session-id", default="harness_default", help="Session ID for JSONL persistence.")
    p_run.add_argument("--resume", default=None, help="Resume an existing interrupted session by ID (`--resume <id>`).")
    p_run.add_argument("--mode", choices=["read-only", "ask-on-write", "auto"], default="ask-on-write")
    p_run.add_argument("--non-interactive", action="store_true", help="Deny 'ask' permission gates without blocking stdin.")
    p_run.add_argument("--no-self-verify", action="store_true", help="Disable strict post-write verify_work requirement.")
    p_run.add_argument("--max-steps", type=int, default=12)
    p_run.add_argument("--max-cost", type=float, default=0.25)
    p_run.add_argument("--threshold", type=int, default=2200, help="Compaction token threshold.")
    p_run.add_argument("--quiet-trace", action="store_true")

    # skills list / inspect
    p_skills = sub.add_parser("skills", help="List available disk-based skill folders.")
    p_skills.add_argument("action", choices=["list", "show"])
    p_skills.add_argument("name", nargs="?", default="")

    # rules inspect / append
    p_rules = sub.add_parser("rules", help="View or append rules in AGENTS.md.")
    p_rules.add_argument("action", choices=["show", "add"])
    p_rules.add_argument("text", nargs="?", default="")

    # sandbox-check
    p_sb = sub.add_parser("sandbox-check", help="Run direct sandbox security isolation check.")
    p_sb.add_argument("--workdir", default=None)

    args = parser.parse_args()

    if args.command == "skills":
        reg = SkillRegistry()
        if args.action == "list":
            print(reg.build_prompt_index())
            return 0
        print(json.dumps(reg.load_skill(args.name), indent=2))
        return 0

    if args.command == "rules":
        if args.action == "show":
            print(load_agents_instructions() or "(AGENTS.md is empty)")
            return 0
        if not args.text:
            print("Error: provide rule text to append.", file=sys.stderr)
            return 1
        path = append_agents_rule(args.text)
        print(f"Appended rule to {path}")
        return 0

    if args.command == "sandbox-check":
        sb = CodeSandbox(workdir=Path(args.workdir) if args.workdir else None)
        print(f"Backend: {sb.resolve_backend()} | Workdir: {sb.workdir}")
        checks = {
            "workdir_compute": sb.run_python("import pathlib; pathlib.Path('ok.txt').write_text('hi'); print(pathlib.Path('ok.txt').read_text())"),
            "home_read_blocked": sb.run_python("import os, pathlib; print(open(os.path.join('/home/sp', '.env')).read())"),
            "network_blocked": sb.run_python("import urllib.request; print(urllib.request.urlopen('https://example.com').status)"),
        }
        for label, res in checks.items():
            last_err = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else ""
            print(f"[{label}] ok={res.ok} exit={res.exit_code} blocked={res.blocked_reason} stderr={last_err} stdout={res.stdout.strip()}")
        return 0

    # args.command == "run"
    is_resume = bool(args.resume)
    session_id = args.resume or args.session_id
    if not is_resume and not args.prompt:
        print("Error: provide a prompt or pass --resume <session_id>.", file=sys.stderr)
        return 1

    cfg = HarnessConfig(
        session_id=session_id,
        resume=is_resume,
        mode=args.mode,
        non_interactive=args.non_interactive,
        require_self_verification=not args.no_self_verify,
        max_steps=args.max_steps,
        max_cost_usd=args.max_cost,
        compaction_threshold_tokens=args.threshold,
    )
    hres = run_harness_loop(
        task=args.prompt,
        provider=args.provider,
        model_name=args.model,
        config=cfg,
    )
    _print_result(hres, quiet_trace=args.quiet_trace)
    return 0 if hres.agent_result.completed_cleanly else 1


if __name__ == "__main__":
    sys.exit(main())
