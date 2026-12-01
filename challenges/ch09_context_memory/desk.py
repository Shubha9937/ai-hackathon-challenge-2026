"""Challenge 9 CLI – Context Engineering, Memory & 60-Step Benchmark."""

import argparse
import logging
import sys
from typing import Optional

from challenges.ch07_agent_loop.agent import AgentConfig, format_trace
from challenges.ch09_context_memory.agent import (
    run_60_step_benchmark,
    run_context_agent_loop,
)
from challenges.ch09_context_memory.compactor import ContextCompactor, SessionScratchpad
from challenges.ch09_context_memory.memory_store import CustomerMemoryStore
from config.settings import ConfigurationError
from models import ModelClientError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m challenges.ch09_context_memory.desk",
        description="Desk Assistant - Challenge 9: Context Engineering and Memory",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Subcommand to execute")

    # run / ask
    for cmd in ("run", "ask"):
        p = subparsers.add_parser(cmd, help="Run Desk with context compaction, tools-on-demand & long-term memory")
        p.add_argument("task", type=str, help="Task or customer request")
        p.add_argument("--provider", "-p", type=str, choices=["gpt", "claude"], default=None)
        p.add_argument("--session-id", type=str, default="ch09_cli_session", help="Session ID for scratchpad notes.md")
        p.add_argument("--threshold", type=int, default=2600, help="Compaction history token threshold")
        p.add_argument("--max-steps", type=int, default=12)
        p.add_argument("--max-tokens-budget", type=int, default=60000)
        p.add_argument("--max-cost", type=float, default=0.35)
        p.add_argument("--no-trace", action="store_true", default=False)

    # benchmark
    subparsers.add_parser(
        "benchmark",
        help="Run the zero-cost 60-step context benchmark and print Before/After cost & budget tables",
    )

    # memory
    mem_p = subparsers.add_parser("memory", help="Inspect or manage per-customer long-term memory store")
    mem_sub = mem_p.add_subparsers(dest="mem_action")
    mem_sub.add_parser("list", help="List all stored customer memory files")
    read_p = mem_sub.add_parser("read", help="Read memory for a specific customer")
    read_p.add_argument("customer", type=str)
    set_p = mem_sub.add_parser("set", help="Store a customer memory key/value fact")
    set_p.add_argument("customer", type=str)
    set_p.add_argument("key", type=str)
    set_p.add_argument("value", type=str)

    return parser


def main(args: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = build_parser()
    parsed = parser.parse_args(args)

    if parsed.subcommand in ("run", "ask"):
        task = parsed.task.strip()
        if not task:
            print("Error: Task cannot be empty.", file=sys.stderr)
            return 1

        cfg = AgentConfig(
            max_steps=parsed.max_steps,
            max_tokens_budget=parsed.max_tokens_budget,
            max_cost_usd=parsed.max_cost,
        )
        pad = SessionScratchpad(session_id=parsed.session_id)
        comp = ContextCompactor(threshold_tokens=parsed.threshold)

        try:
            ctx_res = run_context_agent_loop(
                task=task,
                provider=parsed.provider,
                config=cfg,
                compactor=comp,
                scratchpad=pad,
            )
            ar = ctx_res.agent_result
            if not parsed.no_trace:
                print(format_trace(ar))
                print("\n=== [BUDGET METER] Per-Step Breakdown ===")
                print(ctx_res.budget_meter.format_breakdown_table())
                print("\n=== [BEFORE / AFTER] Cost Comparison ===")
                print(ctx_res.budget_meter.format_before_after_table(ctx_res.before_after))

            print("\n" + "=" * 65)
            print(f"Desk Context Agent Result (stop_reason={ar.stop_reason}):")
            print("=" * 65)
            print(ar.final_answer)
            print("-" * 65)
            print(f"Provider:          {ar.provider} (Model: {ar.model})")
            print(f"Steps Taken:       {ar.steps_taken} | Compactions: {ctx_res.compactions_performed}")
            print(f"Activated Tools:   {ctx_res.activated_tools or 'core only'}")
            print(f"Input Tokens:      {ar.total_usage.input_tokens} (Cached: {ar.total_usage.cached_tokens})")
            print(f"Output Tokens:     {ar.total_usage.output_tokens}")
            print(f"Estimated Cost:    ${ar.total_cost_usd:.6f}")
            print("=" * 65)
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

    elif parsed.subcommand == "benchmark":
        ctx_res = run_60_step_benchmark()
        ar = ctx_res.agent_result
        print("\n" + "=" * 75)
        print("  Meridian Supply Co. - Challenge 9: 60-Step Context Engineering Benchmark")
        print("=" * 75)
        print(f"Final Answer:  {ar.final_answer}")
        print(f"Steps Taken:   {ar.steps_taken} | Compactions: {ctx_res.compactions_performed} | Completed: {ar.completed_cleanly}")
        print("\n--- Per-Step Token Budget Breakdown (Sampled) ---")
        print(ctx_res.budget_meter.format_breakdown_table())
        print("\n--- Before vs After Cost & Context Comparison ---")
        print(ctx_res.budget_meter.format_before_after_table(ctx_res.before_after))
        print("=" * 75 + "\n")
        return 0

    elif parsed.subcommand == "memory":
        store = CustomerMemoryStore()
        if parsed.mem_action == "list":
            print(store.list_customers())
            return 0
        elif parsed.mem_action == "read":
            print(store.read_memory(parsed.customer))
            return 0
        elif parsed.mem_action == "set":
            res = store.write_memory(parsed.customer, parsed.key, parsed.value)
            print(res)
            return 0 if res.get("ok") else 1
        else:
            parser.print_help()
            return 1

    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
