"""Challenge 7 CLI – Autonomous ReAct Agent Loop for Desk."""

import argparse
import logging
import sys
from typing import Optional

from challenges.ch07_agent_loop.agent import (
    AgentConfig,
    AgentRunResult,
    format_trace,
    run_agent_loop,
)
from config.settings import ConfigurationError
from models import ModelClientError


def format_run_output(result: AgentRunResult, show_trace: bool = True) -> str:
    """Format the readable step trace, final answer, and telemetry footer."""
    parts = []
    if show_trace:
        parts.append(format_trace(result))

    parts.extend([
        "",
        "=" * 65,
        f"Desk Agent Result (stop_reason={result.stop_reason}):",
        "=" * 65,
        result.final_answer,
        "-" * 65,
        f"Provider:       {result.provider} (Model: {result.model})",
        f"Steps Taken:    {result.steps_taken}",
        f"Completed:      {result.completed_cleanly}",
        f"Elapsed Time:   {result.elapsed_seconds:.3f} s",
        f"Input Tokens:   {result.total_usage.input_tokens}",
        f"Output Tokens:  {result.total_usage.output_tokens}",
        f"Total Tokens:   {result.total_usage.total_tokens}",
        f"Estimated Cost: ${result.total_cost_usd:.6f}",
        "=" * 65,
    ])
    return "\n".join(parts)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Challenge 7."""
    parser = argparse.ArgumentParser(
        prog="python -m challenges.ch07_agent_loop.desk",
        description="Desk Assistant - Challenge 7: The Agent Loop (From Scratch)",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Subcommand to execute")

    for cmd_name in ("run", "ask"):
        p = subparsers.add_parser(cmd_name, help="Run the Desk ReAct agent loop on a multi-step task")
        p.add_argument("task", type=str, help="Task or question for Desk")
        p.add_argument("--provider", "-p", type=str, choices=["gpt", "claude"], default=None)
        p.add_argument("--max-steps", type=int, default=10, help="Maximum loop iterations (default: 10)")
        p.add_argument("--max-tokens-budget", type=int, default=30000, help="Total token budget across loop")
        p.add_argument("--max-cost", type=float, default=0.25, help="Hard USD spend cap per run (default: $0.25)")
        p.add_argument("--timeout", type=float, default=90.0, help="Wall-clock timeout in seconds (default: 90s)")
        p.add_argument("--max-output-tokens", type=int, default=1500, help="Max output tokens per step")
        p.add_argument("--with-todo", action="store_true", default=False, help="Enable todo-list planning tool (Stretch)")
        p.add_argument("--no-trace", action="store_true", default=False, help="Hide per-step execution trace")

    return parser


def main(args: Optional[list[str]] = None) -> int:
    """CLI entry point for Challenge 7."""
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
            timeout_seconds=parsed.timeout,
            max_output_tokens=parsed.max_output_tokens,
            enable_todo=parsed.with_todo,
        )

        try:
            result = run_agent_loop(task=task, provider=parsed.provider, config=cfg)
            print(format_run_output(result, show_trace=not parsed.no_trace))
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
