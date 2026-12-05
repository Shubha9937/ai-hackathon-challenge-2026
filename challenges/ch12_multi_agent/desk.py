"""Challenge 12 CLI: Multi-Agent 500-Order Audit & A2A Pricing Service."""

import argparse
import json
import sys

import uvicorn

from challenges.ch12_multi_agent.a2a_server import create_a2a_app
from challenges.ch12_multi_agent.orchestrator import (
    MultiAgentAuditConfig,
    format_comparison_table,
    run_multi_agent_audit,
    run_single_agent_audit,
)
from challenges.ch12_multi_agent.subagents import PricingAuditorAgent


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Meridian Supply Co. - Challenge 12 Multi-Agent Orchestrator & A2A CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # audit
    p_aud = sub.add_parser("audit", help="Run the multi-agent 500-order audit (Orchestrator + A2A Pricing + Policy + Verifier + Summariser).")
    p_aud.add_argument("--batch-size", type=int, default=100)
    p_aud.add_argument("--concurrency", type=int, default=4)
    p_aud.add_argument("--provider", choices=["gpt", "claude"], default=None)
    p_aud.add_argument("--offline", action="store_true", help="Run deterministic tool audit with zero LLM calls.")
    p_aud.add_argument("--a2a-url", default=None, help="Optional live remote Pricing Auditor A2A server URL.")

    # compare
    p_cmp = sub.add_parser("compare", help="Benchmark Single-Agent baseline vs. Parallel Multi-Agent over A2A.")
    p_cmp.add_argument("--batch-size", type=int, default=100)
    p_cmp.add_argument("--concurrency", type=int, default=4)
    p_cmp.add_argument("--provider", choices=["gpt", "claude"], default=None)
    p_cmp.add_argument("--offline", action="store_true")
    p_cmp.add_argument("--sim-delay", type=float, default=0.0, help="Optional simulated step latency (s) when benchmarking offline.")

    # serve-a2a
    p_srv = sub.add_parser("serve-a2a", help="Serve the Pricing Auditor over A2A HTTP + JSON-RPC 2.0.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8767)
    p_srv.add_argument("--offline", action="store_true")

    args = parser.parse_args()

    if args.command == "serve-a2a":
        app = create_a2a_app(
            pricing_agent_factory=lambda: PricingAuditorAgent(use_llm=not args.offline),
            base_url=f"http://{args.host}:{args.port}",
        )
        print(f"Serving Meridian Pricing Auditor A2A at http://{args.host}:{args.port}")
        print(f"Agent Card: http://{args.host}:{args.port}/.well-known/agent-card.json")
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        return 0

    if args.command == "audit":
        cfg = MultiAgentAuditConfig(
            batch_size=args.batch_size,
            concurrency_limit=args.concurrency,
            use_llm=not args.offline,
            a2a_url=args.a2a_url,
        )
        res = run_multi_agent_audit(cfg, provider=args.provider)
        print("\n=== A2A Agent Card Discovered ===")
        print(json.dumps(res.a2a_agent_card, indent=2))
        print("\n=== Multi-Agent 500-Order Audit Report ===")
        print(f"Run ID:           {res.run_id}")
        print(f"Execution Mode:   {res.execution_mode} (model={res.model_used}, model_calls={res.model_calls})")
        print(f"Batches:          {res.batches_succeeded}/{res.batches_planned} succeeded | failures={len(res.partial_failures)}")
        print(f"Planted Found:    {res.key_evaluation['matched']} / {res.key_evaluation['planted_total']} (Recall={res.key_evaluation['recall']:.0%})")
        print(f"Verifier:         {res.verifier_report.confirmed_count} confirmed, {res.verifier_report.false_positives} false positives")
        print(f"Wall Clock:       {res.wall_clock_seconds:.3f}s")
        print(f"Total Tokens:     {res.total_tokens} (in={res.total_input_tokens}, out={res.total_output_tokens})")
        print(f"Total Cost:       ${res.total_cost_usd:.6f}")
        print(f"Blackboard Dir:   {res.blackboard_dir}")
        print("\nExecutive Summary:\n" + res.summary.executive_summary)
        return 0

    if args.command == "compare":
        cfg = MultiAgentAuditConfig(
            batch_size=args.batch_size,
            concurrency_limit=args.concurrency,
            use_llm=not args.offline,
            simulated_worker_delay_s=args.sim_delay,
        )
        single = run_single_agent_audit(cfg, provider=args.provider)
        multi = run_multi_agent_audit(cfg, provider=args.provider)
        print("\n=== Single-Agent vs. Multi-Agent Audit Comparison ===")
        print(format_comparison_table(single, multi))
        print("\nPer-Subagent Cost & Token Attribution:")
        for u in multi.worker_usages:
            print(
                f"  - {u['agent_name']:14s} ({u['role']:15s}): "
                f"calls={u.get('model_calls', 0)} ({u.get('model_used', 'none')}) | "
                f"tok={u['total_tokens']:5d} | ${u['cost_usd']:.6f} | {u['duration_seconds']:.3f}s | ok={u['ok']}"
            )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
