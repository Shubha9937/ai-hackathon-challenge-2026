"""Challenge 11 CLI: Durable Refund Workflow with Human-in-the-Loop."""

import argparse
import json
import sys

from challenges.ch11_durable_workflows.approval_server import create_approval_server
from challenges.ch11_durable_workflows.engine import RunSnapshot
from challenges.ch11_durable_workflows.refund_workflow import (
    RefundWorkflowConfig,
    build_refund_engine,
)


def _print_snapshot(snap: RunSnapshot, engine) -> None:
    print("\n" + "=" * 72)
    print(f"Workflow Run: {snap.run_id} | Status: {snap.status} | Step: {snap.current_step}")
    print("=" * 72)
    print(f"Order ID:        {snap.state.get('order_id')}")
    print(f"Step Order:      {' -> '.join(snap.step_order)}")
    print(f"Route:           {snap.state.get('route')}")
    print(f"Computed Amount: {snap.state.get('computed_amount')}")
    print(f"Approved Amount: {snap.state.get('approved_amount')}")
    if snap.status == "paused_for_approval":
        print(f"INTERRUPT:       {snap.state.get('interrupt_payload')}")
        print(
            f"To decide later: python -m challenges.ch11_durable_workflows.desk "
            f"decision {snap.run_id} --approve | --reject | --edit-amount <amt>"
        )
    if snap.state.get("refund_execution"):
        print(f"Refund Ledger:   {json.dumps(snap.state['refund_execution'], ensure_ascii=False)}")
    if snap.state.get("notification"):
        print(f"Notification:    {snap.state['notification'].get('outbox_path')} (rounds={snap.state['notification'].get('eval_rounds')})")
    print("-" * 72)
    print(engine.format_timeline(snap.run_id))
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Meridian Supply Co. - Challenge 11 Durable Refund Workflow CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # start
    p_start = sub.add_parser("start", help="Start a durable refund workflow run.")
    p_start.add_argument("request", help="Customer refund request message.")
    p_start.add_argument("--run-id", default=None)
    p_start.add_argument("--provider", choices=["gpt", "claude"], default=None)
    p_start.add_argument("--offline", action="store_true", help="Run without live LLM calls (deterministic steps).")
    p_start.add_argument("--threshold", type=float, default=5000.0)

    # decision
    p_dec = sub.add_parser("decision", help="Submit approve / reject / edit-amount decision for paused run.")
    p_dec.add_argument("run_id", help="Workflow run_id to resume.")
    grp = p_dec.add_mutually_exclusive_group(required=True)
    grp.add_argument("--approve", action="store_true")
    grp.add_argument("--reject", action="store_true")
    grp.add_argument("--edit-amount", type=float, default=None)
    p_dec.add_argument("--approver", default="manager@meridian.example")
    p_dec.add_argument("--note", default="")
    p_dec.add_argument("--provider", choices=["gpt", "claude"], default=None)
    p_dec.add_argument("--offline", action="store_true")

    # timeline
    p_tl = sub.add_parser("timeline", help="Print chronological timeline for any workflow run.")
    p_tl.add_argument("run_id")

    # list
    sub.add_parser("list", help="List persisted workflow runs.")

    # serve HTTP approval webhook
    p_srv = sub.add_parser("serve", help="Run HTTP approval server for interrupt/resume decisions.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8766)
    p_srv.add_argument("--offline", action="store_true")

    # escalate-check (Stretch)
    p_esc = sub.add_parser("escalate-check", help="Escalate paused approvals waiting > N hours.")
    p_esc.add_argument("--hours", type=float, default=24.0)

    # replay (Stretch)
    p_rep = sub.add_parser("replay", help="Replay a run from a checkpoint step with an updated prompt.")
    p_rep.add_argument("run_id")
    p_rep.add_argument("--from-step", required=True)
    p_rep.add_argument("--prompt", required=True)
    p_rep.add_argument("--offline", action="store_true")

    args = parser.parse_args()

    if args.command == "start":
        cfg = RefundWorkflowConfig(auto_approve_threshold=args.threshold, use_llm=not args.offline)
        eng = build_refund_engine(config=cfg, provider=args.provider)
        snap = eng.start({"request_text": args.request}, run_id=args.run_id)
        _print_snapshot(snap, eng)
        return 0

    if args.command == "decision":
        cfg = RefundWorkflowConfig(use_llm=not args.offline)
        eng = build_refund_engine(config=cfg, provider=args.provider)
        if args.approve:
            payload = {"decision": "approve", "approver": args.approver, "note": args.note}
        elif args.reject:
            payload = {"decision": "reject", "approver": args.approver, "note": args.note}
        else:
            payload = {
                "decision": "edit_amount",
                "amount": args.edit_amount,
                "approver": args.approver,
                "note": args.note,
            }
        snap = eng.resume(args.run_id, human_input=payload)
        _print_snapshot(snap, eng)
        return 0

    if args.command == "timeline":
        eng = build_refund_engine(RefundWorkflowConfig(use_llm=False))
        print(eng.format_timeline(args.run_id))
        return 0

    if args.command == "list":
        eng = build_refund_engine(RefundWorkflowConfig(use_llm=False))
        runs = eng.list_runs()
        for r in runs:
            print(f"{r.run_id} | {r.status:19s} | {r.state.get('order_id', '-'):14s} | amt={r.state.get('approved_amount')} | steps={' -> '.join(r.step_order)}")
        return 0

    if args.command == "serve":
        cfg = RefundWorkflowConfig(use_llm=not args.offline)
        srv = create_approval_server(
            host=args.host,
            port=args.port,
            engine_factory=lambda: build_refund_engine(cfg),
        )
        print(f"Approval HTTP server listening on http://{args.host}:{args.port} (POST /runs/{{id}}/decision)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0

    if args.command == "escalate-check":
        eng = build_refund_engine(RefundWorkflowConfig(use_llm=False))
        esc = eng.check_escalations(max_wait_hours=args.hours)
        print(json.dumps({"escalated_runs": esc, "count": len(esc)}, indent=2))
        return 0

    if args.command == "replay":
        eng = build_refund_engine(RefundWorkflowConfig(use_llm=not args.offline))
        snap = eng.replay_from_step(
            args.run_id,
            args.from_step,
            prompt_overrides={args.from_step: args.prompt},
        )
        _print_snapshot(snap, eng)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
