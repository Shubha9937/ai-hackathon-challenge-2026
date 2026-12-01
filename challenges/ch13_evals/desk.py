"""Challenge 13 CLI: Evals Scorecard, CI Regression Gate, Calibration, Trace Inspection & Error Analysis."""

import argparse
import json
from pathlib import Path
import sys

from challenges.ch13_evals.error_analysis import (
    format_error_analysis_report,
    run_error_analysis_study,
)
from challenges.ch13_evals.graders import LLMJudgeGrader
from challenges.ch13_evals.runner import (
    EvalSuiteConfig,
    EvalSuiteRunner,
    format_model_cost_quality_table,
    format_scorecard,
    score_online_trace_sample,
)
from models import get_client


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Meridian Supply Co. - Challenge 13 Evals & Observability CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # eval (CI regression gate)
    p_eval = sub.add_parser("eval", help="Run 55-task multi-trial eval suite and enforce CI threshold.")
    p_eval.add_argument("--trials", type=int, default=3, help="Trials per task (default 3).")
    p_eval.add_argument("--min-pass-rate", type=float, default=0.90)
    p_eval.add_argument("--min-pass-all-k", type=float, default=0.85)
    p_eval.add_argument("--variant", choices=["standard", "bad"], default="standard")
    p_eval.add_argument("--live-judge", action="store_true", help="Use live LLM judge during eval.")
    p_eval.add_argument("--provider", choices=["gpt", "claude"], default=None)
    p_eval.add_argument("--otlp-endpoint", default=None)

    # calibrate (20 human labels vs judge)
    p_cal = sub.add_parser("calibrate", help="Calibrate LLM-as-judge against 20 human-labeled samples.")
    p_cal.add_argument("--live", action="store_true", help="Call live LLM judge on the 20 calibration samples.")
    p_cal.add_argument("--provider", choices=["gpt", "claude"], default=None)

    # error-analysis
    p_err = sub.add_parser("error-analysis", help="Tag 20 failed traces, fix top mode, and show Before/After.")
    p_err.add_argument("--trials", type=int, default=3)

    # inspect-trace
    p_insp = sub.add_parser("inspect-trace", help="Open OTel JSONL trace for a task and show failed step spans.")
    p_insp.add_argument("trace_file")
    p_insp.add_argument("--task-id", required=True)

    # online-sample (Stretch)
    p_onl = sub.add_parser("online-sample", help="Score a sample of live OTel traces continuously.")
    p_onl.add_argument("trace_file")
    p_onl.add_argument("--rate", type=float, default=0.25)

    args = parser.parse_args()

    if args.command == "eval":
        judge_client = get_client(provider=args.provider) if args.live_judge else None
        cfg = EvalSuiteConfig(
            trials_per_task=args.trials,
            min_pass_rate=args.min_pass_rate,
            min_pass_all_k_rate=args.min_pass_all_k,
            prompt_variant=args.variant,
            use_llm_judge=args.live_judge,
            otlp_endpoint=args.otlp_endpoint,
        )
        sc = EvalSuiteRunner(cfg).run_suite(judge_client=judge_client)
        print(format_scorecard(sc))
        return 0 if sc.ci_passed else 1

    if args.command == "calibrate":
        client = get_client(provider=args.provider) if args.live else None
        judge = LLMJudgeGrader(client=client, use_llm=args.live)
        cal = judge.calibrate_against_human_labels()
        print(json.dumps(cal, indent=2))
        return 0

    if args.command == "error-analysis":
        study = run_error_analysis_study(trials_per_task=args.trials)
        print(format_error_analysis_report(study))
        return 0

    if args.command == "inspect-trace":
        lines = Path(args.trace_file).read_text(encoding="utf-8").splitlines()
        spans = [json.loads(ln) for ln in lines if ln.strip()]
        matching = [
            s for s in spans if s.get("attributes", {}).get("desk.task_id") == args.task_id
        ]
        matching.sort(key=lambda s: s.get("start_time_ns", 0))
        for sp in matching:
            attrs = sp.get("attributes", {})
            print(
                f"span={sp['span_id']} parent={sp['parent_span_id']} | {sp['name']} | "
                f"dur={sp['duration_ms']}ms | status={sp['status']} | attrs={json.dumps(attrs)}"
            )
        return 0

    if args.command == "online-sample":
        print(json.dumps(score_online_trace_sample(Path(args.trace_file), sample_rate=args.rate), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
