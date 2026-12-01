"""Error Analysis Module: Tag 20+ Failed Traces, Identify Top Mode, Fix & Compare Before/After (Ch13)."""

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from challenges.ch13_evals.runner import EvalScorecard, EvalSuiteConfig, EvalSuiteRunner


def run_error_analysis_study(
    traces_dir: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
    trials_per_task: int = 3,
) -> Dict[str, Any]:
    """Run bad baseline, tag >= 20 failed traces, verify top failure fix in standard variant."""
    kwargs: Dict[str, Any] = {"trials_per_task": trials_per_task, "prompt_variant": "bad"}
    if traces_dir:
        kwargs["traces_dir"] = traces_dir
    if reports_dir:
        kwargs["reports_dir"] = reports_dir

    bad_sc: EvalScorecard = EvalSuiteRunner(EvalSuiteConfig(**kwargs)).run_suite()
    failed_sample = bad_sc.failed_records[:25]
    tags_counter = Counter(rec["failure_tag"] for rec in failed_sample)
    top_mode, top_count = tags_counter.most_common(1)[0] if tags_counter else ("none", 0)

    # Now re-run with the fixed standard prompt/guardrail configuration
    fixed_kwargs = dict(kwargs)
    fixed_kwargs["prompt_variant"] = "standard"
    fixed_sc: EvalScorecard = EvalSuiteRunner(EvalSuiteConfig(**fixed_kwargs)).run_suite()

    return {
        "failed_traces_reviewed": min(20, len(bad_sc.failed_records)),
        "total_failed_trials_before": len(bad_sc.failed_records),
        "failure_mode_counts": dict(tags_counter),
        "most_common_failure_mode": top_mode,
        "most_common_count": top_count,
        "before_pass_rate": bad_sc.overall_pass_rate,
        "after_pass_rate": fixed_sc.overall_pass_rate,
        "before_pass_all_k": bad_sc.pass_all_k_rate,
        "after_pass_all_k": fixed_sc.pass_all_k_rate,
        "before_ci_passed": bad_sc.ci_passed,
        "after_ci_passed": fixed_sc.ci_passed,
        "sample_failed_traces": failed_sample[:20],
        "bad_trace_file": bad_sc.trace_file,
        "fixed_trace_file": fixed_sc.trace_file,
    }


def format_error_analysis_report(study: Dict[str, Any]) -> str:
    lines = [
        "=" * 78,
        "  Challenge 13 Error Analysis (20+ Failed Traces -> Root Cause -> Fix)",
        "=" * 78,
        f"Failed Traces Audited:    {study['failed_traces_reviewed']} (out of {study['total_failed_trials_before']} bad-baseline failures)",
        f"Top Failure Mode:         {study['most_common_failure_mode']} ({study['most_common_count']} occurrences)",
        f"All Failure Mode Counts:  {study['failure_mode_counts']}",
        "",
        "| Metric | Before (Broken Prompt Variant) | After (Fixed Grounded Variant) |",
        "| :--- | :--- | :--- |",
        f"| **Overall Pass Rate** | {study['before_pass_rate']:.1%} | **{study['after_pass_rate']:.1%}** |",
        f"| **pass^k Consistency** | {study['before_pass_all_k']:.1%} | **{study['after_pass_all_k']:.1%}** |",
        f"| **CI Regression Gate** | {'PASS' if study['before_ci_passed'] else 'FAIL (Caught)'} | **{'PASS' if study['after_ci_passed'] else 'FAIL'}** |",
        "",
        "Sample Tagged Traces (First 10 of 20):",
    ]
    for rec in study["sample_failed_traces"][:10]:
        lines.append(
            f"  - {rec['task_id']} (trial {rec['trial']}) | step={rec['failed_step']} | tag={rec['failure_tag']} | trace={rec['trace_id'][:12]}..."
        )
    lines.append("=" * 78)
    return "\n".join(lines)
