"""Tests for Challenge 13: OpenTelemetry GenAI Spans, 55-Task Evals, Calibration, CI Gate & Error Analysis."""

import json
from pathlib import Path
import subprocess
import sys

from challenges.ch13_evals.dataset import CALIBRATION_SAMPLES_20, build_eval_dataset_55
from challenges.ch13_evals.error_analysis import format_error_analysis_report, run_error_analysis_study
from challenges.ch13_evals.graders import LLMJudgeGrader
from challenges.ch13_evals.otel_tracing import DeskTelemetry, TracedModelClient
from challenges.ch13_evals.runner import (
    EvalSuiteConfig,
    EvalSuiteRunner,
    format_model_cost_quality_table,
    format_scorecard,
    score_online_trace_sample,
)
from models.base_client import ChatMessage, ModelResponse, TokenUsage


def test_dataset_size_and_refuse_escalate_coverage():
    tasks = build_eval_dataset_55()
    assert len(tasks) >= 50
    cats = {t.category for t in tasks}
    assert {"extraction", "policy_qa", "tool_agent", "refund_workflow", "multi_agent_audit"} == cats
    assert any("refuse" in t.expected_outcome for t in tasks)
    assert any("escalate" in t.expected_outcome or "blocked" in t.expected_outcome for t in tasks)
    assert len(CALIBRATION_SAMPLES_20) == 20


def test_otel_genai_spans_and_traced_model_client(tmp_path: Path):
    class FakeLLM:
        provider_name = "gpt"
        model_name = "gpt-6.2-sol"

        def generate(self, messages, system=None, **kwargs):
            return ModelResponse(
                content="OK",
                model="gpt-6.2-sol",
                provider="gpt",
                usage=TokenUsage(input_tokens=42, output_tokens=11, total_tokens=53),
                cost_usd=0.0002,
            )

        def chat_with_tools(self, messages, tools, system=None, **kwargs):
            return self.generate(messages, system=system)

    tel = DeskTelemetry(run_id="otel_unit", traces_dir=tmp_path)
    wrapped = TracedModelClient(FakeLLM(), tel)

    with tel.start_span("gen_ai.agent.task", {"desk.task_id": "t_otel", "desk.trial": 1}):
        wrapped.generate([ChatMessage(role="user", content="Hi")])

    recs = tel.inspect_failed_trace("t_otel") if False else tel.load_trace_records()
    assert len(recs) == 2
    llm_span = next(r for r in recs if r["name"] == "gen_ai.client.generate")
    assert llm_span["attributes"]["gen_ai.usage.input_tokens"] == 42
    assert llm_span["attributes"]["gen_ai.usage.output_tokens"] == 11
    assert llm_span["attributes"]["desk.cost_usd"] == 0.0002
    assert llm_span["parent_span_id"] is not None


def test_judge_calibration_against_20_human_samples():
    judge = LLMJudgeGrader(use_llm=False)
    cal = judge.calibrate_against_human_labels(CALIBRATION_SAMPLES_20)
    assert cal["samples"] == 20
    assert cal["agreement_rate"] >= 0.90
    assert cal["cohens_kappa"] >= 0.80


def test_full_55_task_eval_ci_pass_and_bad_prompt_caught_by_ci(tmp_path: Path):
    # 1. Standard build passes scorecard + variance metrics + OTel trace inspection
    std_cfg = EvalSuiteConfig(
        run_id="ci_std",
        trials_per_task=3,
        min_pass_rate=0.90,
        min_pass_all_k_rate=0.85,
        prompt_variant="standard",
        traces_dir=tmp_path / "traces",
        reports_dir=tmp_path / "reports",
    )
    sc_std = EvalSuiteRunner(std_cfg).run_suite()
    assert sc_std.tasks_evaluated == 55
    assert sc_std.total_trials == 165
    assert sc_std.overall_pass_rate >= 0.95
    assert sc_std.pass_all_k_rate >= 0.90
    assert sc_std.ci_passed is True
    assert Path(sc_std.trace_file).exists()
    text_card = format_scorecard(sc_std)
    assert "PASS" in text_card

    # 2. Deliberately broken prompt variant is caught by CI (fails build!)
    bad_cfg = EvalSuiteConfig(
        run_id="ci_bad",
        trials_per_task=3,
        min_pass_rate=0.90,
        min_pass_all_k_rate=0.85,
        prompt_variant="bad",
        traces_dir=tmp_path / "traces",
        reports_dir=tmp_path / "reports",
    )
    sc_bad = EvalSuiteRunner(bad_cfg).run_suite()
    assert sc_bad.ci_passed is False
    assert sc_bad.overall_pass_rate < 0.90
    assert len(sc_bad.failed_records) >= 20

    # Verify failed trace can be opened and points directly to failing step span
    first_fail = sc_bad.failed_records[0]
    assert first_fail["failed_step"]
    trace_lines = Path(sc_bad.trace_file).read_text(encoding="utf-8").splitlines()
    matching = [json.loads(l) for l in trace_lines if json.loads(l).get("attributes", {}).get("desk.task_id") == first_fail["task_id"]]
    assert len(matching) >= 1

    # Stretch checks: online sampling + cost-vs-quality formatter
    online = score_online_trace_sample(Path(sc_std.trace_file), sample_rate=0.2)
    assert online["total_traces"] == 165
    chart = format_model_cost_quality_table(
        [
            {"model": "gpt-6.2-sol", "pass_rate": sc_std.overall_pass_rate, "pass_all_k": sc_std.pass_all_k_rate, "avg_latency_ms": sc_std.avg_latency_ms, "cost_usd": sc_std.total_cost_usd},
        ]
    )
    assert "gpt-6.2-sol" in chart


def test_error_analysis_tags_20_failed_traces_and_cli_ci_exit_code(tmp_path: Path):
    study = run_error_analysis_study(
        traces_dir=tmp_path / "traces",
        reports_dir=tmp_path / "reports",
        trials_per_task=1,
    )
    assert study["failed_traces_reviewed"] == 20
    assert study["most_common_failure_mode"] != "none"
    assert study["after_pass_rate"] > study["before_pass_rate"]
    report_txt = format_error_analysis_report(study)
    assert "Top Failure Mode" in report_txt

    # CLI CI non-zero exit verification on --variant bad (subset/full fast check)
    proc = subprocess.run(
        [sys.executable, "-m", "challenges.ch13_evals.desk", "eval", "--trials", "1", "--variant", "bad", "--min-pass-rate", "0.90"],
        capture_output=True,
        text=True,
        timeout=35,
    )
    assert proc.returncode == 1
    assert "FAIL (build blocked!)" in proc.stdout


def test_feedback_dataset_integrates_into_eval_suite(tmp_path: Path):
    from challenges.ch13_evals.dataset import (
        append_feedback_eval_case,
        build_combined_eval_dataset,
        build_eval_dataset_55,
        load_feedback_eval_cases,
    )
    from challenges.ch14_security.guardrails import redact_pii_and_secrets

    fb_path = tmp_path / "feedback_cases.jsonl"
    safe_prompt = redact_pii_and_secrets("Why did ORD-2026-1008 not ship yet? Secret sk-1234567890abcdef12345678")
    task = append_feedback_eval_case(
        {
            "task_id": "feedback_001",
            "prompt": safe_prompt,
            "rating": 1,
            "comment": "Agent promised refund policy doesn't allow",
            "tenant_id": "tenant_a",
        },
        dataset_path=fb_path,
    )
    assert task.task_id == "feedback_001"
    assert "sk-1234567890" not in task.prompt
    assert task.context_data.get("source") == "production_feedback"

    loaded = load_feedback_eval_cases(dataset_path=fb_path)
    assert len(loaded) == 1

    base = build_eval_dataset_55()
    combined = build_combined_eval_dataset(feedback_path=fb_path)
    assert len(combined) == len(base) + 1
    assert any(t.task_id == task.task_id for t in combined)

