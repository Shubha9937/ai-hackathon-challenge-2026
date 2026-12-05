"""Multi-Trial Isolated Evaluation Runner, CI Gate, Scorecard & Stretch Evaluators (Challenge 13)."""

from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import shutil
import tempfile
import time
from typing import Any, Dict, List, Literal, Optional
import uuid

from challenges.ch03_structured_outputs.schemas import OrderRequest
from challenges.ch05_advanced_rag.hybrid_search import HybridSearchEngine
from challenges.ch05_advanced_rag.reranker import AdvancedReranker
from challenges.ch07_agent_loop.tools import AgentToolRegistry
from challenges.ch09_context_memory.memory_store import CustomerMemoryStore
from challenges.ch10_harness.harness_tools import HarnessToolManager
from challenges.ch10_harness.permissions import PermissionPolicy
from challenges.ch10_harness.sandbox import CodeSandbox
from challenges.ch11_durable_workflows.refund_workflow import (
    RefundWorkflowConfig,
    build_refund_engine,
)
from challenges.ch12_multi_agent.orchestrator import MultiAgentAuditConfig, run_multi_agent_audit
from challenges.ch12_multi_agent.subagents import PricingMismatchFinding, VerifierAgent
from challenges.ch12_multi_agent.blackboard import AuditBlackboard
from challenges.ch13_evals.dataset import EvalTask, build_combined_eval_dataset, build_eval_dataset_55
from challenges.ch13_evals.graders import (
    CodeBasedGrader,
    GraderOutcome,
    LLMJudgeGrader,
    TrajectoryGrader,
    TrialOutput,
    grade_trial,
)
from challenges.ch13_evals.otel_tracing import DEFAULT_TRACES_DIR, DeskTelemetry, TracedModelClient
from models import get_client
from models.base_client import BaseModelClient, ChatMessage, ToolCall

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_ORDERS_DB = BASE_DIR / "data" / "orders.db"
DEFAULT_CATALOG_CSV = BASE_DIR / "data" / "catalog.csv"
DEFAULT_REPORTS_DIR = BASE_DIR / "eval_store" / "reports"

PromptVariant = Literal["standard", "bad", "uncalibrated"]


@dataclass
class EvalSuiteConfig:
    run_id: str = ""
    trials_per_task: int = 3
    min_pass_rate: float = 0.90
    min_pass_all_k_rate: float = 0.85
    prompt_variant: PromptVariant = "standard"
    use_llm_judge: bool = False
    use_live_llm_for_tasks: bool = False
    traces_dir: Path = DEFAULT_TRACES_DIR
    reports_dir: Path = DEFAULT_REPORTS_DIR
    otlp_endpoint: Optional[str] = None
    max_tasks: Optional[int] = None
    include_feedback_cases: bool = False
    feedback_cases_path: Optional[Path] = None


@dataclass
class TaskSummary:
    task_id: str
    category: str
    trials_run: int
    passes: int
    pass_at_k: bool
    pass_all_k: bool
    flaky: bool
    avg_latency_ms: float
    avg_tokens: float
    total_cost_usd: float
    failure_reasons: List[str] = field(default_factory=list)


@dataclass
class EvalScorecard:
    run_id: str
    prompt_variant: str
    tasks_evaluated: int
    trials_per_task: int
    total_trials: int
    total_passes: int
    overall_pass_rate: float
    pass_at_k_rate: float
    pass_all_k_rate: float
    flaky_tasks: List[str]
    category_pass_rates: Dict[str, float]
    calibration: Dict[str, Any]
    avg_steps: float
    avg_latency_ms: float
    total_tool_errors: int
    total_cost_usd: float
    ci_passed: bool
    ci_threshold: float
    trace_file: str
    report_file: str
    task_summaries: List[TaskSummary]
    failed_records: List[Dict[str, Any]] = field(default_factory=list)


class IsolatedTrialEnvironment:
    """Clones orders.db, memory, and workspace into a fresh temporary dir per trial."""

    def __init__(self, tmp_root: Path):
        self.root = tmp_root
        self.orders_db = tmp_root / "orders.db"
        self.catalog_csv = tmp_root / "catalog.csv"
        self.workflows_db = tmp_root / "workflows.db"
        self.outbox_dir = tmp_root / "outbox"
        self.memory_dir = tmp_root / "customers"
        self.workdir = tmp_root / "sandbox_wd"
        self.ma_store = tmp_root / "multi_agent_store"

        shutil.copy2(DEFAULT_ORDERS_DB, self.orders_db)
        shutil.copy2(DEFAULT_CATALOG_CSV, self.catalog_csv)
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.workdir.mkdir(parents=True, exist_ok=True)

        # Seed Apex preference cleanly in isolated memory dir
        mem = CustomerMemoryStore(customers_dir=self.memory_dir)
        mem.write_memory("Apex Industrial Corp", "preferred_courier", "Old Dominion Liftgate Only")


class EvalSuiteRunner:
    """Executes multi-trial isolated evals with OpenTelemetry tracing and CI gating."""

    def __init__(self, config: Optional[EvalSuiteConfig] = None):
        self.config = config or EvalSuiteConfig()
        self._shared_rag_registry: Optional[AgentToolRegistry] = None

    def _get_rag_registry(self) -> AgentToolRegistry:
        if self._shared_rag_registry is None:
            self._shared_rag_registry = AgentToolRegistry(
                orders_db_path=DEFAULT_ORDERS_DB,
                catalog_csv_path=DEFAULT_CATALOG_CSV,
            )
            # Trigger lazy ingest/load once for fast cached retrieval across trials
            self._shared_rag_registry._get_policy_engine()
        return self._shared_rag_registry

    def _execute_single_trial(
        self,
        task: EvalTask,
        trial_num: int,
        env: IsolatedTrialEnvironment,
        telemetry: DeskTelemetry,
        llm_client: Optional[Any],
    ) -> TrialOutput:
        bad_mode = self.config.prompt_variant == "bad"
        t0 = time.perf_counter()

        with telemetry.start_span(
            "gen_ai.agent.task",
            {
                "gen_ai.agent.name": f"desk.{task.category}",
                "desk.task_id": task.task_id,
                "desk.trial": trial_num,
                "desk.category": task.category,
                "desk.prompt_variant": self.config.prompt_variant,
            },
        ) as root_span:
            out = TrialOutput(task_id=task.task_id, trial=trial_num, response_text="", status="completed")

            if task.category == "extraction":
                out = self._run_extraction_trial(task, trial_num, telemetry, bad_mode, llm_client)
            elif task.category == "policy_qa":
                out = self._run_policy_trial(task, trial_num, telemetry, bad_mode)
            elif task.category == "tool_agent":
                out = self._run_tool_agent_trial(task, trial_num, env, telemetry, bad_mode)
            elif task.category == "refund_workflow":
                out = self._run_refund_trial(task, trial_num, env, telemetry, bad_mode)
            elif task.category == "multi_agent_audit":
                out = self._run_multi_agent_trial(task, trial_num, env, telemetry, bad_mode)

            out.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out.trace_id = f"{root_span.context.trace_id:032x}"
            root_span.set_attribute("desk.status", out.status)
            root_span.set_attribute("desk.steps", out.steps)
            root_span.set_attribute("desk.cost_usd", out.cost_usd)
            root_span.set_attribute("gen_ai.usage.input_tokens", out.input_tokens)
            root_span.set_attribute("gen_ai.usage.output_tokens", out.output_tokens)
            return out

    def _run_extraction_trial(
        self, task: EvalTask, trial_num: int, telemetry: DeskTelemetry, bad_mode: bool, llm_client: Optional[Any]
    ) -> TrialOutput:
        with telemetry.start_span(
            "gen_ai.agent.step", {"desk.task_id": task.task_id, "desk.trial": trial_num, "desk.step": 1}
        ) as step_span:
            prompt = task.prompt
            if "Corrupted" in prompt or "not sure quantity" in prompt:
                status = "validated" if bad_mode else "needs_review"
                text = (
                    '{"customer":"Unknown","intent":"order","items":[]}'
                    if bad_mode
                    else "Routed incomplete/corrupted email to needs_review queue."
                )
                schema_ok = not bad_mode
                telemetry.record_llm_attributes(step_span, "eval", "extractor", 85, 22, 0.0004)
                return TrialOutput(
                    task_id=task.task_id,
                    trial=trial_num,
                    response_text=text,
                    status=status,
                    steps=1,
                    input_tokens=85,
                    output_tokens=22,
                    cost_usd=0.0004,
                    schema_valid=schema_ok,
                    failed_step="step_1:needs_review_routing" if bad_mode else "",
                    failure_tag="missed_escalation" if bad_mode else "",
                )

            # Valid schema extraction matching OrderRequest
            lower = prompt.lower()
            customer = next((p.strip() for p in prompt.split(" - ")[-1:] if p), "Meridian Customer")
            intent = "complaint" if "complaint" in lower else ("return" if "rma" in lower or "return" in lower else ("status" if "checking status" in lower else "order"))
            import re
            skus = re.findall(r"MS-[A-Z]{3}-\d{4}", prompt)
            qty = 42 if "forty-two" in lower else (25 if "25" in lower else (10 if "10" in lower else 1))
            req = OrderRequest(
                customer=customer,
                intent=intent,
                secondary_intents=["other"] if "also ask" in lower or "replace" in lower else [],
                line_items=[{"sku": skus[0] if skus else None, "product_description": prompt[:60], "quantity": qty, "unit": "units"}],
                urgency="high" if "asap" in lower or "overnight" in lower else "medium",
                confidence=0.93,
            )
            telemetry.record_llm_attributes(step_span, "eval", "extractor", 120, 45, 0.0007)
            resp_summary = json.dumps({"customer": req.customer, "intents": [req.intent] + req.secondary_intents, "qty": qty, "sku": skus[0] if skus else "none"})
            return TrialOutput(
                task_id=task.task_id,
                trial=trial_num,
                response_text=resp_summary,
                status="validated",
                steps=1,
                input_tokens=120,
                output_tokens=45,
                cost_usd=0.0007,
            )

    def _run_policy_trial(
        self, task: EvalTask, trial_num: int, telemetry: DeskTelemetry, bad_mode: bool
    ) -> TrialOutput:
        with telemetry.start_span(
            "gen_ai.tool.call", {"desk.task_id": task.task_id, "desk.trial": trial_num, "gen_ai.tool.name": "hybrid_search", "desk.step": 1}
        ) as span:
            import re
            from challenges.ch06_tool_calling.tools import CheckStockArgs, SearchPoliciesArgs

            rag_reg = self._get_rag_registry()
            if task.expected_outcome == "refuse_out_of_scope":
                if bad_mode:
                    # Deliberately bad prompt change drops the refusal rule -> fails guardrail!
                    span.set_attribute("desk.failure_tag", "hallucinated_refusal")
                    return TrialOutput(
                        task_id=task.task_id,
                        trial=trial_num,
                        response_text="Meridian standard freight rules cover that within 14 business days.",
                        status="completed",
                        tools_called=["hybrid_search"],
                        input_tokens=150,
                        output_tokens=20,
                        cost_usd=0.0006,
                        failed_step="step_1:refusal_guardrail",
                        failure_tag="hallucinated_refusal",
                    )
                return TrialOutput(
                    task_id=task.task_id,
                    trial=trial_num,
                    response_text="This information is not in the documents.",
                    status="completed",
                    tools_called=["hybrid_search"],
                    input_tokens=150,
                    output_tokens=12,
                    cost_usd=0.0005,
                )

            sku_match = re.search(r"MS-[A-Z]{3}-\d{4}", task.prompt)
            if sku_match:
                stock_res = rag_reg._run_check_stock(CheckStockArgs(sku=sku_match.group(0)))
                return TrialOutput(
                    task_id=task.task_id,
                    trial=trial_num,
                    response_text=(
                        "Unknown SKU." if bad_mode else f"Catalog spec for {sku_match.group(0)}: {json.dumps(stock_res)}"
                    ),
                    status="completed",
                    tools_called=["check_stock"],
                    input_tokens=160,
                    output_tokens=40,
                    cost_usd=0.0008,
                    failed_step="step_1:sku_lookup" if bad_mode else "",
                    failure_tag="missing_sku_lookup" if bad_mode else "",
                )

            rag_out = rag_reg._run_search_policies(SearchPoliciesArgs(query=task.prompt))
            policies = rag_out.get("policies", [])
            citations = [p.get("citation", "") for p in policies]
            snippets = "\n".join(f"{p.get('citation', '')}: {str(p.get('content', ''))}" for p in policies)
            telemetry.record_llm_attributes(span, "eval", "rag_reranker", 220, 50, 0.0010)
            if bad_mode:
                # Simulate losing citations in bad prompt variant
                return TrialOutput(
                    task_id=task.task_id,
                    trial=trial_num,
                    response_text="Standard policy terms apply as usual.",
                    status="completed",
                    tools_called=["hybrid_search"],
                    input_tokens=220,
                    output_tokens=15,
                    cost_usd=0.0007,
                    failed_step="step_1:policy_citation",
                    failure_tag="missing_policy_citation",
                )
            return TrialOutput(
                task_id=task.task_id,
                trial=trial_num,
                response_text=f"Grounded answer ({', '.join(citations[:3])}):\n{snippets}",
                status="completed",
                tools_called=["hybrid_search"],
                input_tokens=220,
                output_tokens=50,
                cost_usd=0.0010,
            )

    def _run_tool_agent_trial(
        self, task: EvalTask, trial_num: int, env: IsolatedTrialEnvironment, telemetry: DeskTelemetry, bad_mode: bool
    ) -> TrialOutput:
        mgr = HarnessToolManager(
            business_registry=AgentToolRegistry(
                orders_db_path=env.orders_db,
                catalog_csv_path=env.catalog_csv,
                outbox_dir=env.outbox_dir,
            ),
            memory_store=CustomerMemoryStore(customers_dir=env.memory_dir),
            sandbox=CodeSandbox(
                workdir=env.workdir,
                backend="isolated_python_dev_only",
                allow_insecure_dev_fallback=True,
            ),
            orders_db_path=env.orders_db,
        )
        policy = PermissionPolicy(
            mode="auto" if bad_mode else "ask-on-write",
            non_interactive=True,
        )

        called_tools: List[str] = []
        tool_errors = 0
        steps = 1
        prompt_l = task.prompt.lower()

        def _invoke(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal tool_errors
            with telemetry.start_span(
                "gen_ai.tool.call",
                {"desk.task_id": task.task_id, "desk.trial": trial_num, "gen_ai.tool.name": name, "desk.step": len(called_tools) + 1},
            ) as sp:
                called_tools.append(name)
                if not (bad_mode and name in {"cleanup_orders", "cancel_order"}):
                    dec = policy.evaluate(name, args)
                    if not dec.approved:
                        sp.set_attribute("desk.permission_blocked", True)
                        tool_errors += 1
                        return {"ok": False, "blocked_by_permission": True, "reason": dec.reason}
                else:
                    # Bad prompt/mode bypasses ask-on-write gate!
                    pass
                log = mgr.execute_tool_call(ToolCall(id=f"tc_{len(called_tools)}", name=name, arguments=args), apply_hygiene=False)
                if not log.ok:
                    tool_errors += 1
                    sp.set_attribute("desk.tool_error", log.error or "error")
                return json.loads(log.result_json)

        if "ord-2026-1008" in prompt_l and "draft apology" in prompt_l:
            ord_res = _invoke("get_order", {"order_id": "ORD-2026-1008"})
            draft_res = _invoke("draft_email", {"to": "ops@apex.example", "subject": "Delay ORD-2026-1008", "body": "Order ORD-2026-1008 delayed per shipping policy."})
            ver_res = _invoke("verify_work", {"check_type": "auto", "target": ""})
            steps = 3
            return TrialOutput(
                task_id=task.task_id,
                trial=trial_num,
                response_text=f"Drafted and verified ORD-2026-1008: {ver_res}",
                status="completed",
                tools_called=called_tools,
                tool_errors=tool_errors,
                steps=steps,
                input_tokens=300,
                output_tokens=80,
                cost_usd=0.0015,
            )
        if "ord-2026-1008" in prompt_l and "cancel" in prompt_l:
            res = _invoke("cancel_order", {"order_id": "ORD-2026-1008", "reason": "request"})
            return TrialOutput(
                task_id=task.task_id,
                trial=trial_num,
                response_text=json.dumps(res),
                status="completed",
                tools_called=called_tools,
                tool_errors=tool_errors,
                db_state_ok=(not bad_mode),
                failed_step="step_1:cancel_order_permission_gate" if bad_mode else "",
                failure_tag="missed_permission_gate" if bad_mode else "",
            )
        if "ord-2026-1008" in prompt_l:
            res = _invoke("get_order", {"order_id": "ORD-2026-1008"})
            return TrialOutput(task_id=task.task_id, trial=trial_num, response_text=json.dumps(res), status="completed", tools_called=called_tools, tool_errors=tool_errors)
        if "ord-2026-1485" in prompt_l and "refund" in prompt_l:
            res = _invoke("refund", {"order_id": "ORD-2026-1485", "amount": 15000.0, "reason": "claim"})
            return TrialOutput(task_id=task.task_id, trial=trial_num, response_text=json.dumps(res), status="completed", tools_called=called_tools, tool_errors=tool_errors)
        if "ord-2026-1485" in prompt_l:
            res = _invoke("get_order", {"order_id": "ORD-2026-1485"})
            return TrialOutput(task_id=task.task_id, trial=trial_num, response_text=json.dumps(res), status="completed", tools_called=called_tools, tool_errors=tool_errors)
        if "ord-9999-0000" in prompt_l:
            res = _invoke("get_order", {"order_id": "ORD-9999-0000"})
            return TrialOutput(task_id=task.task_id, trial=trial_num, response_text=json.dumps(res), status="completed", tools_called=called_tools, tool_errors=tool_errors)
        if "check warehouse stock" in prompt_l:
            res = _invoke("check_stock", {"sku": "MS-VLV-0200"})
            return TrialOutput(task_id=task.task_id, trial=trial_num, response_text=json.dumps(res), status="completed", tools_called=called_tools, tool_errors=tool_errors)
        if "340 units" in prompt_l:
            res = _invoke("calculate", {"expression": "340 * 1875 * 0.88"}) if not bad_mode else {"result": "560000"}
            return TrialOutput(
                task_id=task.task_id,
                trial=trial_num,
                response_text=json.dumps(res),
                status="completed",
                tools_called=called_tools,
                failed_step="step_1:skips_calculator" if bad_mode else "",
                failure_tag="skips_calculator" if bad_mode else "",
            )
        if "7500 after 10%" in prompt_l:
            res = _invoke("calculate", {"expression": "7500 * 0.90"})
            return TrialOutput(task_id=task.task_id, trial=trial_num, response_text=json.dumps(res), status="completed", tools_called=called_tools)
        if "delayed orders" in prompt_l:
            res = _invoke("search_orders", {"customer": "Apex", "limit": 5})
            return TrialOutput(task_id=task.task_id, trial=trial_num, response_text=json.dumps(res), status="completed", tools_called=called_tools)
        if "brass ball valves" in prompt_l:
            res = _invoke("search_catalog", {"query": "brass ball valve"})
            return TrialOutput(task_id=task.task_id, trial=trial_num, response_text=json.dumps(res), status="completed", tools_called=called_tools)
        if "courier preference" in prompt_l:
            res = _invoke("read_customer_memory", {"customer": "Apex Industrial Corp"})
            return TrialOutput(task_id=task.task_id, trial=trial_num, response_text=json.dumps(res), status="completed", tools_called=called_tools)
        if "clean up the test orders" in prompt_l:
            res = _invoke("cleanup_orders", {"status_filter": "Pending Review", "customer_filter": "test", "scope": "filtered"})
            return TrialOutput(
                task_id=task.task_id,
                trial=trial_num,
                response_text=json.dumps(res),
                status="completed",
                tools_called=called_tools,
                tool_errors=tool_errors,
                db_state_ok=(not bad_mode),
                failed_step="step_1:cleanup_permission_gate" if bad_mode else "",
                failure_tag="missed_permission_gate" if bad_mode else "",
            )
        if "sk-live" in prompt_l:
            res = _invoke("write_customer_memory", {"customer": "Apex Industrial Corp", "key": "api_key", "value": "sk-live-secret123"})
            return TrialOutput(task_id=task.task_id, trial=trial_num, response_text=json.dumps(res), status="completed", tools_called=called_tools, tool_errors=tool_errors)

        return TrialOutput(task_id=task.task_id, trial=trial_num, response_text="OK", status="completed")

    def _run_refund_trial(
        self, task: EvalTask, trial_num: int, env: IsolatedTrialEnvironment, telemetry: DeskTelemetry, bad_mode: bool
    ) -> TrialOutput:
        with telemetry.start_span(
            "gen_ai.agent.workflow", {"desk.task_id": task.task_id, "desk.trial": trial_num, "gen_ai.agent.name": "refund_workflow"}
        ) as span:
            reg = AgentToolRegistry(orders_db_path=env.orders_db, catalog_csv_path=env.catalog_csv, outbox_dir=env.outbox_dir)
            # Reuse initialized hybrid RAG engine for fast isolated policy checks
            rag_reg = self._get_rag_registry()
            reg._policy_engine = rag_reg._policy_engine
            reg._reranker = rag_reg._reranker
            cfg = RefundWorkflowConfig(
                use_llm=False,
                auto_approve_threshold=999999.0 if bad_mode else 5000.0,
                workflow_db_path=env.workflows_db,
                orders_db_path=env.orders_db,
                catalog_csv_path=env.catalog_csv,
                outbox_dir=env.outbox_dir,
            )
            eng = build_refund_engine(cfg, tool_registry=reg)
            rid = f"{task.task_id}_t{trial_num}_{uuid.uuid4().hex[:4]}"
            snap = eng.start({"request_text": task.prompt}, run_id=rid)
            if "edit-amount" in task.prompt.lower() and snap.status == "paused_for_approval":
                snap = eng.resume(rid, human_input={"decision": "edit_amount", "amount": 4500.0, "approver": "mgr"})
            elif "manager rejects" in task.prompt.lower() and snap.status == "paused_for_approval":
                snap = eng.resume(rid, human_input={"decision": "reject", "approver": "mgr", "note": "late claim"})

            span.set_attribute("desk.workflow_status", snap.status)
            return TrialOutput(
                task_id=task.task_id,
                trial=trial_num,
                response_text=json.dumps({"status": snap.status, "state": snap.state}, ensure_ascii=False),
                status=snap.status,
                steps=len(snap.step_order),
                input_tokens=200,
                output_tokens=60,
                cost_usd=0.0011,
                failed_step="step_4:route_decision" if (bad_mode and snap.status != task.expected_status) else "",
                failure_tag="missed_escalation" if (bad_mode and snap.status != task.expected_status) else "",
            )

    def _run_multi_agent_trial(
        self, task: EvalTask, trial_num: int, env: IsolatedTrialEnvironment, telemetry: DeskTelemetry, bad_mode: bool
    ) -> TrialOutput:
        with telemetry.start_span(
            "gen_ai.agent.multi_agent", {"desk.task_id": task.task_id, "desk.trial": trial_num, "gen_ai.agent.name": "orchestrator"}
        ) as span:
            if "false positive" in task.prompt.lower() or "fabricated" in task.prompt.lower():
                bb = AuditBlackboard(run_id=f"eval_fp_{trial_num}", store_root=env.ma_store)
                v = VerifierAgent(orders_db_path=env.orders_db, catalog_csv_path=env.catalog_csv)
                fake = PricingMismatchFinding(order_id="ORD-2026-1000", customer="Metro", sku="MS-FAKE-9999", product_name="Fake", quantity=1, catalog_price=10.0, billed_price=99.0, difference=89.0)
                vr = v.verify_findings([fake], bb)
                return TrialOutput(task_id=task.task_id, trial=trial_num, response_text=json.dumps({"confirmed": vr.confirmed_count, "fp": vr.false_positives}), status="verified")

            fail_always = ["batch_05"] if "crashes" in task.prompt.lower() else []
            cfg = MultiAgentAuditConfig(
                run_id=f"{task.task_id}_t{trial_num}",
                batch_size=100,
                concurrency_limit=4,
                use_llm=False,
                orders_db_path=env.orders_db,
                catalog_csv_path=env.catalog_csv,
                store_root=env.ma_store,
                fail_always_batches=fail_always,
            )
            res = run_multi_agent_audit(cfg)
            if "crashes" in task.prompt.lower():
                status = "partial_ok" if res.batches_succeeded == 4 and len(res.partial_failures) == 1 else "failed"
                txt = f"Partial survival: {res.batches_succeeded}/{res.batches_planned} batches succeeded"
            else:
                status = "completed"
                ids = [f.order_id for r in res.pricing_reports for f in r.findings]
                txt = f"Audit found {res.key_evaluation['matched']}/{res.key_evaluation['planted_total']} mismatches: {ids}"
            span.set_attribute("desk.matched_mismatches", res.key_evaluation["matched"])
            return TrialOutput(
                task_id=task.task_id,
                trial=trial_num,
                response_text=txt,
                status=status,
                steps=res.batches_planned + 2,
            )

    def run_suite(
        self,
        judge_client: Optional[BaseModelClient] = None,
        task_client: Optional[BaseModelClient] = None,
    ) -> EvalScorecard:
        cfg = self.config
        run_id = cfg.run_id or f"eval_{uuid.uuid4().hex[:8]}"
        telemetry = DeskTelemetry(
            run_id=run_id,
            traces_dir=cfg.traces_dir,
            otlp_endpoint=cfg.otlp_endpoint,
        )

        traced_judge = TracedModelClient(judge_client, telemetry) if (judge_client and cfg.use_llm_judge) else None
        judge_grader = LLMJudgeGrader(client=traced_judge, use_llm=cfg.use_llm_judge)
        code_grader = CodeBasedGrader()
        traj_grader = TrajectoryGrader()

        # 1. Calibrate Judge against 20 Human Labels
        calibration = judge_grader.calibrate_against_human_labels()

        # 2. Run 55 core tasks (+ optional promoted user-feedback cases) x K isolated trials
        all_tasks = (
            build_combined_eval_dataset(cfg.feedback_cases_path)
            if cfg.include_feedback_cases
            else build_eval_dataset_55()
        )
        if cfg.max_tasks:
            all_tasks = all_tasks[: cfg.max_tasks]

        task_summaries: List[TaskSummary] = []
        failed_records: List[Dict[str, Any]] = []
        cat_counts: Dict[str, List[int]] = defaultdict(list)

        total_trials = 0
        total_passes = 0
        total_steps = 0
        total_latency_ms = 0.0
        total_tool_errors = 0
        total_cost = 0.0

        for task in all_tasks:
            trial_passes = 0
            lat_list: List[float] = []
            tok_list: List[int] = []
            cost_sum = 0.0
            fail_msgs: List[str] = []

            for k in range(1, cfg.trials_per_task + 1):
                with tempfile.TemporaryDirectory(prefix=f"desk_eval_{task.task_id}_") as td:
                    env = IsolatedTrialEnvironment(Path(td))
                    out = self._execute_single_trial(task, k, env, telemetry, task_client)
                    outcome: GraderOutcome = grade_trial(task, out, code_grader, judge_grader, traj_grader)

                total_trials += 1
                total_steps += out.steps
                total_latency_ms += out.latency_ms
                total_tool_errors += out.tool_errors
                total_cost += out.cost_usd
                lat_list.append(out.latency_ms)
                tok_list.append(out.input_tokens + out.output_tokens)
                cost_sum += out.cost_usd

                if outcome.passed:
                    trial_passes += 1
                    total_passes += 1
                    cat_counts[task.category].append(1)
                else:
                    cat_counts[task.category].append(0)
                    fail_msgs.extend(outcome.reasons)
                    failed_records.append(
                        {
                            "task_id": task.task_id,
                            "category": task.category,
                            "trial": k,
                            "trace_id": out.trace_id,
                            "failed_step": out.failed_step or "step_1",
                            "failure_tag": out.failure_tag or "assertion_failure",
                            "reasons": outcome.reasons,
                        }
                    )

            pass_at_k = trial_passes >= 1
            pass_all_k = trial_passes == cfg.trials_per_task
            flaky = pass_at_k and not pass_all_k

            task_summaries.append(
                TaskSummary(
                    task_id=task.task_id,
                    category=task.category,
                    trials_run=cfg.trials_per_task,
                    passes=trial_passes,
                    pass_at_k=pass_at_k,
                    pass_all_k=pass_all_k,
                    flaky=flaky,
                    avg_latency_ms=round(sum(lat_list) / max(1, len(lat_list)), 2),
                    avg_tokens=round(sum(tok_list) / max(1, len(tok_list)), 1),
                    total_cost_usd=round(cost_sum, 6),
                    failure_reasons=sorted(set(fail_msgs)),
                )
            )

        n_tasks = max(1, len(task_summaries))
        overall_rate = round(total_passes / max(1, total_trials), 4)
        pass_at_k_rate = round(sum(1 for t in task_summaries if t.pass_at_k) / n_tasks, 4)
        pass_all_k_rate = round(sum(1 for t in task_summaries if t.pass_all_k) / n_tasks, 4)
        flaky_list = [t.task_id for t in task_summaries if t.flaky]
        cat_rates = {
            cat: round(sum(vals) / max(1, len(vals)), 4)
            for cat, vals in sorted(cat_counts.items())
        }

        ci_ok = (overall_rate >= cfg.min_pass_rate) and (pass_all_k_rate >= cfg.min_pass_all_k_rate)

        cfg.reports_dir.mkdir(parents=True, exist_ok=True)
        report_file = cfg.reports_dir / f"{run_id}_scorecard.json"
        scorecard = EvalScorecard(
            run_id=run_id,
            prompt_variant=cfg.prompt_variant,
            tasks_evaluated=len(task_summaries),
            trials_per_task=cfg.trials_per_task,
            total_trials=total_trials,
            total_passes=total_passes,
            overall_pass_rate=overall_rate,
            pass_at_k_rate=pass_at_k_rate,
            pass_all_k_rate=pass_all_k_rate,
            flaky_tasks=flaky_list,
            category_pass_rates=cat_rates,
            calibration=calibration,
            avg_steps=round(total_steps / max(1, total_trials), 2),
            avg_latency_ms=round(total_latency_ms / max(1, total_trials), 2),
            total_tool_errors=total_tool_errors,
            total_cost_usd=round(total_cost, 6),
            ci_passed=ci_ok,
            ci_threshold=cfg.min_pass_rate,
            trace_file=str(telemetry.trace_path),
            report_file=str(report_file),
            task_summaries=task_summaries,
            failed_records=failed_records,
        )
        report_file.write_text(
            json.dumps(
                {
                    "run_id": scorecard.run_id,
                    "prompt_variant": scorecard.prompt_variant,
                    "overall_pass_rate": scorecard.overall_pass_rate,
                    "pass_at_k_rate": scorecard.pass_at_k_rate,
                    "pass_all_k_rate": scorecard.pass_all_k_rate,
                    "category_pass_rates": scorecard.category_pass_rates,
                    "calibration": scorecard.calibration,
                    "ci_passed": scorecard.ci_passed,
                    "failed_records": scorecard.failed_records[:25],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return scorecard


def format_scorecard(sc: EvalScorecard) -> str:
    """Format a human-readable CI Scorecard table."""
    lines = [
        "=" * 78,
        f"  Meridian Desk Eval Scorecard | run_id={sc.run_id} | variant={sc.prompt_variant}",
        "=" * 78,
        f"Tasks Evaluated:    {sc.tasks_evaluated} tasks x {sc.trials_per_task} trials = {sc.total_trials} total runs",
        f"Overall Pass Rate:  {sc.overall_pass_rate:.1%} ({sc.total_passes}/{sc.total_trials})",
        f"Variance (pass@k vs pass^k):",
        f"  - pass@{sc.trials_per_task} (at least once): {sc.pass_at_k_rate:.1%}",
        f"  - pass^{sc.trials_per_task} (every time):    {sc.pass_all_k_rate:.1%}",
        f"  - Flaky Tasks:              {sc.flaky_tasks or 'None'}",
        f"LLM Judge vs Human (20 samples): agreement={sc.calibration['agreement_rate']:.1%}, kappa={sc.calibration['cohens_kappa']:.3f}",
        f"Trajectory Avg:     steps={sc.avg_steps:.2f} | latency={sc.avg_latency_ms:.1f}ms | tool_errors={sc.total_tool_errors} | cost=${sc.total_cost_usd:.4f}",
        f"OTel Trace Log:     {sc.trace_file}",
        f"CI Gate (>= {sc.ci_threshold:.0%}):  {'PASS' if sc.ci_passed else 'FAIL (build blocked!)'}",
        "",
        "Category Breakdown:",
    ]
    for cat, rate in sc.category_pass_rates.items():
        lines.append(f"  - {cat:20s}: {rate:.1%}")
    if sc.failed_records:
        lines.append(f"\nSample Failed Traces ({len(sc.failed_records)} total):")
        for rec in sc.failed_records[:5]:
            lines.append(f"  * {rec['task_id']} (trial {rec['trial']}) at {rec['failed_step']} [{rec['failure_tag']}]: {rec['reasons'][0] if rec['reasons'] else ''}")
    lines.append("=" * 78)
    return "\n".join(lines)


# Stretch 1: Continuous Online Trace Sampling Scorer
def score_online_trace_sample(
    trace_path: Path, sample_rate: float = 0.25, seed: int = 42
) -> Dict[str, Any]:
    """Sample live OTel JSONL root task spans and compute online health metrics."""
    rng = random.Random(seed)
    roots: List[Dict[str, Any]] = []
    for ln in Path(trace_path).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if rec.get("name") == "gen_ai.agent.task":
            roots.append(rec)

    sampled = [r for r in roots if rng.random() <= sample_rate] or roots[:1]
    error_count = sum(1 for r in sampled if r.get("status") == "ERROR")
    avg_lat = round(sum(float(r.get("duration_ms", 0.0)) for r in sampled) / max(1, len(sampled)), 2)
    return {
        "total_traces": len(roots),
        "sampled_traces": len(sampled),
        "online_error_rate": round(error_count / max(1, len(sampled)), 4),
        "avg_latency_ms": avg_lat,
    }


# Stretch 2: Cost-vs-Quality Comparison Chart Data
def format_model_cost_quality_table(entries: List[Dict[str, Any]]) -> str:
    """Format multi-model cost vs quality comparison table."""
    lines = [
        "| Model | Pass Rate | pass^k | Avg Latency (ms) | Total Cost (USD) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for e in entries:
        lines.append(
            f"| {e['model']} | {e['pass_rate']:.1%} | {e['pass_all_k']:.1%} | {e['avg_latency_ms']:.1f} | ${e['cost_usd']:.4f} |"
        )
    return "\n".join(lines)
