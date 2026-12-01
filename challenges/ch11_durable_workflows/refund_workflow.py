"""Deterministic Refund Workflow with Human-in-the-Loop & All 4 Agent Patterns for Challenge 11.

Workflow Graph (fixed step order):
  START
    -> classify_request          (Pattern 1: Prompt Chaining - Stage 1)
    -> fetch_order               (Pattern 1: Prompt Chaining - Stage 2 + Per-Step Retry)
    -> parallel_checks           (Pattern 2: Parallelisation - Fraud Check || Policy RAG Check)
    -> compute_amount            (Deterministic Policy Math via Safe AST Calculator)
    -> [Pattern 3: Routing]
         ├── route == "reject"         -> reject_refund  -> notify_customer -> END
         ├── route == "auto_approve"   -> execute_refund -> notify_customer -> END
         └── route == "human_approval" -> await_human_approval (DURABLE INTERRUPT)
                                              ├── approve / edit_amount -> execute_refund -> notify_customer -> END
                                              └── reject                -> reject_refund  -> notify_customer -> END

  notify_customer implements Pattern 4: Evaluator-Optimiser (draft -> critique -> revise, max 2 rounds).
  execute_refund and notify_customer are strictly protected by SQLite idempotency keys.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from challenges.ch03_structured_outputs.extractor import clean_json_text
from challenges.ch06_tool_calling.calculator import safe_evaluate
from challenges.ch07_agent_loop.tools import AgentToolRegistry
from challenges.ch11_durable_workflows.engine import (
    DEFAULT_WORKFLOW_DB,
    END,
    DurableWorkflowEngine,
    InterruptRequest,
    StepContext,
    StepOutcome,
    TransientStepError,
)
from models import get_client
from models.base_client import BaseModelClient, ChatMessage

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_ORDERS_DB = BASE_DIR / "data" / "orders.db"
DEFAULT_CATALOG_CSV = BASE_DIR / "data" / "catalog.csv"
DEFAULT_OUTBOX_DIR = BASE_DIR / "outbox"
ORDER_ID_RE = re.compile(r"\b(?:ORD-\d{4}-\d{3,6}|MS-\d{3,6})\b", re.IGNORECASE)
AMOUNT_RE = re.compile(r"(?:₹|\$|INR|USD)?\s*(\d[\d,]*(?:\.\d{1,2})?)", re.IGNORECASE)


class RefundClassification(BaseModel):
    order_id: str = Field(..., description="Extracted order ID, e.g., ORD-2026-1485.")
    reason_category: str = Field(
        default="unopened_return",
        description="One of: damaged, wrong_item, unopened_return, hazmat, delay, out_of_window, invalid.",
    )
    requested_amount: Optional[float] = Field(
        default=None, description="Explicit numeric refund requested, if specified."
    )
    claim_summary: str = Field(..., description="Concise summary of the customer's refund claim.")
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


@dataclass
class RefundWorkflowConfig:
    """Configuration for the durable refund workflow."""

    auto_approve_threshold: float = 5000.0
    max_eval_rounds: int = 2
    reference_date: str = "2026-11-10"
    return_window_days: int = 45
    use_llm: bool = True
    workflow_db_path: Path = DEFAULT_WORKFLOW_DB
    orders_db_path: Path = DEFAULT_ORDERS_DB
    catalog_csv_path: Path = DEFAULT_CATALOG_CSV
    outbox_dir: Path = DEFAULT_OUTBOX_DIR
    max_retries: int = 3
    backoff_base_seconds: float = 0.05


def _heuristic_classify(request_text: str) -> RefundClassification:
    """Fast deterministic classifier used offline or as structured LLM fallback."""
    match_oid = ORDER_ID_RE.search(request_text)
    order_id = match_oid.group(0).upper() if match_oid else "UNKNOWN"
    lower = request_text.lower()

    if any(w in lower for w in ("hazmat", "chemical", "acid", "solvent", "corrosive")):
        cat = "hazmat"
    elif any(w in lower for w in ("damaged", "broken", "cracked", "leaking", "defective", "dented")):
        cat = "damaged"
    elif any(w in lower for w in ("wrong item", "wrong sku", "incorrect item")):
        cat = "wrong_item"
    elif any(w in lower for w in ("delay", "late", "overdue")):
        cat = "delay"
    else:
        cat = "unopened_return"

    req_amt = None
    amt_match = re.search(
        r"(?:refund|amount|claim|for|of)\s*(?:₹|\$|INR|USD)?\s*(\d[\d,]*(?:\.\d{1,2})?)",
        request_text,
        re.IGNORECASE,
    )
    if amt_match:
        try:
            req_amt = float(amt_match.group(1).replace(",", ""))
        except ValueError:
            req_amt = None

    return RefundClassification(
        order_id=order_id,
        reason_category=cat,
        requested_amount=req_amt,
        claim_summary=request_text.strip()[:220],
        confidence=0.92 if order_id != "UNKNOWN" else 0.4,
    )


def _init_refund_ledger_table(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS refund_ledger (
                idempotency_key TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                customer TEXT NOT NULL,
                amount REAL NOT NULL,
                original_amount REAL NOT NULL,
                decision_mode TEXT NOT NULL,
                approver TEXT NOT NULL,
                note TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def _count_existing_refunds_for_order(db_path: Path, order_id: str, exclude_run_id: str) -> int:
    if not db_path.exists():
        return 0
    conn = sqlite3.connect(db_path, timeout=30.0)
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM refund_ledger WHERE UPPER(order_id) = UPPER(?) AND run_id != ?",
            (order_id, exclude_run_id),
        ).fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def build_refund_engine(
    config: Optional[RefundWorkflowConfig] = None,
    client: Optional[BaseModelClient] = None,
    provider: Optional[str] = None,
    tool_registry: Optional[AgentToolRegistry] = None,
    transient_failures: Optional[Dict[str, int]] = None,
) -> DurableWorkflowEngine:
    """Construct the durable checkpointed Refund Workflow graph."""
    cfg = config or RefundWorkflowConfig()
    _init_refund_ledger_table(cfg.workflow_db_path)
    cfg.outbox_dir.mkdir(parents=True, exist_ok=True)

    active_registry = tool_registry or AgentToolRegistry(
        orders_db_path=cfg.orders_db_path,
        catalog_csv_path=cfg.catalog_csv_path,
        outbox_dir=cfg.outbox_dir,
        reference_date=cfg.reference_date,
    )

    active_client: Optional[BaseModelClient] = client
    if active_client is None and cfg.use_llm:
        active_client = get_client(provider=provider)

    fault_budget: Dict[str, int] = dict(transient_failures or {})

    def _maybe_inject_transient_fault(step_name: str) -> None:
        rem = fault_budget.get(step_name, 0)
        if rem > 0:
            fault_budget[step_name] = rem - 1
            raise TransientStepError(f"Simulated transient glitch in step '{step_name}'")

    # -------------------------------------------------------------------------
    # Step 1: Classify Request (Prompt Chaining Stage 1)
    # -------------------------------------------------------------------------
    def classify_request(state: Dict[str, Any], ctx: StepContext) -> StepOutcome:
        _maybe_inject_transient_fault("classify_request")
        req_text = state["request_text"]

        if active_client is not None:
            sys_prompt = state.get("prompt_overrides", {}).get(
                "classify_request",
                (
                    "Classify this B2B customer refund request for Meridian Supply Co. strictly as JSON "
                    "matching keys: order_id, reason_category (one of damaged, wrong_item, unopened_return, "
                    "hazmat, delay, out_of_window, invalid), requested_amount (float or null), "
                    "claim_summary (string), confidence (0-1 float)."
                ),
            )
            resp = active_client.generate(
                [ChatMessage(role="user", content=req_text)],
                system=sys_prompt,
                max_tokens=300,
            )
            cleaned = clean_json_text(resp.content)
            try:
                parsed = RefundClassification.model_validate_json(cleaned)
            except Exception:
                parsed = _heuristic_classify(req_text)
            ctx.record_event("llm_classify", detail={"order_id": parsed.order_id, "category": parsed.reason_category})
        else:
            parsed = _heuristic_classify(req_text)
            ctx.record_event("deterministic_classify", detail={"order_id": parsed.order_id, "category": parsed.reason_category})

        state["classification"] = parsed.model_dump()
        state["order_id"] = parsed.order_id
        return StepOutcome(state=state)

    # -------------------------------------------------------------------------
    # Step 2: Fetch Order (Prompt Chaining Stage 2 + Per-Step Retry)
    # -------------------------------------------------------------------------
    def fetch_order(state: Dict[str, Any], ctx: StepContext) -> StepOutcome:
        _maybe_inject_transient_fault("fetch_order")
        oid = state.get("order_id", "UNKNOWN")
        if not oid or oid == "UNKNOWN":
            state["order_found"] = False
            state["order"] = None
            return StepOutcome(state=state)

        from challenges.ch06_tool_calling.tools import GetOrderArgs

        order_data = active_registry._run_get_order(GetOrderArgs(order_id=oid))
        if not order_data.get("ok"):
            state["order_found"] = False
            state["order"] = None
            state["fetch_error"] = order_data.get("error", "Order not found")
        else:
            state["order_found"] = True
            state["order"] = order_data
        return StepOutcome(state=state)

    # -------------------------------------------------------------------------
    # Step 3: Parallelisation (Fraud Check || Policy RAG Check)
    # -------------------------------------------------------------------------
    def parallel_checks(state: Dict[str, Any], ctx: StepContext) -> StepOutcome:
        _maybe_inject_transient_fault("parallel_checks")
        classification = state["classification"]
        order = state.get("order") or {}
        oid = state.get("order_id", "UNKNOWN")
        category = classification.get("reason_category", "unopened_return")

        def run_fraud_check() -> Dict[str, Any]:
            flags: List[str] = []
            if not state.get("order_found"):
                flags.append("Order ID does not exist in orders.db")
            elif order.get("status") == "Cancelled":
                flags.append("Order is already Cancelled; duplicate/invalid refund claim")

            prior_refunds = _count_existing_refunds_for_order(cfg.workflow_db_path, oid, ctx.run_id)
            if prior_refunds > 0:
                flags.append(f"Order already has {prior_refunds} prior executed refund(s) in ledger")

            req_amt = classification.get("requested_amount")
            order_total = float(order.get("total_amount", 0.0) or 0.0)
            if req_amt is not None and order_total > 0 and req_amt > order_total * 1.05:
                flags.append(f"Requested refund {req_amt:.2f} exceeds order total {order_total:.2f}")

            return {
                "fraud_flagged": len(flags) > 0,
                "flags": flags,
                "risk_level": "high" if flags else "low",
            }

        def run_policy_check() -> Dict[str, Any]:
            from challenges.ch06_tool_calling.tools import SearchPoliciesArgs

            query = f"return window restocking fee damaged goods hazmat refund policy {category}"
            rag_res = active_registry._run_search_policies(SearchPoliciesArgs(query=query))
            hits = rag_res.get("results", []) if isinstance(rag_res, dict) else []
            citations = [h.get("citation", "") for h in hits[:3] if h.get("citation")]
            top_text = " ".join(h.get("content", "") for h in hits[:3]).lower()

            # Policy rules aligned with Meridian Supply Co. 2025 governing docs
            eligible = True
            deny_reason = ""
            restocking_pct = 10.0

            if not state.get("order_found"):
                eligible = False
                deny_reason = "Order ID not found in Meridian records."
            elif order.get("status") == "Cancelled":
                eligible = False
                deny_reason = "Cancelled orders are ineligible for return refunds."
            elif category == "hazmat" or any(
                "hazmat" in str(it.get("product_name", "")).lower()
                or "chemical" in str(it.get("product_name", "")).lower()
                or str(it.get("sku", "")).startswith("MS-CHM")
                for it in order.get("line_items", [])
            ):
                eligible = False
                deny_reason = "Chemical/Hazardous Materials are strictly non-returnable once dispatched (returns_policy_2025.md)."
            elif category in {"damaged", "wrong_item"}:
                restocking_pct = 0.0
            else:
                # Standard unopened return checks 45-day window + line-item category restocking %
                order_date_str = order.get("order_date", "")
                if order_date_str:
                    ref_dt = datetime.fromisoformat(cfg.reference_date)
                    ord_dt = datetime.fromisoformat(order_date_str)
                    age_days = (ref_dt - ord_dt).days
                    if age_days > cfg.return_window_days:
                        eligible = False
                        deny_reason = (
                            f"Order is {age_days} days old, exceeding the 45-day return window in returns_policy_2025.md."
                        )
                items_text = " ".join(str(it.get("product_name", "")).lower() for it in order.get("line_items", []))
                if "pump" in items_text or "motor" in items_text:
                    restocking_pct = 12.0
                elif "safety" in items_text or "ppe" in items_text or "helmet" in items_text or "glove" in items_text:
                    restocking_pct = 0.0
                elif "fastener" in items_text or "bolt" in items_text:
                    restocking_pct = 5.0
                else:
                    restocking_pct = 10.0

            return {
                "eligible": eligible,
                "deny_reason": deny_reason,
                "restocking_fee_pct": restocking_pct,
                "citations": citations or ["[returns_policy_2025.md]"],
                "policy_excerpt_matched": bool(top_text),
            }

        parallel_out = ctx.run_parallel(
            {
                "fraud_check": run_fraud_check,
                "policy_check": run_policy_check,
            }
        )
        state["fraud_check"] = parallel_out["fraud_check"]
        state["policy_check"] = parallel_out["policy_check"]
        return StepOutcome(state=state)

    # -------------------------------------------------------------------------
    # Step 4: Compute Amount & Route (Deterministic AST Calculator + Router)
    # -------------------------------------------------------------------------
    def compute_amount(state: Dict[str, Any], ctx: StepContext) -> StepOutcome:
        _maybe_inject_transient_fault("compute_amount")
        fraud = state["fraud_check"]
        policy = state["policy_check"]
        order = state.get("order") or {}
        classification = state["classification"]

        if fraud.get("fraud_flagged") or not policy.get("eligible"):
            reasons = list(fraud.get("flags", []))
            if policy.get("deny_reason"):
                reasons.append(policy["deny_reason"])
            state["eligible"] = False
            state["computed_amount"] = 0.0
            state["approved_amount"] = 0.0
            state["reject_reason"] = "; ".join(reasons)
            state["route"] = "reject"
            return StepOutcome(state=state)

        order_total = float(order.get("total_amount", 0.0) or 0.0)
        req_amt = classification.get("requested_amount")
        base_amt = min(float(req_amt), order_total) if req_amt and req_amt > 0 else order_total
        fee_pct = float(policy.get("restocking_fee_pct", 10.0))

        # Exact math via AST calculator
        net_val = float(safe_evaluate(f"{base_amt} * (1 - {fee_pct} / 100.0)"))
        net_val = round(net_val, 2)

        state["eligible"] = True
        state["base_amount"] = round(base_amt, 2)
        state["restocking_fee_pct"] = fee_pct
        state["computed_amount"] = net_val
        state["approved_amount"] = net_val

        if net_val <= cfg.auto_approve_threshold:
            state["route"] = "auto_approve"
            state["approver"] = "AUTO_POLICY"
            state["decision_mode"] = "auto_approve"
        else:
            state["route"] = "human_approval"

        ctx.record_event(
            "route_computed",
            detail={
                "route": state["route"],
                "computed_amount": net_val,
                "threshold": cfg.auto_approve_threshold,
            },
        )
        return StepOutcome(state=state)

    def _route_after_compute(state: Dict[str, Any]) -> str:
        route = state.get("route")
        if route == "reject":
            return "reject_refund"
        if route == "auto_approve":
            return "execute_refund"
        return "await_human_approval"

    # -------------------------------------------------------------------------
    # Step 5: Human Approval Durable Interrupt
    # -------------------------------------------------------------------------
    def await_human_approval(state: Dict[str, Any], ctx: StepContext) -> StepOutcome:
        decision_info = state.get("human_decision")
        if not decision_info:
            order = state.get("order") or {}
            return StepOutcome(
                state=state,
                interrupt=InterruptRequest(
                    reason=(
                        f"Refund amount {state['computed_amount']:.2f} exceeds auto-approve threshold "
                        f"{cfg.auto_approve_threshold:.2f}."
                    ),
                    resume_step="await_human_approval",
                    payload={
                        "order_id": state.get("order_id"),
                        "customer": order.get("customer", ""),
                        "computed_amount": state["computed_amount"],
                        "citations": state["policy_check"].get("citations", []),
                    },
                ),
            )

        action = str(decision_info.get("decision", "")).lower().strip()
        approver = str(decision_info.get("approver", "manager"))
        note = str(decision_info.get("note", ""))

        if action == "reject":
            state["approved_amount"] = 0.0
            state["approver"] = approver
            state["approval_note"] = note
            state["decision_mode"] = "human_rejected"
            state["reject_reason"] = note or f"Rejected by manager ({approver})."
            state["route"] = "reject"
            return StepOutcome(state=state)

        if action == "edit_amount":
            edited = decision_info.get("amount")
            if edited is None or float(edited) <= 0:
                raise ValueError("edit_amount decision requires a positive numeric 'amount'.")
            edited_val = round(float(edited), 2)
            state["original_computed_amount"] = state["computed_amount"]
            state["approved_amount"] = edited_val
            state["approver"] = approver
            state["approval_note"] = note
            state["decision_mode"] = "human_edited_amount"
            state["route"] = "human_approved"
            return StepOutcome(state=state)

        if action == "approve":
            state["approver"] = approver
            state["approval_note"] = note
            state["decision_mode"] = "human_approved"
            state["route"] = "human_approved"
            return StepOutcome(state=state)

        raise ValueError(f"Unsupported human decision '{action}'. Expected approve, reject, or edit_amount.")

    def _route_after_human(state: Dict[str, Any]) -> str:
        if state.get("route") == "reject":
            return "reject_refund"
        return "execute_refund"

    # -------------------------------------------------------------------------
    # Step 6A: Execute Refund (Side Effect + Strict Idempotency Key)
    # -------------------------------------------------------------------------
    def execute_refund(state: Dict[str, Any], ctx: StepContext) -> StepOutcome:
        _maybe_inject_transient_fault("execute_refund")
        oid = state["order_id"]
        idem_key = f"refund:{ctx.run_id}:{oid}"

        def _do_execute() -> Dict[str, Any]:
            order = state.get("order") or {}
            customer = order.get("customer", "Unknown Customer")
            amt = float(state["approved_amount"])
            orig = float(state.get("original_computed_amount", state["computed_amount"]))
            mode = state.get("decision_mode", "auto_approve")
            approver = state.get("approver", "AUTO_POLICY")
            note = state.get("approval_note", "")
            ts = datetime.now(timezone.utc).isoformat()

            conn = sqlite3.connect(cfg.workflow_db_path, timeout=30.0)
            try:
                conn.execute(
                    """
                    INSERT INTO refund_ledger
                    (idempotency_key, run_id, order_id, customer, amount, original_amount, decision_mode, approver, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (idem_key, ctx.run_id, oid, customer, amt, orig, mode, approver, note, ts),
                )
                conn.commit()
            finally:
                conn.close()

            return {
                "executed": True,
                "idempotency_key": idem_key,
                "order_id": oid,
                "customer": customer,
                "refund_amount": amt,
                "original_computed_amount": orig,
                "decision_mode": mode,
                "approver": approver,
                "timestamp": ts,
            }

        exec_res, newly_executed = ctx.run_idempotent(idem_key, _do_execute)
        state["refund_execution"] = {**exec_res, "newly_executed": newly_executed}
        state["final_outcome"] = "refunded"
        return StepOutcome(state=state)

    # -------------------------------------------------------------------------
    # Step 6B: Reject Refund
    # -------------------------------------------------------------------------
    def reject_refund(state: Dict[str, Any], ctx: StepContext) -> StepOutcome:
        state["final_outcome"] = "rejected"
        state["refund_execution"] = {
            "executed": False,
            "order_id": state.get("order_id", "UNKNOWN"),
            "reason": state.get("reject_reason", "Ineligible for refund."),
        }
        return StepOutcome(state=state, status_override="rejected")

    # -------------------------------------------------------------------------
    # Step 7: Notify Customer (Evaluator-Optimiser, max 2 rounds + Idempotency)
    # -------------------------------------------------------------------------
    def notify_customer(state: Dict[str, Any], ctx: StepContext) -> StepOutcome:
        _maybe_inject_transient_fault("notify_customer")
        oid = state.get("order_id", "UNKNOWN")
        order = state.get("order") or {}
        customer = order.get("customer", "Valued Customer")
        email_to = order.get("customer_email", "customer@meridian.example")
        outcome = state.get("final_outcome", "rejected")
        citations = ", ".join(state.get("policy_check", {}).get("citations", ["[returns_policy_2025.md]"]))
        nonce = state.get("replay_nonce", "v1")
        idem_key = f"notify:{ctx.run_id}:{oid}:{outcome}:{nonce}"

        def _draft_initial(prompt_override: Optional[str] = None) -> Dict[str, str]:
            if active_client is not None:
                sys_msg = prompt_override or (
                    "You are drafting an official Meridian Supply Co. refund status email. "
                    "Return JSON with keys `subject` and `body`. Include exact Order ID, exact numeric amount (or clear rejection reason), and cite the governing policy."
                )
                fact_blob = json.dumps(
                    {
                        "order_id": oid,
                        "customer": customer,
                        "outcome": outcome,
                        "approved_amount": state.get("approved_amount", 0.0),
                        "reject_reason": state.get("reject_reason", ""),
                        "decision_mode": state.get("decision_mode", ""),
                        "policy_citations": citations,
                    }
                )
                resp = active_client.generate(
                    [ChatMessage(role="user", content=f"Draft notification for:\n{fact_blob}")],
                    system=sys_msg,
                    max_tokens=450,
                )
                try:
                    data = json.loads(clean_json_text(resp.content))
                    if "subject" in data and "body" in data:
                        return {"subject": str(data["subject"]), "body": str(data["body"])}
                except Exception:
                    pass

            if outcome == "refunded":
                amt = float(state.get("approved_amount", 0.0))
                amt_note = (
                    f"approved refund of ${amt:,.2f} (adjusted from ${state['original_computed_amount']:,.2f} per manager review)"
                    if state.get("original_computed_amount") is not None
                    else f"approved refund of ${amt:,.2f}"
                )
                return {
                    "subject": f"Meridian Supply Co. - Refund Confirmation for {oid}",
                    "body": (
                        f"Dear {customer} Team,\n\n"
                        f"Your refund request for order {oid} has been processed for an {amt_note}.\n"
                        f"Governing Policy Reference: {citations}.\n\n"
                        "Please allow 3-5 business days for settlement.\n\n"
                        "Sincerely,\nMeridian Supply Co. Customer Operations"
                    ),
                }
            return {
                "subject": f"Meridian Supply Co. - Refund Request Update for {oid}",
                "body": (
                    f"Dear {customer} Team,\n\n"
                    f"After reviewing order {oid}, we are unable to approve a refund at this time.\n"
                    f"Reason: {state.get('reject_reason', 'Ineligible under governing policy.')}\n"
                    f"Governing Policy Reference: {citations}.\n\n"
                    "Sincerely,\nMeridian Supply Co. Customer Operations"
                ),
            }

        def _evaluate_draft(draft: Dict[str, str]) -> List[str]:
            issues: List[str] = []
            text = f"{draft.get('subject', '')}\n{draft.get('body', '')}"
            if oid != "UNKNOWN" and oid.upper() not in text.upper():
                issues.append(f"Draft must explicitly reference Order ID {oid}.")
            if outcome == "refunded":
                amt = float(state.get("approved_amount", 0.0))
                if f"{amt:,.2f}" not in text and f"{amt:.2f}" not in text:
                    issues.append(f"Draft must clearly display exact approved amount {amt:,.2f}.")
            if not any(tag in text.lower() for tag in ("policy", "returns_policy", "damaged", "meridian")):
                issues.append("Draft must cite governing Meridian policy.")
            return issues

        def _revise_draft(draft: Dict[str, str], issues: List[str]) -> Dict[str, str]:
            if active_client is not None:
                resp = active_client.generate(
                    [
                        ChatMessage(
                            role="user",
                            content=(
                                f"Revise this email JSON to fix all issues: {issues}\n"
                                f"Original JSON: {json.dumps(draft)}\n"
                                f"Required facts: order_id={oid}, approved_amount={state.get('approved_amount', 0.0):.2f}, citations={citations}."
                            ),
                        )
                    ],
                    system="Return revised email strictly as JSON with keys `subject` and `body`.",
                    max_tokens=450,
                )
                try:
                    data = json.loads(clean_json_text(resp.content))
                    if "subject" in data and "body" in data:
                        return {"subject": str(data["subject"]), "body": str(data["body"])}
                except Exception:
                    pass

            body = draft.get("body", "")
            if oid != "UNKNOWN" and oid.upper() not in body.upper():
                body = f"Order Reference: {oid}\n" + body
            if outcome == "refunded":
                amt = float(state.get("approved_amount", 0.0))
                if f"{amt:,.2f}" not in body and f"{amt:.2f}" not in body:
                    body += f"\nApproved Refund Amount: ${amt:,.2f}"
            if "policy" not in body.lower():
                body += f"\nPolicy Reference: {citations}"
            return {"subject": draft.get("subject", f"Update on {oid}"), "body": body}

        def _do_notify() -> Dict[str, Any]:
            custom_prompt = state.get("prompt_overrides", {}).get("notify_customer")
            draft = _draft_initial(prompt_override=custom_prompt)
            eval_history: List[Dict[str, Any]] = []
            rounds = 0
            for round_idx in range(1, cfg.max_eval_rounds + 1):
                rounds = round_idx
                issues = _evaluate_draft(draft)
                eval_history.append({"round": round_idx, "issues": issues, "passed": len(issues) == 0})
                if not issues:
                    break
                draft = _revise_draft(draft, issues)

            out_file = cfg.outbox_dir / f"refund_{ctx.run_id}_{oid}.json"
            payload = {
                "run_id": ctx.run_id,
                "order_id": oid,
                "to": email_to,
                "outcome": outcome,
                "subject": draft["subject"],
                "body": draft["body"],
                "eval_rounds": rounds,
                "eval_history": eval_history,
                "saved_at": datetime.now(timezone.utc).isoformat(),
            }
            out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            return {
                "notified": True,
                "idempotency_key": idem_key,
                "outbox_path": str(out_file),
                "eval_rounds": rounds,
                "eval_history": eval_history,
            }

        notify_res, newly_sent = ctx.run_idempotent(idem_key, _do_notify)
        state["notification"] = {**notify_res, "newly_sent": newly_sent}
        return StepOutcome(state=state)

    # Wire deterministic state graph
    engine = DurableWorkflowEngine(
        workflow_name="meridian_refund_workflow",
        entry_point="classify_request",
        db_path=cfg.workflow_db_path,
        max_retries=cfg.max_retries,
        backoff_base_seconds=cfg.backoff_base_seconds,
    )
    engine.add_node("classify_request", classify_request)
    engine.add_node("fetch_order", fetch_order)
    engine.add_node("parallel_checks", parallel_checks)
    engine.add_node("compute_amount", compute_amount)
    engine.add_node("await_human_approval", await_human_approval)
    engine.add_node("execute_refund", execute_refund)
    engine.add_node("reject_refund", reject_refund)
    engine.add_node("notify_customer", notify_customer)

    engine.add_edge("classify_request", "fetch_order")
    engine.add_edge("fetch_order", "parallel_checks")
    engine.add_edge("parallel_checks", "compute_amount")
    engine.add_conditional_edge("compute_amount", _route_after_compute)
    engine.add_conditional_edge("await_human_approval", _route_after_human)
    engine.add_edge("execute_refund", "notify_customer")
    engine.add_edge("reject_refund", "notify_customer")
    engine.add_edge("notify_customer", END)

    return engine
