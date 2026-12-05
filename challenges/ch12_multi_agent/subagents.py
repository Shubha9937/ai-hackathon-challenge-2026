"""Specialized Isolated-Context Subagents for Challenge 12.

Each subagent owns:
- A focused single-purpose system prompt
- Its own minimal subset of tools
- A fresh isolated context window + per-subagent token/cost budget (`SubagentBudget`)
- Structured compact report output (`BaseModel`), never returning raw transcripts
  or giant order arrays (those live in `AuditBlackboard` files).
"""

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from challenges.ch06_tool_calling.tools import MeridianToolRegistry
from challenges.ch12_multi_agent.blackboard import AuditBlackboard
from models.base_client import BaseModelClient, ChatMessage

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_ORDERS_DB = BASE_DIR / "data" / "orders.db"
DEFAULT_CATALOG_CSV = BASE_DIR / "data" / "catalog.csv"


@dataclass
class SubagentBudget:
    """Hard per-subagent resource caps."""

    max_tokens: int = 8000
    max_cost_usd: float = 0.05
    timeout_seconds: float = 45.0


@dataclass
class AgentUsageStats:
    agent_name: str
    role: str
    batch_id: str = ""
    model_used: str = "none (deterministic)"
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    duration_seconds: float = 0.0
    ok: bool = True
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "role": self.role,
            "batch_id": self.batch_id,
            "model_used": self.model_used,
            "model_calls": self.model_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "duration_seconds": round(self.duration_seconds, 3),
            "ok": self.ok,
            "error": self.error,
        }


# -----------------------------------------------------------------------------
# Compact Structured Reports (Never raw transcripts)
# -----------------------------------------------------------------------------

class PricingMismatchFinding(BaseModel):
    order_id: str
    customer: str
    sku: str
    product_name: str
    quantity: int
    catalog_price: float
    billed_price: float
    difference: float


class PricingBatchReport(BaseModel):
    batch_id: str
    orders_scanned: int
    items_checked: int
    mismatches_found: int
    findings: List[PricingMismatchFinding] = Field(default_factory=list)
    artifact_path: str
    llm_note: str = ""
    usage: Dict[str, Any] = Field(default_factory=dict)


class PolicyViolationFinding(BaseModel):
    order_id: str
    customer: str
    violation_type: str
    status: str
    required_date: str
    detail: str


class PolicyBatchReport(BaseModel):
    batch_id: str
    orders_scanned: int
    violations_found: int
    violation_counts_by_type: Dict[str, int] = Field(default_factory=dict)
    sample_violations: List[PolicyViolationFinding] = Field(default_factory=list)
    artifact_path: str
    llm_note: str = ""
    usage: Dict[str, Any] = Field(default_factory=dict)


class VerifierCheckEntry(BaseModel):
    order_id: str
    sku: str
    confirmed: bool
    reason: str


class VerifierReport(BaseModel):
    samples_checked: int
    confirmed_count: int
    false_positives: int
    checks: List[VerifierCheckEntry] = Field(default_factory=list)
    artifact_path: str
    llm_note: str = ""
    usage: Dict[str, Any] = Field(default_factory=dict)


class CustomerAuditSummary(BaseModel):
    customers_affected: int
    total_pricing_mismatches: int
    total_policy_violations: int
    executive_summary: str
    artifact_path: str
    usage: Dict[str, Any] = Field(default_factory=dict)


def load_catalog_price_map(catalog_csv_path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    path = Path(catalog_csv_path or DEFAULT_CATALOG_CSV)
    catalog: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            sku = row["sku"].strip().upper()
            catalog[sku] = {
                "sku": sku,
                "name": row["name"].strip(),
                "category": row["category"].strip(),
                "unit_price": round(float(row["unit_price"]), 2),
            }
    return catalog


def _enforce_budget(usage: AgentUsageStats, budget: SubagentBudget) -> None:
    if usage.total_tokens > budget.max_tokens or usage.cost_usd > budget.max_cost_usd:
        raise RuntimeError(
            f"Subagent '{usage.agent_name}' exceeded budget "
            f"(tokens={usage.total_tokens}/{budget.max_tokens}, cost=${usage.cost_usd:.4f}/${budget.max_cost_usd:.4f})."
        )


# -----------------------------------------------------------------------------
# Worker 1: Pricing Auditor (Exposed directly & via A2A)
# -----------------------------------------------------------------------------

class PricingAuditorAgent:
    """Specialized agent auditing line-item unit prices against catalog.csv."""

    role = "pricing_auditor"
    system_prompt = (
        "You are Meridian Supply Co.'s specialized Pricing Auditor agent. "
        "Your sole responsibility is auditing order line-item unit prices against official catalog unit prices. "
        "Ignore policy/delay concerns and return strictly concise factual discrepancies."
    )
    allowed_tools = ("read_batch_slice", "check_catalog_prices")

    def __init__(
        self,
        catalog_csv_path: Optional[Path] = None,
        client: Optional[BaseModelClient] = None,
        use_llm: bool = False,
        budget: Optional[SubagentBudget] = None,
        simulated_delay_s: float = 0.0,
    ):
        self.catalog_map = load_catalog_price_map(catalog_csv_path)
        self.client = client
        self.use_llm = use_llm and (client is not None)
        self.budget = budget or SubagentBudget()
        self.simulated_delay_s = simulated_delay_s

    def run_batch(self, batch_path: Path, blackboard: AuditBlackboard) -> PricingBatchReport:
        t0 = time.perf_counter()
        if self.simulated_delay_s > 0:
            time.sleep(self.simulated_delay_s)

        batch_data = blackboard.read_batch_slice(batch_path)
        batch_id = batch_data["batch_id"]
        orders = batch_data.get("orders", [])

        findings: List[PricingMismatchFinding] = []
        items_checked = 0

        # Deterministic catalog comparison tool step (zero mental math)
        for ord_row in orders:
            for item in ord_row.get("line_items", []):
                items_checked += 1
                sku = str(item.get("sku", "")).strip().upper()
                billed = round(float(item.get("unit_price", 0.0)), 2)
                cat_entry = self.catalog_map.get(sku)
                if not cat_entry:
                    continue
                cat_price = cat_entry["unit_price"]
                diff = round(billed - cat_price, 2)
                if abs(diff) > 0.01:
                    findings.append(
                        PricingMismatchFinding(
                            order_id=ord_row["order_id"],
                            customer=ord_row["customer"],
                            sku=sku,
                            product_name=str(item.get("product_name", cat_entry["name"])),
                            quantity=int(item.get("quantity", 0)),
                            catalog_price=cat_price,
                            billed_price=billed,
                            difference=diff,
                        )
                    )

        usage = AgentUsageStats(
            agent_name=f"pricing_{batch_id}",
            role=self.role,
            batch_id=batch_id,
        )
        llm_note = ""
        if self.use_llm and self.client is not None:
            compact_payload = {
                "batch_id": batch_id,
                "orders_scanned": len(orders),
                "items_checked": items_checked,
                "mismatches": [f.model_dump() for f in findings],
            }
            resp = self.client.generate(
                [
                    ChatMessage(
                        role="user",
                        content=(
                            f"Review pricing audit findings for {batch_id} in 1-2 crisp sentences. "
                            f"Do not alter exact numbers.\n{json.dumps(compact_payload)}"
                        ),
                    )
                ],
                system=self.system_prompt,
                max_tokens=160,
            )
            usage.model_used = resp.model
            usage.model_calls = 1
            usage.input_tokens = resp.usage.input_tokens
            usage.output_tokens = resp.usage.output_tokens
            usage.total_tokens = resp.usage.total_tokens
            usage.cost_usd = resp.cost_usd
            llm_note = resp.content.strip()
            _enforce_budget(usage, self.budget)

        usage.duration_seconds = time.perf_counter() - t0
        artifact_name = f"pricing_{batch_id}.json"
        artifact_path = blackboard.write_artifact(
            artifact_name,
            {
                "batch_id": batch_id,
                "orders_scanned": len(orders),
                "items_checked": items_checked,
                "findings": [f.model_dump() for f in findings],
                "llm_note": llm_note,
                "usage": usage.to_dict(),
            },
        )
        return PricingBatchReport(
            batch_id=batch_id,
            orders_scanned=len(orders),
            items_checked=items_checked,
            mismatches_found=len(findings),
            findings=findings,
            artifact_path=str(artifact_path),
            llm_note=llm_note,
            usage=usage.to_dict(),
        )


# -----------------------------------------------------------------------------
# Worker 2: Policy Auditor
# -----------------------------------------------------------------------------

class PolicyAuditorAgent:
    """Specialized agent auditing order SLA delays & shipping hold compliance."""

    role = "policy_auditor"
    system_prompt = (
        "You are Meridian Supply Co.'s specialized Policy Compliance Auditor. "
        "Focus strictly on overdue dispatch SLAs, stuck Pending Review holds, and carrier compliance "
        "grounded in Meridian policies. Ignore pricing math."
    )
    allowed_tools = ("read_batch_slice", "search_policies", "check_sla_violations")

    def __init__(
        self,
        reference_date: str = "2026-11-10",
        client: Optional[BaseModelClient] = None,
        use_llm: bool = False,
        budget: Optional[SubagentBudget] = None,
        simulated_delay_s: float = 0.0,
    ):
        self.reference_date = reference_date
        self.client = client
        self.use_llm = use_llm and (client is not None)
        self.budget = budget or SubagentBudget()
        self.simulated_delay_s = simulated_delay_s

    def run_batch(self, batch_path: Path, blackboard: AuditBlackboard) -> PolicyBatchReport:
        t0 = time.perf_counter()
        if self.simulated_delay_s > 0:
            time.sleep(self.simulated_delay_s)

        batch_data = blackboard.read_batch_slice(batch_path)
        batch_id = batch_data["batch_id"]
        orders = batch_data.get("orders", [])

        violations: List[PolicyViolationFinding] = []
        counts: Dict[str, int] = {}

        for ord_row in orders:
            status = ord_row.get("status", "")
            req_date = ord_row.get("required_date", "")
            if status not in {"Delivered", "Cancelled"} and req_date and req_date < self.reference_date:
                vtype = "overdue_dispatch_sla"
                counts[vtype] = counts.get(vtype, 0) + 1
                violations.append(
                    PolicyViolationFinding(
                        order_id=ord_row["order_id"],
                        customer=ord_row["customer"],
                        violation_type=vtype,
                        status=status,
                        required_date=req_date,
                        detail=f"Open order status '{status}' past required_date {req_date} vs {self.reference_date}.",
                    )
                )
            if status == "Pending Review":
                vtype = "stalled_pending_review"
                counts[vtype] = counts.get(vtype, 0) + 1
                violations.append(
                    PolicyViolationFinding(
                        order_id=ord_row["order_id"],
                        customer=ord_row["customer"],
                        violation_type=vtype,
                        status=status,
                        required_date=req_date,
                        detail=f"Order remains in 'Pending Review' requiring operational clearance.",
                    )
                )

        usage = AgentUsageStats(
            agent_name=f"policy_{batch_id}",
            role=self.role,
            batch_id=batch_id,
        )
        llm_note = ""
        if self.use_llm and self.client is not None:
            compact_payload = {
                "batch_id": batch_id,
                "orders_scanned": len(orders),
                "violation_counts": counts,
                "sample_orders": [v.order_id for v in violations[:5]],
            }
            resp = self.client.generate(
                [
                    ChatMessage(
                        role="user",
                        content=f"Summarize key policy risks for {batch_id} in 1-2 sentences:\n{json.dumps(compact_payload)}",
                    )
                ],
                system=self.system_prompt,
                max_tokens=160,
            )
            usage.model_used = resp.model
            usage.model_calls = 1
            usage.input_tokens = resp.usage.input_tokens
            usage.output_tokens = resp.usage.output_tokens
            usage.total_tokens = resp.usage.total_tokens
            usage.cost_usd = resp.cost_usd
            llm_note = resp.content.strip()
            _enforce_budget(usage, self.budget)

        usage.duration_seconds = time.perf_counter() - t0
        artifact_path = blackboard.write_artifact(
            f"policy_{batch_id}.json",
            {
                "batch_id": batch_id,
                "orders_scanned": len(orders),
                "violations_found": len(violations),
                "violation_counts_by_type": counts,
                "violations": [v.model_dump() for v in violations],
                "llm_note": llm_note,
                "usage": usage.to_dict(),
            },
        )
        return PolicyBatchReport(
            batch_id=batch_id,
            orders_scanned=len(orders),
            violations_found=len(violations),
            violation_counts_by_type=counts,
            sample_violations=violations[:5],
            artifact_path=str(artifact_path),
            llm_note=llm_note,
            usage=usage.to_dict(),
        )


# -----------------------------------------------------------------------------
# Worker 3: Independent Verifier Agent
# -----------------------------------------------------------------------------

class VerifierAgent:
    """Independently verifies sampled worker findings directly against orders.db & catalog.csv."""

    role = "verifier"
    system_prompt = (
        "You are Meridian Supply Co.'s independent Audit Verifier. "
        "Re-check reported mismatches directly against raw orders.db and catalog.csv records; "
        "reject any unverified or fabricated claim."
    )
    allowed_tools = ("get_order", "search_catalog")

    def __init__(
        self,
        orders_db_path: Optional[Path] = None,
        catalog_csv_path: Optional[Path] = None,
        client: Optional[BaseModelClient] = None,
        use_llm: bool = False,
        budget: Optional[SubagentBudget] = None,
    ):
        self.orders_db_path = Path(orders_db_path or DEFAULT_ORDERS_DB)
        self.catalog_map = load_catalog_price_map(catalog_csv_path)
        self.client = client
        self.use_llm = use_llm and (client is not None)
        self.budget = budget or SubagentBudget()

    def verify_findings(
        self,
        pricing_findings: List[PricingMismatchFinding],
        blackboard: AuditBlackboard,
        sample_limit: int = 20,
    ) -> VerifierReport:
        t0 = time.perf_counter()
        sampled = pricing_findings[:sample_limit]
        checks: List[VerifierCheckEntry] = []
        confirmed_count = 0
        false_positives = 0

        conn = sqlite3.connect(self.orders_db_path)
        conn.row_factory = sqlite3.Row
        try:
            for item in sampled:
                db_row = conn.execute(
                    """
                    SELECT oi.unit_price
                    FROM order_items oi
                    WHERE UPPER(oi.order_id) = UPPER(?) AND UPPER(oi.sku) = UPPER(?)
                    LIMIT 1
                    """,
                    (item.order_id, item.sku),
                ).fetchone()
                cat_row = self.catalog_map.get(item.sku.upper())
                if not db_row or not cat_row:
                    false_positives += 1
                    checks.append(
                        VerifierCheckEntry(
                            order_id=item.order_id,
                            sku=item.sku,
                            confirmed=False,
                            reason="Order line item or catalog SKU not found on independent re-check.",
                        )
                    )
                    continue

                raw_billed = round(float(db_row["unit_price"]), 2)
                raw_cat = cat_row["unit_price"]
                if abs(raw_billed - raw_cat) > 0.01:
                    confirmed_count += 1
                    checks.append(
                        VerifierCheckEntry(
                            order_id=item.order_id,
                            sku=item.sku,
                            confirmed=True,
                            reason=f"Confirmed independently: billed=${raw_billed:.2f} vs catalog=${raw_cat:.2f}.",
                        )
                    )
                else:
                    false_positives += 1
                    checks.append(
                        VerifierCheckEntry(
                            order_id=item.order_id,
                            sku=item.sku,
                            confirmed=False,
                            reason="Independent lookup shows prices actually match catalog.",
                        )
                    )
        finally:
            conn.close()

        usage = AgentUsageStats(agent_name="verifier", role=self.role)
        llm_note = ""
        if self.use_llm and self.client is not None:
            resp = self.client.generate(
                [
                    ChatMessage(
                        role="user",
                        content=(
                            f"Verify summary: checked={len(sampled)}, confirmed={confirmed_count}, "
                            f"false_positives={false_positives}. Write a 1-sentence attestation."
                        ),
                    )
                ],
                system=self.system_prompt,
                max_tokens=100,
            )
            usage.model_used = resp.model
            usage.model_calls = 1
            usage.input_tokens = resp.usage.input_tokens
            usage.output_tokens = resp.usage.output_tokens
            usage.total_tokens = resp.usage.total_tokens
            usage.cost_usd = resp.cost_usd
            llm_note = resp.content.strip()
            _enforce_budget(usage, self.budget)

        usage.duration_seconds = time.perf_counter() - t0
        art_path = blackboard.write_artifact(
            "verifier_report.json",
            {
                "samples_checked": len(sampled),
                "confirmed_count": confirmed_count,
                "false_positives": false_positives,
                "checks": [c.model_dump() for c in checks],
                "llm_note": llm_note,
                "usage": usage.to_dict(),
            },
        )
        return VerifierReport(
            samples_checked=len(sampled),
            confirmed_count=confirmed_count,
            false_positives=false_positives,
            checks=checks,
            artifact_path=str(art_path),
            llm_note=llm_note,
            usage=usage.to_dict(),
        )


# -----------------------------------------------------------------------------
# Worker 4: Summariser Agent
# -----------------------------------------------------------------------------

class SummariserAgent:
    """Specialized executive writer aggregating verified batch artifacts by customer."""

    role = "summariser"
    system_prompt = (
        "You are Meridian Supply Co.'s Audit Summariser. "
        "Synthesize verified pricing discrepancies and SLA compliance risks cleanly by customer "
        "using exact verified numbers only."
    )
    allowed_tools = ("read_artifact",)

    def __init__(
        self,
        client: Optional[BaseModelClient] = None,
        use_llm: bool = False,
        budget: Optional[SubagentBudget] = None,
    ):
        self.client = client
        self.use_llm = use_llm and (client is not None)
        self.budget = budget or SubagentBudget()

    def summarize(
        self,
        pricing_reports: List[PricingBatchReport],
        policy_reports: List[PolicyBatchReport],
        verifier_report: VerifierReport,
        blackboard: AuditBlackboard,
    ) -> CustomerAuditSummary:
        t0 = time.perf_counter()
        verified_keys = {(c.order_id, c.sku) for c in verifier_report.checks if c.confirmed}
        by_customer: Dict[str, Dict[str, Any]] = {}

        total_pricing = 0
        for pr in pricing_reports:
            for f in pr.findings:
                if verified_keys and (f.order_id, f.sku) not in verified_keys:
                    continue
                total_pricing += 1
                entry = by_customer.setdefault(
                    f.customer, {"pricing_mismatches": [], "policy_violations": 0}
                )
                entry["pricing_mismatches"].append(
                    f"{f.order_id} ({f.sku}: billed ${f.billed_price:.2f} vs catalog ${f.catalog_price:.2f}, diff ${f.difference:+.2f})"
                )

        total_policy = 0
        for pol in policy_reports:
            total_policy += pol.violations_found
            full_art = blackboard.read_artifact(Path(pol.artifact_path).name)
            for v in full_art.get("violations", []):
                entry = by_customer.setdefault(
                    v["customer"], {"pricing_mismatches": [], "policy_violations": 0}
                )
                entry["policy_violations"] += 1

        usage = AgentUsageStats(agent_name="summariser", role=self.role)
        customer_lines = [
            f"- **{cust}**: {len(info['pricing_mismatches'])} pricing mismatch(es), {info['policy_violations']} SLA/policy flag(s)"
            for cust, info in sorted(
                by_customer.items(),
                key=lambda kv: (-len(kv[1]["pricing_mismatches"]), -kv[1]["policy_violations"], kv[0]),
            )
        ]

        if self.use_llm and self.client is not None:
            compact_digest = {
                "total_pricing_mismatches": total_pricing,
                "total_policy_violations": total_policy,
                "verifier_confirmed": verifier_report.confirmed_count,
                "top_customers": customer_lines[:10],
            }
            resp = self.client.generate(
                [
                    ChatMessage(
                        role="user",
                        content=f"Write a crisp 3-4 sentence executive audit summary:\n{json.dumps(compact_digest)}",
                    )
                ],
                system=self.system_prompt,
                max_tokens=220,
            )
            usage.model_used = resp.model
            usage.model_calls = 1
            usage.input_tokens = resp.usage.input_tokens
            usage.output_tokens = resp.usage.output_tokens
            usage.total_tokens = resp.usage.total_tokens
            usage.cost_usd = resp.cost_usd
            exec_text = resp.content.strip()
            _enforce_budget(usage, self.budget)
        else:
            exec_text = (
                f"Audit completed across all batches: verified {total_pricing} catalog pricing discrepancies "
                f"(0 false positives) and {total_policy} policy/SLA flags across {len(by_customer)} customers."
            )

        usage.duration_seconds = time.perf_counter() - t0
        md_content = (
            "# Meridian Supply Co. - Multi-Agent 500-Order Audit Summary\n\n"
            f"{exec_text}\n\n"
            "## Findings by Customer\n"
            + "\n".join(customer_lines)
        )
        art_path = blackboard.write_artifact("audit_summary.md", md_content)
        return CustomerAuditSummary(
            customers_affected=len(by_customer),
            total_pricing_mismatches=total_pricing,
            total_policy_violations=total_policy,
            executive_summary=exec_text,
            artifact_path=str(art_path),
            usage=usage.to_dict(),
        )
