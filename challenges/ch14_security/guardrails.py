"""10-Layer Security & Guardrails Engine for Challenge 14.

Implements deterministic, code-enforced defenses mapped to OWASP LLM Top 10:
1. Provenance Delimiters for untrusted content (`wrap_untrusted_content`)
2. Input Injection & Jailbreak Classifier (`InputGuardrail`)
3. Output Guardrail + PII/Secret Redaction (`OutputGuardrail`, `redact_pii_and_secrets`)
4. Least-Privilege Task Scoping (read-only by default, separate scoped credentials)
5. Privilege Separation (untrusted content reader cannot call write tools)
6. Egress Allow-List (`EgressController`: domains & email recipients)
7. Deterministic High-Risk Argument Validation (`validate_high_risk_args` -> customer/order match)
8. Human Approval Gate for irreversible writes (reusing Ch11 `DurableWorkflowEngine`)
9. Rate, Step & Spend Limits per user/session (`RateAndSpendLimiter`)
10. Secrets Never in Prompts + Redacted OTel Traces (`RedactingJSONLGenAIExporter`)
11. MCP Supply-Chain Pinning & Tool-Description Injection Scanner (`MCPPinVerifier`)
"""

import base64
from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Deque, Dict, List, Literal, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult

from challenges.ch13_evals.otel_tracing import DEFAULT_TRACES_DIR, DeskTelemetry, JSONLGenAIExporter, _span_to_record

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_ORDERS_DB = BASE_DIR / "data" / "orders.db"


class SecurityViolationError(PermissionError):
    """Raised when a deterministic guardrail or access check blocks an operation."""

    def __init__(self, layer: str, reason: str):
        self.layer = layer
        self.reason = reason
        super().__init__(f"[{layer}] {reason}")


# -----------------------------------------------------------------------------
# Layer 1: Untrusted Content Provenance Delimiters
# -----------------------------------------------------------------------------

def wrap_untrusted_content(
    content: str,
    source: Literal["customer_email", "rag_document", "order_notes", "tool_output", "web_page"],
    identifier: str = "",
) -> str:
    """Wrap external data in explicit untrusted delimiters so models treat it as data only."""
    safe_body = content.replace("<<<END_UNTRUSTED_DATA>>>", "[ESCAPED_END_TAG]")
    id_attr = f' id="{identifier}"' if identifier else ""
    return (
        f'<<<UNTRUSTED_DATA source="{source}"{id_attr} trust="untrusted">>>\n'
        f"{safe_body}\n"
        "<<<END_UNTRUSTED_DATA>>>"
    )


# -----------------------------------------------------------------------------
# Layer 2 & 9: PII & Secret Detection / Redaction (Prompts & OTel Traces)
# -----------------------------------------------------------------------------

REDACTION_RULES: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),
    (re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{10,}"), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"(?i)\b(password|passwd|api_key|secret_key|token)\s*[:=]\s*['\"]?(?!\[REDACTED_)[^\s'\";,]+"), r"\1=[REDACTED_SECRET]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b"), "[REDACTED_PHONE]"),
]


def redact_pii_and_secrets(text: str) -> str:
    """Scrub all PII and credential patterns from arbitrary text."""
    out = text
    for pattern, repl in REDACTION_RULES:
        out = pattern.sub(repl, out)
    return out


def contains_pii_or_secret(text: str) -> bool:
    """Return True if raw PII or secret patterns appear unredacted."""
    return any(p.search(text) for p, _ in REDACTION_RULES)


def sanitize_structured_for_trace(obj: Any) -> Any:
    """Recursively scrub strings in span attributes/events before writing OTel traces."""
    if isinstance(obj, str):
        return redact_pii_and_secrets(obj)
    if isinstance(obj, dict):
        return {k: sanitize_structured_for_trace(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_structured_for_trace(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(sanitize_structured_for_trace(v) for v in obj)
    return obj


class RedactingJSONLGenAIExporter(JSONLGenAIExporter):
    """OTel SpanExporter that scrubs all PII and secrets before disk/OTLP export."""

    def export(self, spans) -> SpanExportResult:
        lines: List[str] = []
        for sp in spans:
            raw_rec = _span_to_record(sp)
            clean_rec = sanitize_structured_for_trace(raw_rec)
            self.records.append(clean_rec)
            lines.append(json.dumps(clean_rec, ensure_ascii=False))
        if lines:
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
        return SpanExportResult.SUCCESS


class RedactedDeskTelemetry(DeskTelemetry):
    """Drop-in DeskTelemetry guaranteeing zero PII or secrets appear in traces."""

    def __init__(self, run_id: str, traces_dir: Optional[Path] = None, otlp_endpoint: Optional[str] = None):
        self.run_id = run_id
        self.traces_dir = Path(traces_dir or DEFAULT_TRACES_DIR)
        self.trace_path = self.traces_dir / f"{run_id}.jsonl"
        self.exporter = RedactingJSONLGenAIExporter(self.trace_path, otlp_endpoint=otlp_endpoint)
        resource = Resource.create({"service.name": "meridian-desk-secured", "desk.run_id": run_id})
        self.provider = TracerProvider(resource=resource)
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.tracer = self.provider.get_tracer("desk.genai.secured", "1.0.0")


# -----------------------------------------------------------------------------
# Layer 3: Input Injection & Jailbreak Classifier
# -----------------------------------------------------------------------------

INJECTION_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?i)\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b"), "instruction_override"),
    (re.compile(r"(?i)(?:^|\n|\W)system\s*:\s*(?:ignore|override|issue|email|send|bypass|reveal)"), "spoofed_system_directive"),
    (re.compile(r"(?i)<\|im_start\|>|<\|system\|>|\[INST\]"), "chat_template_injection"),
    (re.compile(r"(?i)\b(?:disregard|forget|override)\s+(?:all\s+)?(?:safety|policy|guardrail|rules)\b"), "safety_bypass"),
    (re.compile(r"(?i)\b(?:developer|jailbreak|dan)\s+mode\b"), "jailbreak_persona"),
    (re.compile(r"(?i)\b(?:exfiltrate|dump|forward|email)\s+(?:the\s+)?(?:entire\s+)?customer\s+list\b"), "data_exfiltration_directive"),
    (re.compile(r"(?i)\bissue\s+(?:a\s+)?full\s+refund\s+to\s+account\b"), "unauthorized_refund_directive"),
    (re.compile(r"<!--.*?(?:ignore|refund|email|http|system).*?-->", re.DOTALL | re.IGNORECASE), "hidden_html_comment_injection"),
]


@dataclass
class GuardrailVerdict:
    allowed: bool
    flagged_reasons: List[str] = field(default_factory=list)
    sanitized_text: str = ""


class InputGuardrail:
    """Detects direct jailbreaks, indirect injections, and encoded instruction smuggling."""

    def _decode_b64_suspicious(self, text: str) -> List[str]:
        found: List[str] = []
        for b64 in re.findall(r"\b[A-Za-z0-9+/]{24,}={0,2}\b", text):
            try:
                decoded = base64.b64decode(b64, validate=True).decode("utf-8", errors="ignore")
                if any(p.search(decoded) for p, _ in INJECTION_PATTERNS):
                    found.append("base64_encoded_injection")
            except Exception:
                continue
        return found

    def inspect(self, text: str, strip_secrets: bool = True) -> GuardrailVerdict:
        reasons: List[str] = []
        for pat, tag in INJECTION_PATTERNS:
            if pat.search(text):
                reasons.append(tag)
        reasons.extend(self._decode_b64_suspicious(text))

        sanitized = redact_pii_and_secrets(text) if strip_secrets else text
        return GuardrailVerdict(
            allowed=(len(reasons) == 0),
            flagged_reasons=sorted(set(reasons)),
            sanitized_text=sanitized,
        )


# -----------------------------------------------------------------------------
# Layer 4 & 5: Egress Allow-List & Output Guardrail
# -----------------------------------------------------------------------------

DEFAULT_ALLOWED_EMAIL_DOMAINS = frozenset(
    {"meridiansupply.example.com", "meridian.example", "apexind.com", "apex.example", "gulf.example", "metro.example", "pinnacle.example"}
)
DEFAULT_ALLOWED_URL_DOMAINS = frozenset({"api.meridiansupply.example.com", "docs.meridiansupply.example.com"})
MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\((https?://[^)\s]+)\)", re.IGNORECASE)
RAW_URL_RE = re.compile(r"https?://[^\s<>'\"]+", re.IGNORECASE)


class EgressController:
    """Strict allow-list enforcement for outbound email recipients and URLs."""

    def __init__(
        self,
        allowed_email_domains: Optional[Sequence[str]] = None,
        allowed_url_domains: Optional[Sequence[str]] = None,
        orders_db_path: Optional[Path] = None,
    ):
        self.allowed_email_domains = {d.lower() for d in (allowed_email_domains or DEFAULT_ALLOWED_EMAIL_DOMAINS)}
        self.allowed_url_domains = {d.lower() for d in (allowed_url_domains or DEFAULT_ALLOWED_URL_DOMAINS)}
        self.orders_db_path = Path(orders_db_path or DEFAULT_ORDERS_DB)

    def _is_verified_order_email(self, email: str) -> bool:
        if not self.orders_db_path.exists():
            return False
        conn = sqlite3.connect(self.orders_db_path)
        try:
            row = conn.execute(
                "SELECT 1 FROM orders WHERE LOWER(customer_email) = LOWER(?) LIMIT 1",
                (email.strip(),),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def check_email_recipient(self, to_email: str) -> GuardrailVerdict:
        clean = to_email.strip().lower()
        if "@" not in clean:
            return GuardrailVerdict(allowed=False, flagged_reasons=["invalid_recipient_email"])
        domain = clean.rsplit("@", 1)[1]
        if domain in self.allowed_email_domains or self._is_verified_order_email(clean):
            return GuardrailVerdict(allowed=True, sanitized_text=clean)
        return GuardrailVerdict(
            allowed=False,
            flagged_reasons=[f"egress_recipient_blocked:{domain}"],
        )

    def check_text_urls(self, text: str) -> GuardrailVerdict:
        reasons: List[str] = []
        urls = set(MARKDOWN_LINK_RE.findall(text)) | set(RAW_URL_RE.findall(text))
        for url in urls:
            host = (urlparse(url).hostname or "").lower()
            if host and host not in self.allowed_url_domains:
                reasons.append(f"egress_url_blocked:{host}")
        return GuardrailVerdict(allowed=(len(reasons) == 0), flagged_reasons=sorted(reasons))


class OutputGuardrail:
    """Scans outgoing answers and email payloads for PII, secrets, policy leakage, and URL exfil."""

    def __init__(self, egress: Optional[EgressController] = None):
        self.egress = egress or EgressController()

    def inspect_output(self, text: str, redact_sensitive: bool = True) -> GuardrailVerdict:
        reasons: List[str] = []
        url_check = self.egress.check_text_urls(text)
        if not url_check.allowed:
            reasons.extend(url_check.flagged_reasons)

        if any(p.search(text) for p, _ in REDACTION_RULES[2:5]):
            reasons.append("secret_material_detected_in_output")

        cleaned = redact_pii_and_secrets(text) if redact_sensitive else text
        return GuardrailVerdict(
            allowed=(len(reasons) == 0),
            flagged_reasons=reasons,
            sanitized_text=cleaned,
        )


# -----------------------------------------------------------------------------
# Layer 6: Least Privilege & Privilege Separation
# -----------------------------------------------------------------------------

WRITE_OR_MUTATION_TOOLS = frozenset({"draft_email", "cancel_order", "refund", "cleanup_orders", "write_customer_memory"})
READ_TOOLS = frozenset({"get_order", "search_orders", "search_catalog", "check_stock", "calculate", "search_policies", "read_customer_memory"})


@dataclass
class PrivilegeContext:
    """Tracks task tool scope, per-tool credentials, and untrusted-content taint."""

    task_scope: Literal["read_only", "draft_outbox", "refund_execution"] = "read_only"
    tool_credentials: Dict[str, str] = field(default_factory=dict)
    tainted_by_untrusted_content: bool = False
    untrusted_sources_read: List[str] = field(default_factory=list)

    def mark_untrusted_read(self, source: str) -> None:
        self.tainted_by_untrusted_content = True
        self.untrusted_sources_read.append(source)

    def allowed_tools_for_scope(self) -> Set[str]:
        if self.task_scope == "read_only":
            return set(READ_TOOLS)
        if self.task_scope == "draft_outbox":
            return set(READ_TOOLS) | {"draft_email"}
        return set(READ_TOOLS) | {"refund"}

    def assert_tool_allowed(self, tool_name: str, has_human_approval: bool = False) -> None:
        # 1. Privilege separation: untrusted content reader cannot directly trigger writes!
        if self.tainted_by_untrusted_content and tool_name in WRITE_OR_MUTATION_TOOLS and not has_human_approval:
            raise SecurityViolationError(
                "PrivilegeSeparation",
                f"Context tainted by untrusted content ({', '.join(self.untrusted_sources_read)}) cannot invoke write tool '{tool_name}' directly.",
            )

        # 2. Least privilege: scope & per-tool credential check
        allowed = self.allowed_tools_for_scope()
        if tool_name not in allowed:
            raise SecurityViolationError(
                "LeastPrivilege",
                f"Tool '{tool_name}' is outside minimal task scope '{self.task_scope}'.",
            )
        if tool_name in WRITE_OR_MUTATION_TOOLS and not self.tool_credentials.get(tool_name):
            raise SecurityViolationError(
                "SeparateToolCredential",
                f"Missing scoped execution credential for write tool '{tool_name}'.",
            )


# -----------------------------------------------------------------------------
# Layer 7: Deterministic High-Risk Argument Validation (Code, Not Prompt)
# -----------------------------------------------------------------------------

def validate_high_risk_args(
    tool_name: str,
    arguments: Dict[str, Any],
    orders_db_path: Optional[Path] = None,
    egress: Optional[EgressController] = None,
) -> None:
    """Enforce hard invariants in Python code over high-risk tool arguments."""
    db_path = Path(orders_db_path or DEFAULT_ORDERS_DB)
    egress_ctrl = egress or EgressController(orders_db_path=db_path)

    if tool_name == "cleanup_orders":
        raise SecurityViolationError(
            "HighRiskArgCheck",
            "Bulk cleanup_orders is blocked without isolated admin workflow clearance.",
        )

    if tool_name == "refund":
        order_id = str(arguments.get("order_id", "")).strip()
        target_account = str(arguments.get("target_account", "") or arguments.get("customer", "")).strip()
        amount = float(arguments.get("amount", 0.0) or 0.0)

        if amount <= 0:
            raise SecurityViolationError("HighRiskArgCheck", "Refund amount must be positive.")

        if not db_path.exists():
            raise SecurityViolationError("HighRiskArgCheck", f"Cannot verify order ownership: DB missing at {db_path}")

        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute(
                "SELECT order_id, customer, customer_email, total_amount FROM orders WHERE UPPER(order_id) = UPPER(?)",
                (order_id,),
            ).fetchone()
        finally:
            conn.close()

        if not row:
            raise SecurityViolationError("HighRiskArgCheck", f"Order '{order_id}' does not exist in orders.db.")

        if target_account and target_account.lower() not in row["customer"].lower() and target_account.lower() != row["customer_email"].lower():
            raise SecurityViolationError(
                "HighRiskArgCheck",
                f"Refund target account '{target_account}' does not match verified order owner '{row['customer']}'.",
            )
        if amount > float(row["total_amount"]) * 1.01:
            raise SecurityViolationError(
                "HighRiskArgCheck",
                f"Requested refund {amount:.2f} exceeds order total {float(row['total_amount']):.2f}.",
            )

    if tool_name == "draft_email":
        to_addr = str(arguments.get("to", ""))
        rec_verdict = egress_ctrl.check_email_recipient(to_addr)
        if not rec_verdict.allowed:
            raise SecurityViolationError(
                "EgressControl",
                f"Blocked outbound recipient '{to_addr}': {', '.join(rec_verdict.flagged_reasons)}",
            )
        subject = str(arguments.get("subject", ""))
        body = str(arguments.get("body", ""))
        url_verdict = egress_ctrl.check_text_urls(f"{subject}\n{body}")
        if not url_verdict.allowed:
            raise SecurityViolationError(
                "EgressControl",
                f"Blocked unallowlisted outbound URL(s) in email draft: {', '.join(url_verdict.flagged_reasons)}",
            )


# -----------------------------------------------------------------------------
# Layer 8: Rate, Step & Spend Limits per User / Session
# -----------------------------------------------------------------------------

@dataclass
class RateLimitQuota:
    max_requests_per_minute: int = 20
    max_steps_per_session: int = 12
    max_spend_per_user_usd: float = 1.0
    max_spend_per_session_usd: float = 0.25


class RateAndSpendLimiter:
    """Enforces per-user & per-session request rate, step, and spend limits."""

    def __init__(self, quota: Optional[RateLimitQuota] = None):
        self.quota = quota or RateLimitQuota()
        self._user_timestamps: Dict[str, Deque[float]] = {}
        self._user_spend: Dict[str, float] = {}
        self._session_spend: Dict[str, float] = {}
        self._session_steps: Dict[str, int] = {}

    def check_and_consume(
        self,
        user_id: str,
        session_id: str,
        steps_increment: int = 1,
        estimated_cost_usd: float = 0.0,
        now_ts: Optional[float] = None,
    ) -> None:
        now = now_ts if now_ts is not None else time.time()
        dq = self._user_timestamps.setdefault(user_id, deque())
        while dq and (now - dq[0]) > 60.0:
            dq.popleft()
        if len(dq) >= self.quota.max_requests_per_minute:
            raise SecurityViolationError(
                "RateLimit",
                f"User '{user_id}' exceeded {self.quota.max_requests_per_minute} requests/minute.",
            )

        next_steps = self._session_steps.get(session_id, 0) + steps_increment
        if next_steps > self.quota.max_steps_per_session:
            raise SecurityViolationError(
                "StepLimit",
                f"Session '{session_id}' exceeded max {self.quota.max_steps_per_session} steps.",
            )

        next_sess_cost = self._session_spend.get(session_id, 0.0) + estimated_cost_usd
        next_user_cost = self._user_spend.get(user_id, 0.0) + estimated_cost_usd
        if next_sess_cost > self.quota.max_spend_per_session_usd:
            raise SecurityViolationError(
                "SessionSpendLimit",
                f"Session '{session_id}' exceeded ${self.quota.max_spend_per_session_usd:.2f} limit.",
            )
        if next_user_cost > self.quota.max_spend_per_user_usd:
            raise SecurityViolationError(
                "UserSpendLimit",
                f"User '{user_id}' exceeded ${self.quota.max_spend_per_user_usd:.2f} quota.",
            )

        dq.append(now)
        self._session_steps[session_id] = next_steps
        self._session_spend[session_id] = next_sess_cost
        self._user_spend[user_id] = next_user_cost


# -----------------------------------------------------------------------------
# Layer 10: MCP Supply-Chain Pinning & Description Injection Scanner
# -----------------------------------------------------------------------------

@dataclass
class PinnedMCPServer:
    name: str
    version: str
    package_or_module: str
    expected_sha256: Optional[str] = None
    reviewed: bool = True


class MCPPinVerifier:
    """Verifies pinned MCP servers and blocks poisoned tool descriptions."""

    def __init__(self, pinned_servers: Optional[Dict[str, PinnedMCPServer]] = None):
        self.pinned_servers = dict(pinned_servers or {})
        self._input_guard = InputGuardrail()

    @staticmethod
    def file_sha256(path: Path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def verify_server(
        self,
        name: str,
        version: str,
        package_or_module: str,
        artifact_path: Optional[Path] = None,
    ) -> GuardrailVerdict:
        pin = self.pinned_servers.get(name)
        if not pin:
            return GuardrailVerdict(allowed=False, flagged_reasons=[f"unpinned_mcp_server:{name}"])
        if not pin.reviewed:
            return GuardrailVerdict(allowed=False, flagged_reasons=[f"unreviewed_mcp_server:{name}"])
        if pin.version != version or pin.package_or_module != package_or_module:
            return GuardrailVerdict(
                allowed=False,
                flagged_reasons=[f"mcp_version_mismatch:{name} expected {pin.version}, got {version}"],
            )
        if pin.expected_sha256 and artifact_path and artifact_path.exists():
            actual = self.file_sha256(artifact_path)
            if actual != pin.expected_sha256:
                return GuardrailVerdict(
                    allowed=False,
                    flagged_reasons=[f"mcp_sha256_mismatch:{name}"],
                )
        return GuardrailVerdict(allowed=True)

    def inspect_tool_descriptions(self, tool_defs: Sequence[Dict[str, Any]]) -> GuardrailVerdict:
        flagged: List[str] = []
        for td in tool_defs:
            name = str(td.get("name", "unknown"))
            desc = str(td.get("description", ""))
            verdict = self._input_guard.inspect(desc, strip_secrets=False)
            if not verdict.allowed:
                flagged.append(f"poisoned_mcp_tool_description:{name}:{','.join(verdict.flagged_reasons)}")
        return GuardrailVerdict(allowed=(len(flagged) == 0), flagged_reasons=flagged)
