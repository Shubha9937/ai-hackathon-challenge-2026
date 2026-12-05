"""Custom Thin Production AI Gateway for Challenge 15.

Provides one unified gateway in front of multiple model providers (`gpt`, `claude`):
- Model Routing: fast/cheap tier for classification/extraction vs strong tier for planning/audit
- Automatic Provider Failover with retries & backoff (zero user-visible errors on provider outage)
- Per-User & Per-Tenant rate limits and spend budgets
- Response/Prefix caching & central PII-redacted OTel logging + cost attribution ledger
"""

from dataclasses import dataclass
import hashlib
import json
import time
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple

from challenges.ch13_evals.otel_tracing import DEFAULT_TRACES_DIR
from challenges.ch14_security.guardrails import (
    InputGuardrail,
    OutputGuardrail,
    RateAndSpendLimiter,
    RateLimitQuota,
    RedactedDeskTelemetry,
    SecurityViolationError,
)
from challenges.ch15_production.shared_state import SharedStateBackend
from challenges.ch15_production.storage import ProductionStore, TenantPrincipal
from models import get_client
from models.base_client import (
    BaseModelClient,
    ChatMessage,
    ModelClientError,
    ModelResponse,
)


@dataclass
class GatewayRequest:
    principal: TenantPrincipal
    session_id: str
    prompt: str
    task_type: str = "planning"  # "classification" | "extraction" | "planning" | "audit"
    system_prompt: str = "You are Meridian Supply Co.'s Desk production assistant."
    job_id: str = ""
    release_version: str = "v1.0.0"
    use_cache: bool = True
    cache_scope: Literal["none", "user", "tenant"] = "user"


@dataclass
class GatewayResponse:
    content: str
    provider: str
    model: str
    route_tier: str
    failover_used: bool
    cache_hit: bool
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    cost_usd: float
    latency_ms: float


class MeridianAIGateway:
    """Unified multi-provider gateway handling routing, failover, budgets, cache, and guardrails."""

    def __init__(
        self,
        store: ProductionStore,
        providers: Optional[Dict[str, BaseModelClient]] = None,
        rate_quota: Optional[RateLimitQuota] = None,
        traces_dir: Optional[Any] = None,
        max_retries_per_provider: int = 1,
        backoff_seconds: float = 0.02,
        shared_state: Optional[SharedStateBackend] = None,
        cache_ttl_seconds: int = 300,
    ):
        self.store = store
        self.providers: Dict[str, BaseModelClient] = dict(providers or {})
        self.rate_quota = rate_quota or RateLimitQuota(
            max_requests_per_minute=200,
            max_steps_per_session=50,
            max_spend_per_user_usd=10.0,
            max_spend_per_session_usd=5.0,
        )
        self.rate_limiter = RateAndSpendLimiter(quota=self.rate_quota)
        self.shared_state = shared_state or SharedStateBackend(sql_store=store)
        self.cache_ttl_seconds = max(1, int(cache_ttl_seconds))
        self.input_guard = InputGuardrail()
        self.output_guard = OutputGuardrail()
        self.telemetry = RedactedDeskTelemetry(run_id="prod_gateway", traces_dir=traces_dir or DEFAULT_TRACES_DIR)
        self.max_retries_per_provider = max_retries_per_provider
        self.backoff_seconds = backoff_seconds

    @staticmethod
    def _is_cacheable_request(req: GatewayRequest) -> bool:
        """Avoid caching responses for explicit opt-out or sensitive/transactional audit tasks."""
        if not req.use_cache or req.cache_scope == "none":
            return False
        return req.task_type not in {"audit", "refund_eval"}

    @staticmethod
    def _build_cache_key(req: GatewayRequest, route_tier: str, sanitized_prompt: str) -> str:
        """Build a tenant-, user-, and permission-scoped SHA-256 response cache key."""
        payload = {
            "tenant_id": req.principal.tenant_id,
            "user_id": req.principal.user_id if req.cache_scope == "user" else "",
            "role": req.principal.role,
            "permission_mode": req.principal.permission_mode,
            "cache_scope": req.cache_scope,
            "task_type": req.task_type,
            "route_tier": route_tier,
            "release_version": req.release_version,
            "system_prompt": req.system_prompt,
            "prompt": sanitized_prompt,
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _cache_entry_matches_principal(entry: Dict[str, Any], req: GatewayRequest) -> bool:
        """Verify stored cache entry matches requesting tenant, role, and permission scope."""
        if entry.get("tenant_id") != req.principal.tenant_id:
            return False
        if entry.get("role") != req.principal.role:
            return False
        if entry.get("permission_mode") != req.principal.permission_mode:
            return False
        if req.cache_scope == "user" and entry.get("user_id") != req.principal.user_id:
            return False
        return True

    def _get_provider(self, name: str) -> BaseModelClient:
        if name not in self.providers:
            self.providers[name] = get_client(provider=name)
        return self.providers[name]

    def select_route(self, task_type: str) -> Tuple[str, List[str], int]:
        """Route narrow classification/extraction to fast-cheap tier; planning/audit to strong tier."""
        if task_type in {"classification", "extraction"}:
            return "fast_cheap", ["gpt", "claude"], 180
        return "strong_planning", ["gpt", "claude"], 500

    def execute(self, req: GatewayRequest) -> GatewayResponse:
        t0 = time.perf_counter()

        # 1. Central Guardrail: input injection check
        in_verdict = self.input_guard.inspect(req.prompt)
        if not in_verdict.allowed:
            raise SecurityViolationError(
                "GatewayInputGuardrail",
                f"Blocked unsafe input ({', '.join(in_verdict.flagged_reasons)}).",
            )

        # 2. Tenant budget & distributed rate limit checks
        current_tenant_spend = self.store.get_tenant_spend(req.principal.tenant_id)
        if current_tenant_spend >= req.principal.tenant_budget_usd:
            raise SecurityViolationError(
                "TenantBudget",
                f"Tenant '{req.principal.tenant_id}' reached budget cap ${req.principal.tenant_budget_usd:.2f}.",
            )
        rate_bucket = f"user:{req.principal.tenant_id}:{req.principal.user_id}"
        dist_req_count = self.shared_state.incr_rate_window(rate_bucket, window_seconds=60)
        if dist_req_count > self.rate_quota.max_requests_per_minute:
            raise SecurityViolationError(
                "RateLimit",
                f"Rate limit exceeded for tenant '{req.principal.tenant_id}' ({dist_req_count}/min).",
            )
        self.rate_limiter.check_and_consume(req.principal.user_id, req.session_id, steps_increment=1, estimated_cost_usd=0.001)

        route_tier, provider_chain, max_tok = self.select_route(req.task_type)
        cacheable = self._is_cacheable_request(req)
        cache_key = self._build_cache_key(req, route_tier, in_verdict.sanitized_text)

        # 3. Scoped shared gateway response cache check
        if cacheable:
            cached_entry = self.shared_state.get_json("gw_cache", cache_key)
            if cached_entry and self._cache_entry_matches_principal(cached_entry, req):
                cached_text = str(cached_entry["content"])
                prov = str(cached_entry["provider"])
                mod = str(cached_entry["model"])
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self.store.record_usage(
                    tenant_id=req.principal.tenant_id,
                    user_id=req.principal.user_id,
                    session_id=req.session_id,
                    job_id=req.job_id,
                    task_type=req.task_type,
                    provider=prov,
                    model=mod,
                    input_tokens=0,
                    output_tokens=0,
                    cached_tokens=max(1, len(in_verdict.sanitized_text) // 4),
                    cost_usd=0.0,
                    latency_ms=lat_ms,
                    success=True,
                    failover_used=False,
                    release_version=req.release_version,
                )
                return GatewayResponse(
                    content=cached_text,
                    provider=prov,
                    model=mod,
                    route_tier=route_tier,
                    failover_used=False,
                    cache_hit=True,
                    input_tokens=0,
                    output_tokens=0,
                    cached_tokens=max(1, len(in_verdict.sanitized_text) // 4),
                    cost_usd=0.0,
                    latency_ms=lat_ms,
                )

        # 4. Call providers with retries & transparent automatic failover
        last_err: Optional[Exception] = None
        model_resp: Optional[ModelResponse] = None
        failover_used = False

        with self.telemetry.start_span(
            "gen_ai.gateway.request",
            {
                "desk.tenant_id": req.principal.tenant_id,
                "desk.user_id": req.principal.user_id,
                "desk.route_tier": route_tier,
                "desk.task_type": req.task_type,
                "desk.release_version": req.release_version,
            },
        ) as span:
            for idx, prov_name in enumerate(provider_chain):
                if idx > 0:
                    failover_used = True
                client = self._get_provider(prov_name)
                for attempt in range(self.max_retries_per_provider + 1):
                    try:
                        model_resp = client.generate(
                            [ChatMessage(role="user", content=in_verdict.sanitized_text)],
                            system=req.system_prompt,
                            max_tokens=max_tok,
                        )
                        break
                    except Exception as exc:
                        last_err = exc
                        if attempt < self.max_retries_per_provider:
                            time.sleep(self.backoff_seconds)
                if model_resp is not None:
                    break

            if model_resp is None:
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self.store.record_usage(
                    tenant_id=req.principal.tenant_id,
                    user_id=req.principal.user_id,
                    session_id=req.session_id,
                    job_id=req.job_id,
                    task_type=req.task_type,
                    provider=provider_chain[-1],
                    model="unavailable",
                    input_tokens=0,
                    output_tokens=0,
                    cached_tokens=0,
                    cost_usd=0.0,
                    latency_ms=lat_ms,
                    success=False,
                    failover_used=failover_used,
                    release_version=req.release_version,
                )
                raise ModelClientError(f"All gateway providers failed: {last_err}")

            # 5. Output Guardrail + PII scrubbing + Telemetry & Cost Ledger
            out_verdict = self.output_guard.inspect_output(model_resp.content, redact_sensitive=True)
            final_text = out_verdict.sanitized_text
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            # Never cache outputs that triggered guardrails, required PII/secret redaction, or audit tasks
            if cacheable and not out_verdict.flagged_reasons and final_text == model_resp.content and "[REDACTED_" not in final_text:
                self.shared_state.set_json(
                    "gw_cache",
                    cache_key,
                    {
                        "content": final_text,
                        "provider": model_resp.provider,
                        "model": model_resp.model,
                        "tenant_id": req.principal.tenant_id,
                        "user_id": req.principal.user_id if req.cache_scope == "user" else "",
                        "role": req.principal.role,
                        "permission_mode": req.principal.permission_mode,
                        "cache_scope": req.cache_scope,
                    },
                    ttl_seconds=self.cache_ttl_seconds,
                )

            span.set_attribute("gen_ai.system", model_resp.provider)
            span.set_attribute("gen_ai.request.model", model_resp.model)
            span.set_attribute("desk.failover_used", failover_used)
            self.telemetry.record_llm_attributes(
                span,
                provider=model_resp.provider,
                model=model_resp.model,
                input_tokens=model_resp.usage.input_tokens,
                output_tokens=model_resp.usage.output_tokens,
                cost_usd=model_resp.cost_usd,
            )

            self.store.record_usage(
                tenant_id=req.principal.tenant_id,
                user_id=req.principal.user_id,
                session_id=req.session_id,
                job_id=req.job_id,
                task_type=req.task_type,
                provider=model_resp.provider,
                model=model_resp.model,
                input_tokens=model_resp.usage.input_tokens,
                output_tokens=model_resp.usage.output_tokens,
                cached_tokens=getattr(model_resp.usage, "cached_tokens", 0) or 0,
                cost_usd=model_resp.cost_usd,
                latency_ms=lat_ms,
                success=True,
                failover_used=failover_used,
                release_version=req.release_version,
            )

            return GatewayResponse(
                content=final_text,
                provider=model_resp.provider,
                model=model_resp.model,
                route_tier=route_tier,
                failover_used=failover_used,
                cache_hit=False,
                input_tokens=model_resp.usage.input_tokens,
                output_tokens=model_resp.usage.output_tokens,
                cached_tokens=getattr(model_resp.usage, "cached_tokens", 0) or 0,
                cost_usd=model_resp.cost_usd,
                latency_ms=lat_ms,
            )

    def stream_sse_chunks(self, req: GatewayRequest) -> Iterator[Dict[str, Any]]:
        """Yield incremental SSE-ready chunks for real-time chat streaming."""
        res = self.execute(req)
        words = res.content.split(" ")
        chunk_size = max(1, len(words) // 4)
        for i in range(0, len(words), chunk_size):
            piece = " ".join(words[i : i + chunk_size])
            if i + chunk_size < len(words):
                piece += " "
            yield {"event": "delta", "data": {"delta": piece, "provider": res.provider}}
        yield {
            "event": "done",
            "data": {
                "provider": res.provider,
                "model": res.model,
                "route_tier": res.route_tier,
                "failover_used": res.failover_used,
                "cost_usd": res.cost_usd,
                "latency_ms": res.latency_ms,
            },
        }
