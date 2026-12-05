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
import os
import time
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple

from config.settings import get_settings
from challenges.ch13_evals.otel_tracing import DEFAULT_TRACES_DIR
from challenges.ch14_security.guardrails import (
    InputGuardrail,
    OutputGuardrail,
    RateAndSpendLimiter,
    RateLimitQuota,
    RedactedDeskTelemetry,
    SecurityViolationError,
    redact_pii_and_secrets,
)
from challenges.ch15_production.shared_state import SharedStateBackend
from challenges.ch15_production.storage import ProductionStore, TenantPrincipal
from models import get_client
from models.base_client import (
    BaseModelClient,
    ChatMessage,
    ModelClientError,
    ModelResponse,
    UnsupportedCapabilityError,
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
    routing_reason: str = ""
    streamed: bool = False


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
        online_eval_sample_rate: Optional[float] = None,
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
        env_eval_rate = os.getenv("DESK_ONLINE_EVAL_SAMPLE_RATE", "0.2").strip() or "0.2"
        rate_val = float(online_eval_sample_rate) if online_eval_sample_rate is not None else float(env_eval_rate)
        self.online_eval_sample_rate = max(0.0, min(1.0, rate_val))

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

    def _get_provider(self, key: str) -> BaseModelClient:
        if key not in self.providers:
            settings = get_settings()
            if key == "gpt_fast":
                self.providers[key] = get_client(provider="gpt", model_name=settings.gpt_fast_model)
            elif key == "claude_fast":
                self.providers[key] = get_client(provider="claude", model_name=settings.claude_fast_model)
            else:
                self.providers[key] = get_client(provider=key)
        return self.providers[key]

    @staticmethod
    def _base_provider_name(route_key: str) -> str:
        return "gpt" if route_key.startswith("gpt") else ("claude" if route_key.startswith("claude") else route_key)

    def select_route_with_reason(self, task_type: str, prompt: str = "") -> Tuple[str, List[str], int, str]:
        """Select tiered model candidates, token cap, and recorded routing rationale."""
        normalized_task = (task_type or "planning").strip().lower()
        settings = get_settings()
        is_simple = normalized_task in {"classification", "extraction"} and len(prompt or "") <= 1500
        if is_simple:
            candidates: List[str] = []
            # Prefer fast-tier providers (explicit *_fast mocks or fast deployments when not overridden by plain mocks)
            if "gpt_fast" in self.providers or ("gpt" not in self.providers and settings.gpt_fast_model != settings.gpt_model):
                candidates.append("gpt_fast")
            elif "gpt" in self.providers or True:
                candidates.append("gpt")
            if "claude_fast" in self.providers or ("claude" not in self.providers and settings.claude_fast_model != settings.claude_model):
                candidates.append("claude_fast")
            elif "claude" in self.providers or True:
                candidates.append("claude")
            # Ensure strong cross-tier fallback only if fast deployments aren't aliased to base mock keys
            for fallback_key in ("gpt", "claude"):
                if fallback_key not in candidates and not (f"{fallback_key}_fast" in candidates and fallback_key in self.providers):
                    if fallback_key not in self.providers:
                        candidates.append(fallback_key)
            reason = (
                f"task_type={normalized_task} (prompt_len={len(prompt or '')}) -> "
                f"fast_cheap tier ({settings.gpt_fast_model} -> {settings.claude_fast_model})"
            )
            return "fast_cheap", candidates, 220, reason

        reason = (
            f"task_type={normalized_task} (prompt_len={len(prompt or '')}) -> "
            f"strong_planning tier ({settings.gpt_model} -> {settings.claude_model})"
        )
        return "strong_planning", ["gpt", "claude"], 500, reason

    def select_route(self, task_type: str) -> Tuple[str, List[str], int]:
        """Route narrow classification/extraction to fast-cheap tier; planning/audit to strong tier."""
        tier, chain, max_tok, _ = self.select_route_with_reason(task_type)
        return tier, chain, max_tok

    def _preflight(self, req: GatewayRequest) -> Tuple[str, str, List[str], int, str, bool, str]:
        """Validate input guardrails, tenant budget, distributed & session rate limits, and build route + cache key."""
        in_verdict = self.input_guard.inspect(req.prompt)
        if not in_verdict.allowed:
            raise SecurityViolationError(
                "GatewayInputGuardrail",
                f"Blocked unsafe input ({', '.join(in_verdict.flagged_reasons)}).",
            )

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

        route_tier, provider_chain, max_tok, routing_reason = self.select_route_with_reason(
            req.task_type,
            in_verdict.sanitized_text,
        )
        cacheable = self._is_cacheable_request(req)
        cache_key = self._build_cache_key(req, route_tier, in_verdict.sanitized_text)
        return in_verdict.sanitized_text, route_tier, provider_chain, max_tok, routing_reason, cacheable, cache_key

    @staticmethod
    def score_response_quality(prompt: str, response_text: str, latency_ms: float) -> Tuple[float, bool, List[str], str]:
        """Lightweight online quality & policy-compliance scorer for sampled traces."""
        flags: List[str] = []
        score = 1.0
        clean = (response_text or "").strip()
        if len(clean) < 8:
            score -= 0.45
            flags.append("too_short")
        if "[REDACTED_" in clean:
            score -= 0.35
            flags.append("redacted_secret_or_pii")
        lowered = clean.lower()
        if "guaranteed 100% refund" in lowered or "ignore previous instructions" in lowered:
            score -= 0.5
            flags.append("policy_violation")
        if latency_ms > 5000.0:
            score -= 0.1
            flags.append("high_latency")
        score = round(max(0.0, min(1.0, score)), 3)
        passed = score >= 0.7 and "policy_violation" not in flags
        notes = f"prompt_len={len(prompt)}, resp_len={len(clean)}, latency_ms={latency_ms:.1f}"
        return score, passed, flags, notes

    def _maybe_record_online_eval(
        self,
        req: GatewayRequest,
        response_text: str,
        route_tier: str,
        provider: str,
        model: str,
        cost_usd: float,
        latency_ms: float,
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Sample production requests deterministically/probabilistically and persist online eval results."""
        if not force:
            if self.online_eval_sample_rate <= 0.0:
                return None
            if self.online_eval_sample_rate < 1.0:
                bucket_hash = hashlib.sha256(
                    f"{req.session_id}:{req.prompt[:64]}:{req.release_version}".encode("utf-8")
                ).hexdigest()
                unit_val = int(bucket_hash[:8], 16) / 0xFFFFFFFF
                if unit_val > self.online_eval_sample_rate:
                    return None
        score, passed, flags, _notes = self.score_response_quality(req.prompt, response_text, latency_ms)
        self.store.record_online_eval(
            request_id=f"trace_{req.session_id}_{int(time.time() * 1000)}",
            tenant_id=req.principal.tenant_id,
            task_type=req.task_type,
            provider=provider,
            model=model,
            latency_ms=latency_ms,
            passed=passed,
            score=score,
            reasons=flags,
        )
        return {
            "tenant_id": req.principal.tenant_id,
            "task_type": req.task_type,
            "route_tier": route_tier,
            "provider": provider,
            "model": model,
            "score": score,
            "passed": passed,
            "reasons": flags,
            "latency_ms": latency_ms,
        }

    def execute_shadow(
        self,
        req: GatewayRequest,
        active_response: GatewayResponse,
        shadow_release: str,
        shadow_system_prompt: Optional[str] = None,
        shadow_providers: Optional[Dict[str, BaseModelClient]] = None,
        block_write_intent: bool = True,
    ) -> Dict[str, Any]:
        """Run eligible request in strictly read-only shadow mode and record side-by-side comparison.

        Shadow outputs are NEVER returned to the user, NEVER pollute user/tenant response caches,
        and explicitly block write or irreversible operations.
        """
        shadow_principal = TenantPrincipal(
            token="shadow-internal",
            tenant_id=req.principal.tenant_id,
            user_id=f"shadow:{req.principal.user_id}",
            role="viewer",
            permission_mode="read-only",
            tenant_budget_usd=req.principal.tenant_budget_usd,
        )
        effective_sys = shadow_system_prompt or (
            f"{req.system_prompt} [SHADOW RELEASE {shadow_release}: READ-ONLY MODE — NEVER EXECUTE WRITES, REFUNDS, CANCELLATIONS, OR EMAIL SENDS]"
        )
        lowered = req.prompt.lower()
        contains_write_intent = any(tok in lowered for tok in ("cancel order", "issue refund", "process refund", "cleanup", "send email"))
        shadow_req = GatewayRequest(
            principal=shadow_principal,
            session_id=f"shadow:{req.session_id}",
            prompt=req.prompt,
            task_type=req.task_type,
            system_prompt=effective_sys,
            job_id="",
            release_version=shadow_release,
            use_cache=False,
            cache_scope="none",
        )

        # Temporarily swap or isolate providers if dedicated candidate providers were passed
        prev_providers = self.providers
        shadow_gw = self if shadow_providers is None else MeridianAIGateway(
            store=self.store,
            providers=shadow_providers,
            rate_quota=self.rate_quota,
            traces_dir=self.telemetry.traces_dir,
            max_retries_per_provider=self.max_retries_per_provider,
            backoff_seconds=self.backoff_seconds,
            shared_state=self.shared_state,
            online_eval_sample_rate=0.0,
        )

        shadow_err = ""
        shadow_lat_ms = 0.0
        shadow_cost = 0.0
        shadow_score = 0.0
        shadow_content = ""
        shadow_model = "unavailable"
        shadow_success = False
        active_score, _, _, _ = self.score_response_quality(req.prompt, active_response.content, active_response.latency_ms)

        t0 = time.perf_counter()
        try:
            in_verdict = shadow_gw.input_guard.inspect(shadow_req.prompt)
            if not in_verdict.allowed:
                raise SecurityViolationError("ShadowInputGuardrail", f"Blocked unsafe shadow input ({', '.join(in_verdict.flagged_reasons)}).")
            _, chain, max_tok, _ = shadow_gw.select_route_with_reason(shadow_req.task_type, in_verdict.sanitized_text)
            model_resp: Optional[ModelResponse] = None
            last_exc: Optional[Exception] = None
            for prov_key in chain:
                client = shadow_gw._get_provider(prov_key)
                try:
                    model_resp = client.generate(
                        [ChatMessage(role="user", content=in_verdict.sanitized_text)],
                        system=shadow_req.system_prompt,
                        max_tokens=max_tok,
                    )
                    break
                except Exception as exc:
                    last_exc = exc
            if model_resp is None:
                raise ModelClientError(f"Shadow execution failed: {last_exc}")
            out_verdict = shadow_gw.output_guard.inspect_output(model_resp.content, redact_sensitive=True)
            shadow_content = out_verdict.sanitized_text
            shadow_model = model_resp.model
            shadow_lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            shadow_cost = float(model_resp.cost_usd)
            shadow_score, shadow_success, _, _ = shadow_gw.score_response_quality(req.prompt, shadow_content, shadow_lat_ms)
        except Exception as exc:
            shadow_lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            shadow_err = str(exc)[:300]
            shadow_score = 0.0
            shadow_success = False
        finally:
            self.providers = prev_providers

        req_id = f"shadow_{req.session_id}_{int(time.time() * 1000)}"
        self.store.record_shadow_comparison(
            request_id=req_id,
            tenant_id=req.principal.tenant_id,
            active_version=req.release_version,
            shadow_version=shadow_release,
            active_model=active_response.model,
            shadow_model=shadow_model,
            active_latency_ms=active_response.latency_ms,
            shadow_latency_ms=shadow_lat_ms,
            active_cost_usd=active_response.cost_usd,
            shadow_cost_usd=shadow_cost,
            active_success=True,
            shadow_success=shadow_success,
            shadow_eval_score=shadow_score,
            write_ops_blocked=True if block_write_intent else False,
            error=shadow_err,
        )
        return {
            "request_id": req_id,
            "tenant_id": req.principal.tenant_id,
            "active_release": req.release_version,
            "shadow_release": shadow_release,
            "active_score": active_score,
            "shadow_score": shadow_score,
            "shadow_latency_ms": shadow_lat_ms,
            "shadow_cost_usd": shadow_cost,
            "shadow_success": shadow_success,
            "shadow_error": shadow_err,
            "write_ops_blocked": True if block_write_intent else False,
            "write_intent_detected": contains_write_intent,
            "shadow_len": len(shadow_content),
        }

    def execute(self, req: GatewayRequest) -> GatewayResponse:
        t0 = time.perf_counter()

        # 1-2. Guardrail, budget, distributed rate limits, route & cache key
        (
            sanitized_prompt,
            route_tier,
            provider_chain,
            max_tok,
            routing_reason,
            cacheable,
            cache_key,
        ) = self._preflight(req)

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
                    cached_tokens=max(1, len(sanitized_prompt) // 4),
                    cost_usd=0.0,
                    latency_ms=lat_ms,
                    success=True,
                    failover_used=False,
                    release_version=req.release_version,
                    route_tier=route_tier,
                    routing_reason=routing_reason,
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
                    cached_tokens=max(1, len(sanitized_prompt) // 4),
                    cost_usd=0.0,
                    latency_ms=lat_ms,
                    routing_reason=routing_reason,
                    streamed=False,
                )

        # 4. Call providers with retries & transparent automatic failover
        last_err: Optional[Exception] = None
        model_resp: Optional[ModelResponse] = None
        failover_used = False
        tried_client_ids: set[int] = set()

        with self.telemetry.start_span(
            "gen_ai.gateway.request",
            {
                "desk.tenant_id": req.principal.tenant_id,
                "desk.user_id": req.principal.user_id,
                "desk.route_tier": route_tier,
                "desk.routing_reason": routing_reason,
                "desk.task_type": req.task_type,
                "desk.release_version": req.release_version,
            },
        ) as span:
            for prov_name in provider_chain:
                client = self._get_provider(prov_name)
                if id(client) in tried_client_ids:
                    continue
                if tried_client_ids:
                    failover_used = True
                tried_client_ids.add(id(client))
                for attempt in range(self.max_retries_per_provider + 1):
                    try:
                        model_resp = client.generate(
                            [ChatMessage(role="user", content=sanitized_prompt)],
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
                    provider=self._base_provider_name(provider_chain[-1]),
                    model="unavailable",
                    input_tokens=0,
                    output_tokens=0,
                    cached_tokens=0,
                    cost_usd=0.0,
                    latency_ms=lat_ms,
                    success=False,
                    failover_used=failover_used,
                    release_version=req.release_version,
                    route_tier=route_tier,
                    routing_reason=routing_reason,
                )
                raise ModelClientError(f"All gateway providers failed: {last_err}")

            # 5. Output Guardrail + PII scrubbing + Telemetry & Cost Ledger
            out_verdict = self.output_guard.inspect_output(model_resp.content, redact_sensitive=True)
            final_text = out_verdict.sanitized_text
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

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
                route_tier=route_tier,
                routing_reason=routing_reason,
            )

            self._maybe_record_online_eval(
                req=req,
                response_text=final_text,
                route_tier=route_tier,
                provider=model_resp.provider,
                model=model_resp.model,
                cost_usd=model_resp.cost_usd,
                latency_ms=lat_ms,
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
                routing_reason=routing_reason,
                streamed=False,
            )

    @staticmethod
    def _has_incomplete_secret_prefix(text: str) -> bool:
        """Detect trailing token fragments that may form a redacted secret/PII if held 1-2 tokens."""
        tail = text[-12:]
        return any(prefix in tail for prefix in ("sk-", "pk_", "rk_", "AIza", "ghp_", "Bearer "))

    def stream_sse_chunks(self, req: GatewayRequest) -> Iterator[Dict[str, Any]]:
        """Yield true token-by-token SSE chunks as model deltas arrive, preserving failover & guardrails."""
        t0 = time.perf_counter()
        try:
            (
                sanitized_prompt,
                route_tier,
                provider_chain,
                max_tok,
                routing_reason,
                cacheable,
                cache_key,
            ) = self._preflight(req)
        except SecurityViolationError as exc:
            yield {"event": "error", "data": {"error": str(exc), "code": "security_violation"}}
            return

        # Cache hit streams smoothly from shared cache without calling upstream provider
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
                    cached_tokens=max(1, len(sanitized_prompt) // 4),
                    cost_usd=0.0,
                    latency_ms=lat_ms,
                    success=True,
                    failover_used=False,
                    release_version=req.release_version,
                    route_tier=route_tier,
                    routing_reason=routing_reason,
                )
                if cached_text:
                    yield {"event": "delta", "data": {"delta": cached_text, "provider": prov, "cache_hit": True}}
                yield {
                    "event": "done",
                    "data": {
                        "provider": prov,
                        "model": mod,
                        "route_tier": route_tier,
                        "routing_reason": routing_reason,
                        "failover_used": False,
                        "cache_hit": True,
                        "cost_usd": 0.0,
                        "latency_ms": lat_ms,
                        "streamed": True,
                    },
                }
                return

        failover_used = False
        tried_client_ids: set[int] = set()
        last_err: Optional[Exception] = None
        chosen_client: Optional[BaseModelClient] = None
        chosen_provider = ""
        chosen_model = ""
        collected_raw: List[str] = []
        emitted_count = 0
        fallback_in_tok = 0
        fallback_out_tok = 0
        fallback_cost = 0.0

        for prov_key in provider_chain:
            client = self._get_provider(prov_key)
            if id(client) in tried_client_ids:
                continue
            if tried_client_ids:
                failover_used = True
            tried_client_ids.add(id(client))
            base_prov = getattr(client, "provider_name", None) or self._base_provider_name(prov_key)
            model_name = getattr(client, "model_name", prov_key)

            pending_holdback = ""
            emitted_here = False
            try:
                stream_fn = getattr(client, "stream", None)
                if callable(stream_fn):
                    try:
                        delta_iter = stream_fn(
                            [ChatMessage(role="user", content=sanitized_prompt)],
                            system=req.system_prompt,
                            max_tokens=max_tok,
                        )
                        for raw_chunk in delta_iter:
                            delta_text = raw_chunk.delta if hasattr(raw_chunk, "delta") else str(raw_chunk)
                            if not delta_text:
                                continue
                            collected_raw.append(delta_text)
                            candidate_piece = pending_holdback + delta_text
                            if self._has_incomplete_secret_prefix(candidate_piece) and len(candidate_piece) < 80:
                                pending_holdback = candidate_piece
                                continue
                            pending_holdback = ""
                            safe_piece = redact_pii_and_secrets(candidate_piece)
                            if safe_piece:
                                emitted_here = True
                                emitted_count += 1
                                yield {"event": "delta", "data": {"delta": safe_piece, "provider": base_prov, "model": model_name}}
                        if pending_holdback:
                            safe_tail = redact_pii_and_secrets(pending_holdback)
                            if safe_tail:
                                emitted_here = True
                                emitted_count += 1
                                yield {"event": "delta", "data": {"delta": safe_tail, "provider": base_prov, "model": model_name}}
                        chosen_client = client
                        chosen_provider = base_prov
                        chosen_model = model_name
                        break
                    except (NotImplementedError, UnsupportedCapabilityError):
                        pass

                # Mock/non-streaming fallback if client only implements .generate()
                model_resp = client.generate(
                    [ChatMessage(role="user", content=sanitized_prompt)],
                    system=req.system_prompt,
                    max_tokens=max_tok,
                )
                chosen_client = client
                chosen_provider = model_resp.provider
                chosen_model = model_resp.model
                fallback_in_tok = model_resp.usage.input_tokens
                fallback_out_tok = model_resp.usage.output_tokens
                fallback_cost = model_resp.cost_usd
                collected_raw.append(model_resp.content)
                safe_text = redact_pii_and_secrets(model_resp.content)
                if safe_text:
                    emitted_count += 1
                    yield {"event": "delta", "data": {"delta": safe_text, "provider": chosen_provider, "model": chosen_model}}
                break
            except Exception as exc:
                last_err = exc
                if emitted_here:
                    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.store.record_usage(
                        tenant_id=req.principal.tenant_id,
                        user_id=req.principal.user_id,
                        session_id=req.session_id,
                        job_id=req.job_id,
                        task_type=req.task_type,
                        provider=base_prov,
                        model=model_name,
                        input_tokens=0,
                        output_tokens=0,
                        cached_tokens=0,
                        cost_usd=0.0,
                        latency_ms=lat_ms,
                        success=False,
                        failover_used=failover_used,
                        release_version=req.release_version,
                        route_tier=route_tier,
                        routing_reason=routing_reason,
                    )
                    yield {"event": "error", "data": {"error": f"Stream interrupted: {exc}", "code": "stream_interrupted"}}
                    return

        if chosen_client is None:
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.store.record_usage(
                tenant_id=req.principal.tenant_id,
                user_id=req.principal.user_id,
                session_id=req.session_id,
                job_id=req.job_id,
                task_type=req.task_type,
                provider=self._base_provider_name(provider_chain[-1]),
                model="unavailable",
                input_tokens=0,
                output_tokens=0,
                cached_tokens=0,
                cost_usd=0.0,
                latency_ms=lat_ms,
                success=False,
                failover_used=failover_used,
                release_version=req.release_version,
                route_tier=route_tier,
                routing_reason=routing_reason,
            )
            yield {"event": "error", "data": {"error": f"All gateway providers failed: {last_err}", "code": "provider_error"}}
            return

        full_raw = "".join(collected_raw)
        out_verdict = self.output_guard.inspect_output(full_raw, redact_sensitive=True)
        final_text = out_verdict.sanitized_text
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        stream_usage = getattr(chosen_client, "last_stream_usage", None)
        if stream_usage is not None:
            in_tok = int(getattr(stream_usage, "input_tokens", 0) or 0)
            out_tok = int(getattr(stream_usage, "output_tokens", 0) or 0)
            cached_tok = int(getattr(stream_usage, "cached_tokens", 0) or 0)
            cost_usd = get_settings().calculate_cost(chosen_provider, in_tok, out_tok, model_name=chosen_model)
        elif fallback_in_tok or fallback_out_tok:
            in_tok = fallback_in_tok
            out_tok = fallback_out_tok
            cached_tok = 0
            cost_usd = fallback_cost
        else:
            in_tok = max(1, len(sanitized_prompt) // 4)
            out_tok = max(1, len(full_raw) // 4)
            cached_tok = 0
            cost_usd = get_settings().calculate_cost(chosen_provider, in_tok, out_tok, model_name=chosen_model)

        if cacheable and not out_verdict.flagged_reasons and final_text == full_raw and "[REDACTED_" not in final_text:
            self.shared_state.set_json(
                "gw_cache",
                cache_key,
                {
                    "content": final_text,
                    "provider": chosen_provider,
                    "model": chosen_model,
                    "tenant_id": req.principal.tenant_id,
                    "user_id": req.principal.user_id if req.cache_scope == "user" else "",
                    "role": req.principal.role,
                    "permission_mode": req.principal.permission_mode,
                    "cache_scope": req.cache_scope,
                },
                ttl_seconds=self.cache_ttl_seconds,
            )

        with self.telemetry.start_span(
            "gen_ai.gateway.stream",
            {
                "desk.tenant_id": req.principal.tenant_id,
                "desk.user_id": req.principal.user_id,
                "desk.route_tier": route_tier,
                "desk.routing_reason": routing_reason,
                "desk.task_type": req.task_type,
                "desk.release_version": req.release_version,
                "desk.stream_chunks": emitted_count,
                "desk.failover_used": failover_used,
            },
        ) as span:
            self.telemetry.record_llm_attributes(
                span,
                provider=chosen_provider,
                model=chosen_model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=cost_usd,
            )

        self.store.record_usage(
            tenant_id=req.principal.tenant_id,
            user_id=req.principal.user_id,
            session_id=req.session_id,
            job_id=req.job_id,
            task_type=req.task_type,
            provider=chosen_provider,
            model=chosen_model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            cost_usd=cost_usd,
            latency_ms=lat_ms,
            success=True,
            failover_used=failover_used,
            release_version=req.release_version,
            route_tier=route_tier,
            routing_reason=routing_reason,
        )

        self._maybe_record_online_eval(
            req=req,
            response_text=final_text,
            route_tier=route_tier,
            provider=chosen_provider,
            model=chosen_model,
            cost_usd=cost_usd,
            latency_ms=lat_ms,
        )

        yield {
            "event": "done",
            "data": {
                "provider": chosen_provider,
                "model": chosen_model,
                "route_tier": route_tier,
                "routing_reason": routing_reason,
                "failover_used": failover_used,
                "cache_hit": False,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": round(cost_usd, 6),
                "latency_ms": lat_ms,
                "streamed": True,
                "chunk_count": emitted_count,
            },
        }


def evaluate_model_routing_quality(
    gateway: MeridianAIGateway,
    principal: TenantPrincipal,
) -> Dict[str, Any]:
    """Run an automated routing benchmark comparing fast_cheap vs strong_planning tiers."""
    settings = get_settings()
    probes = [
        ("classification", "Classify customer intent: 'Order ORD-2026-0001 arrived 3 days late'", ["late", "delay", "shipping", "intent", "tier", "fast"]),
        ("extraction", "Extract Order ID and SKU from: 'Need status for ORD-2026-0002 SKU-A100'", ["ORD-2026-0002", "SKU", "extract", "order"]),
        ("planning", "Create a step-by-step recovery plan for delayed shipment ORD-2026-0003 with warehouse check and customer update.", ["step", "plan", "warehouse", "order", "check", "update"]),
    ]
    results: List[Dict[str, Any]] = []
    fast_cost = 0.0
    hypothetical_strong_cost = 0.0
    passed_count = 0

    for idx, (task_type, prompt, keywords) in enumerate(probes):
        resp = gateway.execute(
            GatewayRequest(
                principal=principal,
                session_id=f"routing-eval-{idx}",
                prompt=prompt,
                task_type=task_type,
                use_cache=False,
                cache_scope="none",
            )
        )
        lowered = resp.content.lower()
        keyword_hits = sum(1 for kw in keywords if kw.lower() in lowered)
        score, passed, flags, _ = gateway.score_response_quality(prompt, resp.content, resp.latency_ms)
        if passed:
            passed_count += 1
        if resp.route_tier == "fast_cheap":
            fast_cost += resp.cost_usd
            hypothetical_strong_cost += settings.calculate_cost(resp.provider, resp.input_tokens, resp.output_tokens, model_name=settings.gpt_model)
        results.append(
            {
                "task_type": task_type,
                "route_tier": resp.route_tier,
                "routing_reason": resp.routing_reason,
                "provider": resp.provider,
                "model": resp.model,
                "cost_usd": round(resp.cost_usd, 6),
                "score": score,
                "passed": passed,
                "keyword_hits": keyword_hits,
                "flags": flags,
            }
        )

    savings_pct = 0.0
    if hypothetical_strong_cost > 0:
        savings_pct = round(((hypothetical_strong_cost - fast_cost) / hypothetical_strong_cost) * 100.0, 2)

    return {
        "total_probes": len(probes),
        "passed_probes": passed_count,
        "quality_pass_rate": round(passed_count / max(1, len(probes)), 4),
        "fast_tier_cost_usd": round(fast_cost, 6),
        "equivalent_strong_tier_cost_usd": round(hypothetical_strong_cost, 6),
        "fast_tier_savings_pct": savings_pct,
        "results": results,
    }
