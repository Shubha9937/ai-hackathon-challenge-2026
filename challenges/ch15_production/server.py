"""Stateless Multi-Tenant API Service (SSE + Background Jobs + Webhooks + Admin UI) & Resumable Worker (Challenge 15)."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

import anyio
from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from challenges.ch14_security.guardrails import SecurityViolationError, redact_pii_and_secrets
from challenges.ch15_production.admin_ui import render_admin_html
from challenges.ch15_production.gateway import GatewayRequest, MeridianAIGateway
from challenges.ch15_production.release import ReleaseConfig, ReleaseManager
from challenges.ch15_production.shared_state import SharedStateBackend
from challenges.ch15_production.storage import ProductionStore, TenantPrincipal, _token_fingerprint, mask_user_id
from challenges.ch15_production.tenant_isolation import TenantIsolatedStores

SESSION_TTL_SECONDS = 3600
ALLOWED_HTTP_METHODS = frozenset({"GET", "POST", "HEAD", "OPTIONS"})
_SAFE_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _validate_session_id(raw_session_id: Optional[str]) -> str:
    """Validate client-supplied session_id against strict safe character allow-list."""
    if raw_session_id is None or raw_session_id == "":
        return f"sess_{uuid.uuid4().hex[:10]}"
    cleaned = str(raw_session_id).strip()
    if not cleaned or not _SAFE_SESSION_ID_RE.fullmatch(cleaned):
        raise ValueError("Invalid session_id: allowed characters are A-Z, a-z, 0-9, '-', '_' (max 64).")
    return cleaned


def resolve_session_workdir(workdirs_root: Path, directory_key: str) -> Path:
    """Resolve and strictly confine a worker directory inside workdirs_root."""
    clean = _validate_session_id(directory_key)
    root_resolved = Path(workdirs_root).resolve()
    candidate = (root_resolved / clean).resolve()
    if candidate == root_resolved or not str(candidate).startswith(str(root_resolved) + os.sep):
        raise ValueError("Session workdir escaped workdirs_root boundary.")
    return candidate


class _SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Enforce method allow-list and defensive HTTP security headers across all responses."""

    async def dispatch(self, request: Request, call_next):
        if request.method.upper() not in ALLOWED_HTTP_METHODS:
            return JSONResponse({"error": "Method not allowed"}, status_code=405)
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        return response

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_WORKDIRS_ROOT = BASE_DIR / "prod_store" / "workdirs"


class BackgroundJobWorker:
    """Stateless worker polling shared job store and resuming interrupted checkpoints."""

    def __init__(
        self,
        worker_id: str,
        store: ProductionStore,
        gateway: MeridianAIGateway,
        tenant_stores: TenantIsolatedStores,
        workdirs_root: Optional[Path] = None,
        step_delay_s: float = 0.01,
        lease_seconds: float = 30.0,
    ):
        self.worker_id = worker_id
        self.store = store
        self.gateway = gateway
        self.tenant_stores = tenant_stores
        env_wd = os.getenv("DESK_WORKDIRS_ROOT", "").strip()
        if workdirs_root is not None:
            resolved_wd = Path(workdirs_root)
        elif env_wd:
            resolved_wd = Path(env_wd)
        else:
            shared_dir = os.getenv("DESK_SHARED_DATA_DIR", "").strip()
            resolved_wd = (Path(shared_dir) / "workdirs") if shared_dir else DEFAULT_WORKDIRS_ROOT
        self.workdirs_root = resolved_wd
        self.workdirs_root.mkdir(parents=True, exist_ok=True)
        self.step_delay_s = step_delay_s
        self.lease_seconds = max(0.05, float(lease_seconds))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def process_one(
        self,
        fail_after_step: Optional[int] = None,
    ) -> Optional[str]:
        """Atomically claim one queued or lease-expired job, renew lease per step, and avoid duplicate side effects."""
        job = self.store.claim_next_unfinished_job(self.worker_id, lease_seconds=self.lease_seconds)
        if not job:
            return None

        job_id = job["job_id"]
        tenant_id = job["tenant_id"]
        session_id = job["session_id"]
        total_steps = int(job["total_steps"])
        start_step = int(job["checkpoint_step"]) + 1
        partial_state = json.loads(job.get("partial_state_json") or "{}")
        steps_completed = list(partial_state.get("steps_completed", []))
        existing_step_nums = {int(item["step"]) for item in steps_completed if isinstance(item, dict) and "step" in item}

        # Server-side UUID directory name (never trusts raw session_id as a path) + strict root check
        workdir_id = str(partial_state.get("workdir_id") or f"wd_{uuid.uuid4().hex}")
        partial_state["workdir_id"] = workdir_id
        sess_wd = resolve_session_workdir(self.workdirs_root, workdir_id)
        sess_wd.mkdir(parents=True, exist_ok=True)

        job_role = job.get("role") or "operator"
        job_perm = job.get("permission_mode") or "ask-on-write"
        principal = TenantPrincipal(
            token="worker_internal",
            user_id=job["user_id"],
            tenant_id=tenant_id,
            role=job_role,  # type: ignore[arg-type]
            permission_mode=job_perm,  # type: ignore[arg-type]
        )
        if not principal.can_write():
            self.store.fail_job(job_id, tenant_id, "Forbidden: read-only principal cannot execute background jobs.")
            return job_id

        try:
            for step in range(start_step, total_steps + 1):
                if self._stop_event.is_set():
                    return job_id

                # Heartbeat & lease fencing: abort immediately if another worker took over an expired lease
                if not self.store.renew_job_lease(job_id, self.worker_id, lease_seconds=self.lease_seconds):
                    return job_id

                if self.step_delay_s > 0:
                    time.sleep(self.step_delay_s)

                # Pause cleanly for approval webhook when task requests manager sign-off
                if step == 2 and "requires_approval" in job["task"].lower() and not partial_state.get("approved"):
                    partial_state["steps_completed"] = steps_completed
                    self.store.update_job_progress(job_id, tenant_id, step - 1, partial_state)
                    self.store.pause_job_for_approval(
                        job_id,
                        tenant_id,
                        {**partial_state, "reason": "Awaiting webhook approval", "step_paused": step},
                    )
                    return job_id

                # Idempotency fence for job steps with external or state side effects
                effect_key = f"{job_id}:step:{step}"
                existing_effect = self.store.get_step_side_effect(effect_key)
                if existing_effect is not None:
                    step_record = dict(existing_effect)
                else:
                    gw_resp = self.gateway.execute(
                        GatewayRequest(
                            principal=principal,
                            session_id=session_id,
                            prompt=f"Job {job_id} step {step}/{total_steps}: {job['task']}",
                            task_type="classification" if step == 1 else "planning",
                            job_id=job_id,
                            use_cache=False,
                        )
                    )
                    step_record = {
                        "step": step,
                        "worker_id": self.worker_id,
                        "provider": gw_resp.provider,
                        "model": gw_resp.model,
                        "failover": gw_resp.failover_used,
                        "output_preview": gw_resp.content[:120],
                        "effect_key": effect_key,
                    }
                    self.store.record_idempotent_step_effect(
                        idempotency_key=effect_key,
                        job_id=job_id,
                        tenant_id=tenant_id,
                        step=step,
                        effect_type="gateway_step",
                        result=step_record,
                    )
                    # Record a single durable side-effect receipt in session workdir once per step
                    receipt_file = sess_wd / f"step_{step}.receipt.json"
                    if not receipt_file.exists():
                        receipt_file.write_text(json.dumps(step_record, indent=2), encoding="utf-8")

                if step not in existing_step_nums:
                    steps_completed.append(step_record)
                    existing_step_nums.add(step)
                partial_state["steps_completed"] = steps_completed
                self.store.update_job_progress(job_id, tenant_id, step, partial_state)

                if fail_after_step is not None and step >= fail_after_step:
                    # Simulate sudden worker crash leaving job `running` until lease expires!
                    return job_id

            self.store.complete_job(
                job_id,
                tenant_id,
                {
                    "summary": f"Completed {total_steps} steps cleanly (last worker={self.worker_id}).",
                    "steps_completed": steps_completed,
                    "session_workdir": str(sess_wd),
                },
            )
            return job_id
        except Exception as exc:
            self.store.fail_job(job_id, tenant_id, str(exc))
            return job_id

    def start_background_loop(self) -> None:
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                processed = self.process_one()
                if not processed:
                    time.sleep(0.02)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)


def create_production_app(
    store: Optional[ProductionStore] = None,
    gateway: Optional[MeridianAIGateway] = None,
    tenant_stores: Optional[TenantIsolatedStores] = None,
    release_mgr: Optional[ReleaseManager] = None,
    shared_state: Optional[SharedStateBackend] = None,
) -> Starlette:
    """Create Starlette stateless API service with auth, SSE chat, jobs, webhooks, and admin UI."""
    active_store = store or ProductionStore()
    active_state = shared_state or (gateway.shared_state if gateway is not None else SharedStateBackend(sql_store=active_store))
    if active_store.shared_state is None:
        active_store.shared_state = active_state
    active_gw = gateway or MeridianAIGateway(store=active_store, shared_state=active_state)
    active_ts = tenant_stores or TenantIsolatedStores(
        shared_store=active_store if active_store.is_shared_db else None
    )
    active_rel = release_mgr or ReleaseManager(
        shared_store=active_store if active_store.is_shared_db else None
    )

    def _is_https(request: Request) -> bool:
        proto = request.headers.get("x-forwarded-proto", "").lower().strip()
        return request.url.scheme == "https" or proto == "https"

    def _cookie_name(request: Request) -> str:
        return "__Host-desk_session" if _is_https(request) else "desk_session"

    def _get_session_entry(request: Request) -> Optional[Dict[str, Any]]:
        sid = request.cookies.get("__Host-desk_session") or request.cookies.get("desk_session")
        if not sid:
            return None
        entry = active_state.get_json("ui_session", sid)
        if not entry:
            return None
        if time.time() >= float(entry["expires_at"]):
            active_state.delete("ui_session", sid)
            return None
        for fp_key in (entry.get("token_fp"), entry.get("token_id_fp")):
            if fp_key and active_store.is_token_fingerprint_revoked(str(fp_key)):
                active_state.delete("ui_session", sid)
                return None
        principal = TenantPrincipal(
            token="",
            user_id=str(entry["user_id"]),
            tenant_id=str(entry["tenant_id"]),
            role=entry["role"],
            permission_mode=entry["permission_mode"],
            tenant_budget_usd=float(entry.get("tenant_budget_usd", 10.0)),
            token_id=str(entry.get("token_id") or ""),
        )
        return {"sid": sid, "principal": principal, "csrf_token": str(entry["csrf_token"])}

    def _require_principal(request: Request) -> Optional[TenantPrincipal]:
        auth_hdr = request.headers.get("Authorization")
        if auth_hdr:
            return active_store.authenticate(auth_hdr)
        sess = _get_session_entry(request)
        if not sess:
            return None
        if request.method.upper() not in {"GET", "HEAD", "OPTIONS"}:
            csrf_hdr = request.headers.get("X-CSRF-Token", "")
            if not csrf_hdr or not hmac.compare_digest(csrf_hdr, str(sess["csrf_token"])):
                return None
        return sess["principal"]

    async def _read_json_dict(request: Request) -> tuple[Optional[Dict[str, Any]], Optional[JSONResponse]]:
        try:
            body = await request.json()
        except Exception:
            return None, JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return None, JSONResponse({"error": "JSON body must be an object"}, status_code=400)
        return body, None

    def _authorize(
        request: Request,
        *,
        write_action: bool = False,
        required_roles: Optional[set] = None,
    ):
        principal = _require_principal(request)
        if not principal:
            return None, JSONResponse({"error": "Unauthorized"}, status_code=401)
        if write_action and not principal.can_write():
            return None, JSONResponse(
                {"error": "Forbidden: read-only principal lacks write permission."},
                status_code=403,
            )
        if required_roles and principal.role not in required_roles:
            return None, JSONResponse(
                {"error": f"Forbidden: requires role in {sorted(required_roles)}."},
                status_code=403,
            )
        return principal, None

    async def auth_login(request: Request) -> JSONResponse:
        body, err = await _read_json_dict(request)
        if err:
            return err
        raw_tok = str(body.get("token", "")).strip()
        principal = active_store.authenticate(raw_tok)
        if not principal:
            return JSONResponse({"error": "Invalid credentials"}, status_code=401)

        sid = secrets.token_urlsafe(32)
        csrf_tok = secrets.token_urlsafe(32)
        tok_fp = _token_fingerprint(raw_tok)
        tok_id_fp = _token_fingerprint(principal.token_id) if principal.token_id else ""
        sess_ttl = SESSION_TTL_SECONDS
        if principal.expires_at is not None:
            remaining = int(max(1, principal.expires_at - time.time()))
            sess_ttl = min(SESSION_TTL_SECONDS, remaining)
        active_state.set_json(
            "ui_session",
            sid,
            {
                "user_id": principal.user_id,
                "tenant_id": principal.tenant_id,
                "role": principal.role,
                "permission_mode": principal.permission_mode,
                "tenant_budget_usd": principal.tenant_budget_usd,
                "token_id": principal.token_id,
                "token_fp": tok_fp,
                "token_id_fp": tok_id_fp,
                "csrf_token": csrf_tok,
                "expires_at": time.time() + sess_ttl,
            },
            ttl_seconds=sess_ttl,
        )

        resp = JSONResponse(
            {
                "authenticated": True,
                "tenant_id": principal.tenant_id,
                "role": principal.role,
                "permission_mode": principal.permission_mode,
                "mcp_scopes": principal.mcp_scopes(),
                "user_masked": mask_user_id(principal.user_id),
                "csrf_token": csrf_tok,
            }
        )
        resp.set_cookie(
            key=_cookie_name(request),
            value=sid,
            max_age=sess_ttl,
            httponly=True,
            secure=_is_https(request),
            samesite="strict",
            path="/",
        )
        return resp

    async def auth_logout(request: Request) -> JSONResponse:
        sess = _get_session_entry(request)
        if not sess:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        csrf_hdr = request.headers.get("X-CSRF-Token", "")
        if not csrf_hdr or not hmac.compare_digest(csrf_hdr, str(sess["csrf_token"])):
            return JSONResponse({"error": "Missing or invalid CSRF token"}, status_code=403)
        active_state.delete("ui_session", sess["sid"])
        resp = JSONResponse({"logged_out": True})
        resp.delete_cookie("__Host-desk_session", path="/")
        resp.delete_cookie("desk_session", path="/")
        return resp

    async def auth_me(request: Request) -> JSONResponse:
        auth_hdr = request.headers.get("Authorization")
        if auth_hdr:
            p = active_store.authenticate(auth_hdr)
            if not p:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            return JSONResponse(
                {
                    "authenticated": True,
                    "tenant_id": p.tenant_id,
                    "role": p.role,
                    "permission_mode": p.permission_mode,
                    "mcp_scopes": p.mcp_scopes(),
                    "user_masked": mask_user_id(p.user_id),
                    "csrf_token": "",
                }
            )
        sess = _get_session_entry(request)
        if sess:
            p = sess["principal"]
            return JSONResponse(
                {
                    "authenticated": True,
                    "tenant_id": p.tenant_id,
                    "role": p.role,
                    "permission_mode": p.permission_mode,
                    "mcp_scopes": p.mcp_scopes(),
                    "user_masked": mask_user_id(p.user_id),
                    "csrf_token": sess["csrf_token"],
                }
            )
        return JSONResponse({"error": "Unauthorized"}, status_code=401)

    async def health(request: Request) -> JSONResponse:
        rel = active_rel.get_active_release()
        return JSONResponse(
            {
                "status": "ok",
                "active_release": rel.version,
                "storage_backend": active_store.backend_name,
                "shared_state": active_state.backend_mode,
            }
        )

    def _maybe_schedule_shadow(gw_req: GatewayRequest, active_resp: Any) -> None:
        """Launch non-blocking read-only shadow comparison when shadow release is active."""
        shadow_cfg = active_rel.get_shadow_release()
        if not shadow_cfg or not shadow_cfg.shadow_enabled:
            return
        shadow_ver = str(shadow_cfg.version or "").strip()
        if not shadow_ver:
            return
        rate = float(shadow_cfg.shadow_sample_rate or 0.0)
        if rate <= 0.0:
            return
        if rate < 1.0:
            unit = int(hashlib.sha256(gw_req.session_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
            if unit > rate:
                return
        shadow_sys = shadow_cfg.system_prompt_prefix

        def _run_shadow() -> None:
            try:
                active_gw.execute_shadow(
                    gw_req,
                    active_response=active_resp,
                    shadow_release=shadow_ver,
                    shadow_system_prompt=str(shadow_sys) if shadow_sys else None,
                )
            except Exception:
                pass

        threading.Thread(target=_run_shadow, daemon=True).start()

    async def chat_stream(request: Request):
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        body, err = await _read_json_dict(request)
        if err:
            return err
        prompt = str(body.get("prompt", "")).strip()
        try:
            session_id = _validate_session_id(body.get("session_id"))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        task_type = str(body.get("task_type") or "planning")
        if not prompt:
            return JSONResponse({"error": "prompt is required"}, status_code=400)

        # Fail fast before opening SSE stream on input injection or exhausted tenant budget
        in_verdict = active_gw.input_guard.inspect(prompt)
        if not in_verdict.allowed:
            return JSONResponse(
                {"error": f"Blocked unsafe input ({', '.join(in_verdict.flagged_reasons)}).", "layer": "GatewayInputGuardrail"},
                status_code=403,
            )
        if active_store.get_tenant_spend(principal.tenant_id) >= principal.tenant_budget_usd:
            return JSONResponse({"error": f"Tenant '{principal.tenant_id}' reached budget cap.", "layer": "TenantBudget"}, status_code=403)

        rel = active_rel.select_effective_version(session_id)
        gw_req = GatewayRequest(
            principal=principal,
            session_id=session_id,
            prompt=prompt,
            task_type=task_type,
            system_prompt=rel.system_prompt_prefix,
            release_version=rel.version,
        )

        async def _gen():
            send_stream, recv_stream = anyio.create_memory_object_stream(max_buffer_size=64)

            def _produce_chunks() -> None:
                try:
                    for ch in active_gw.stream_sse_chunks(gw_req):
                        anyio.from_thread.run(send_stream.send, ch)
                except Exception as exc:
                    anyio.from_thread.run(
                        send_stream.send,
                        {"event": "error", "data": {"error": str(exc), "code": "stream_error"}},
                    )
                finally:
                    anyio.from_thread.run_sync(send_stream.close)

            async with anyio.create_task_group() as tg:
                tg.start_soon(anyio.to_thread.run_sync, _produce_chunks)
                async with recv_stream:
                    async for ch in recv_stream:
                        yield {"event": ch["event"], "data": json.dumps(ch["data"])}

        return EventSourceResponse(_gen())

    async def chat_sync(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        body, err = await _read_json_dict(request)
        if err:
            return err
        prompt = str(body.get("prompt", "")).strip()
        try:
            session_id = _validate_session_id(body.get("session_id"))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        task_type = str(body.get("task_type") or "planning")
        cache_scope_raw = str(body.get("cache_scope", "user"))
        cache_scope = cache_scope_raw if cache_scope_raw in {"none", "user", "tenant"} else "user"
        rel = active_rel.select_effective_version(session_id)
        try:
            gw_req = GatewayRequest(
                principal=principal,
                session_id=session_id,
                prompt=prompt,
                task_type=task_type,
                system_prompt=rel.system_prompt_prefix,
                release_version=rel.version,
                use_cache=bool(body.get("use_cache", False)),
                cache_scope=cache_scope,  # type: ignore[arg-type]
            )
            resp = await anyio.to_thread.run_sync(active_gw.execute, gw_req)
            _maybe_schedule_shadow(gw_req, resp)
            return JSONResponse(resp.__dict__)
        except SecurityViolationError as exc:
            return JSONResponse({"error": str(exc), "layer": exc.layer}, status_code=403)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)

    async def submit_job(request: Request) -> JSONResponse:
        principal, err = _authorize(request, write_action=True)
        if err:
            return err
        body, jerr = await _read_json_dict(request)
        if jerr:
            return jerr
        task = str(body.get("task", "")).strip()
        if not task:
            return JSONResponse({"error": "task is required"}, status_code=400)
        try:
            session_id = _validate_session_id(body.get("session_id"))
            total_steps = max(1, min(int(body.get("total_steps", 3)), 20))
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        idempotency_key = str(body.get("idempotency_key") or request.headers.get("Idempotency-Key") or "").strip()
        jid = active_store.submit_job(
            principal=principal,
            task=task,
            session_id=session_id,
            total_steps=total_steps,
            idempotency_key=idempotency_key,
        )
        return JSONResponse(
            {"job_id": jid, "status": "queued", "tenant_id": principal.tenant_id, "idempotency_key": idempotency_key},
            status_code=202,
        )

    async def get_job_status(request: Request) -> JSONResponse:
        principal, err = _authorize(request)
        if err:
            return err
        jid = request.path_params["job_id"]
        job = active_store.get_job(jid, tenant_id=principal.tenant_id)
        if not job:
            return JSONResponse({"error": "Job not found for tenant"}, status_code=404)
        return JSONResponse(job)

    async def get_job_events_endpoint(request: Request) -> JSONResponse:
        principal, err = _authorize(request)
        if err:
            return err
        jid = request.path_params["job_id"]
        events = active_store.get_job_events(jid, tenant_id=principal.tenant_id)
        return JSONResponse({"job_id": jid, "events": events})

    async def approval_webhook(request: Request) -> JSONResponse:
        principal, err = _authorize(request, write_action=True, required_roles={"operator", "admin"})
        if err:
            return err
        jid = request.path_params["job_id"]
        job = active_store.get_job(jid, tenant_id=principal.tenant_id)
        if not job:
            return JSONResponse({"error": "Job not found for tenant"}, status_code=404)
        body, jerr = await _read_json_dict(request)
        if jerr:
            return jerr
        decision = str(body.get("decision", "approve")).lower()
        state = dict(job["partial_state"])
        state["approved"] = decision == "approve"
        state["approver"] = principal.user_id

        if decision != "approve":
            active_store.complete_job(jid, principal.tenant_id, {"rejected_by": principal.user_id}, status="rejected")
            return JSONResponse({"job_id": jid, "status": "rejected"})

        active_store.resume_approved_job(jid, principal.tenant_id, state)
        return JSONResponse({"job_id": jid, "status": "queued_after_approval"})

    async def write_memory_ep(request: Request) -> JSONResponse:
        principal, err = _authorize(request, write_action=True)
        if err:
            return err
        body, jerr = await _read_json_dict(request)
        if jerr:
            return jerr
        customer = str(body.get("customer", "")).strip()
        key = str(body.get("key", "")).strip()
        value = str(body.get("value", "")).strip()
        if not customer or not key or not value:
            return JSONResponse({"error": "customer, key, and value are required"}, status_code=400)
        res = active_ts.write_tenant_memory(principal.tenant_id, customer, key, value)
        return JSONResponse(res)

    async def read_memory_ep(request: Request) -> JSONResponse:
        principal, err = _authorize(request)
        if err:
            return err
        cust = request.path_params["customer"]
        return JSONResponse(active_ts.read_tenant_memory(principal.tenant_id, cust))

    async def ingest_doc_ep(request: Request) -> JSONResponse:
        principal, err = _authorize(request, write_action=True)
        if err:
            return err
        body, jerr = await _read_json_dict(request)
        if jerr:
            return jerr
        doc_id = str(body.get("doc_id", "")).strip()
        text_val = str(body.get("text", "")).strip()
        if not doc_id or not text_val:
            return JSONResponse({"error": "doc_id and text are required"}, status_code=400)
        meta = body.get("metadata") if isinstance(body.get("metadata"), dict) else None
        res = active_ts.ingest_tenant_document(principal.tenant_id, doc_id, text_val, meta)
        return JSONResponse(res)

    async def search_docs_ep(request: Request) -> JSONResponse:
        principal, err = _authorize(request)
        if err:
            return err
        q = request.query_params.get("q", "")
        hits = active_ts.query_tenant_documents(principal.tenant_id, q)
        return JSONResponse({"tenant_id": principal.tenant_id, "results": hits})

    async def list_jobs_ep(request: Request) -> JSONResponse:
        principal, err = _authorize(request)
        if err:
            return err
        scope_tenant = None if principal.role == "admin" else principal.tenant_id
        jobs = active_store.list_jobs(tenant_id=scope_tenant, limit=40)
        return JSONResponse({"jobs": jobs})

    async def metrics_ep(request: Request) -> JSONResponse:
        principal, err = _authorize(request)
        if err:
            return err
        dash = active_store.build_observability_dashboard()
        if principal.role != "admin":
            dash["per_tenant_costs"] = [
                row for row in dash["per_tenant_costs"] if row.get("tenant_id") == principal.tenant_id
            ]
        dash["active_release"] = active_rel.get_active_release().version
        sh_cfg = active_rel.get_shadow_release()
        dash["shadow_release"] = asdict(sh_cfg) if sh_cfg is not None else None
        return JSONResponse(dash)

    async def online_evals_ep(request: Request) -> JSONResponse:
        principal, err = _authorize(request)
        if err:
            return err
        summary = active_store.build_online_eval_summary()
        return JSONResponse({"tenant_id": principal.tenant_id, **summary})

    async def shadow_summary_ep(request: Request) -> JSONResponse:
        _principal, err = _authorize(request)
        if err:
            return err
        sh_cfg = active_rel.get_shadow_release()
        return JSONResponse(
            {
                "shadow_config": asdict(sh_cfg) if sh_cfg is not None else None,
                "comparison_report": active_store.build_shadow_comparison_report(),
            }
        )

    async def shadow_config_ep(request: Request) -> JSONResponse:
        _principal, err = _authorize(request, write_action=True, required_roles={"admin"})
        if err:
            return err
        body, jerr = await _read_json_dict(request)
        if jerr:
            return jerr
        enabled = bool(body.get("enabled", True))
        if not enabled:
            active_rel.set_shadow_release(None)
            return JSONResponse({"shadow_enabled": False})
        version = str(body.get("version") or "v1.1.0-shadow").strip()
        try:
            sample_rate = max(0.0, min(1.0, float(body.get("sample_rate", 0.2))))
        except (ValueError, TypeError):
            return JSONResponse({"error": "sample_rate must be a float between 0 and 1"}, status_code=400)
        cfg = ReleaseConfig(
            version=version,
            prompt_variant="standard",
            canary_pct=0,
            shadow_enabled=True,
            shadow_sample_rate=sample_rate,
            system_prompt_prefix=str(body.get("system_prompt_prefix") or "You are Meridian Supply Co.'s Desk shadow evaluator."),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        active_rel.set_shadow_release(cfg)
        return JSONResponse(asdict(cfg))

    async def traces_ep(request: Request) -> JSONResponse:
        principal, err = _authorize(request)
        if err:
            return err
        traces_root = Path(active_gw.telemetry.traces_dir).resolve()
        spans: List[Dict[str, Any]] = []
        if traces_root.exists():
            root_prefix = str(traces_root) + os.sep
            files = sorted(traces_root.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
            for fp in files[:3]:
                resolved = fp.resolve()
                if not str(resolved).startswith(root_prefix):
                    continue
                for line in reversed(resolved.read_text(encoding="utf-8").splitlines()[-100:]):
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(redact_pii_and_secrets(line))
                    except Exception:
                        continue
                    attrs = rec.get("attributes", {})
                    if principal.role != "admin" and attrs.get("desk.tenant_id") != principal.tenant_id:
                        continue
                    spans.append(rec)
                    if len(spans) >= 25:
                        break
                if len(spans) >= 25:
                    break
        return JSONResponse({"spans": spans})

    async def feedback_ep(request: Request) -> JSONResponse:
        principal, err = _authorize(request, write_action=True)
        if err:
            return err
        body, jerr = await _read_json_dict(request)
        if jerr:
            return jerr
        try:
            rating = max(1, min(int(body.get("rating", 5)), 5))
        except (ValueError, TypeError):
            return JSONResponse({"error": "rating must be an integer between 1 and 5"}, status_code=400)
        fb = active_store.record_feedback(
            principal=principal,
            session_id=str(body.get("session_id", "default")),
            prompt=str(body.get("prompt", "")),
            response=str(body.get("response", "")),
            rating=rating,
            comment=str(body.get("comment", "")),
        )
        return JSONResponse(fb)

    async def revoke_token_ep(request: Request) -> JSONResponse:
        _principal, err = _authorize(request, write_action=True, required_roles={"admin"})
        if err:
            return err
        body, jerr = await _read_json_dict(request)
        if jerr:
            return jerr
        target = str(body.get("token") or body.get("token_id") or "").strip()
        if not target:
            return JSONResponse({"error": "token or token_id is required"}, status_code=400)
        reason = str(body.get("reason", "admin_revoked"))
        active_store.revoke_token(target, reason=reason)
        return JSONResponse({"revoked": True, "reason": reason})

    async def rotate_token_ep(request: Request) -> JSONResponse:
        _principal, err = _authorize(request, write_action=True, required_roles={"admin"})
        if err:
            return err
        body, jerr = await _read_json_dict(request)
        if jerr:
            return jerr
        old_tok = str(body.get("token") or "").strip()
        if not old_tok:
            return JSONResponse({"error": "token is required"}, status_code=400)
        try:
            ttl_s = max(60, int(body.get("ttl_seconds", 86400)))
        except (ValueError, TypeError):
            return JSONResponse({"error": "ttl_seconds must be an integer"}, status_code=400)
        try:
            new_p = active_store.rotate_token(old_tok, ttl_seconds=ttl_s)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(
            {
                "rotated": True,
                "token": new_p.token,
                "token_id": new_p.token_id,
                "tenant_id": new_p.tenant_id,
                "role": new_p.role,
                "expires_at": new_p.expires_at,
            }
        )

    async def admin_ui(request: Request) -> HTMLResponse:
        rel = active_rel.get_active_release()
        nonce = secrets.token_urlsafe(16)
        html_doc = render_admin_html(release_version=rel.version, nonce=nonce)
        csp = (
            f"default-src 'self'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
        )
        return HTMLResponse(html_doc, headers={"Content-Security-Policy": csp})

    routes = [
        Route("/", admin_ui, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/v1/auth/session", auth_login, methods=["POST"]),
        Route("/v1/auth/logout", auth_logout, methods=["POST"]),
        Route("/v1/auth/me", auth_me, methods=["GET"]),
        Route("/v1/chat", chat_sync, methods=["POST"]),
        Route("/v1/chat/stream", chat_stream, methods=["POST"]),
        Route("/v1/jobs", submit_job, methods=["POST"]),
        Route("/v1/jobs", list_jobs_ep, methods=["GET"]),
        Route("/v1/jobs/{job_id}", get_job_status, methods=["GET"]),
        Route("/v1/jobs/{job_id}/events", get_job_events_endpoint, methods=["GET"]),
        Route("/v1/webhooks/approvals/{job_id}", approval_webhook, methods=["POST"]),
        Route("/v1/tenant/memory", write_memory_ep, methods=["POST"]),
        Route("/v1/tenant/memory/{customer}", read_memory_ep, methods=["GET"]),
        Route("/v1/tenant/docs", ingest_doc_ep, methods=["POST"]),
        Route("/v1/tenant/docs/search", search_docs_ep, methods=["GET"]),
        Route("/v1/metrics", metrics_ep, methods=["GET"]),
        Route("/v1/evals/online", online_evals_ep, methods=["GET"]),
        Route("/v1/releases/shadow", shadow_config_ep, methods=["POST"]),
        Route("/v1/releases/shadow/summary", shadow_summary_ep, methods=["GET"]),
        Route("/v1/traces", traces_ep, methods=["GET"]),
        Route("/v1/feedback", feedback_ep, methods=["POST"]),
        Route("/v1/admin/tokens/revoke", revoke_token_ep, methods=["POST"]),
        Route("/v1/admin/tokens/rotate", rotate_token_ep, methods=["POST"]),
        Route("/admin", admin_ui, methods=["GET"]),
    ]
    return Starlette(routes=routes, middleware=[Middleware(_SecurityHeadersMiddleware)])
