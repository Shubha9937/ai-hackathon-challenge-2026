"""Stateless Multi-Tenant API Service (SSE + Background Jobs + Webhooks + Admin UI) & Resumable Worker (Challenge 15)."""

import hmac
import json
import os
from pathlib import Path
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
from challenges.ch15_production.release import ReleaseManager
from challenges.ch15_production.storage import ProductionStore, TenantPrincipal, mask_user_id
from challenges.ch15_production.tenant_isolation import TenantIsolatedStores

SESSION_TTL_SECONDS = 3600
ALLOWED_HTTP_METHODS = frozenset({"GET", "POST", "HEAD", "OPTIONS"})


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
    ):
        self.worker_id = worker_id
        self.store = store
        self.gateway = gateway
        self.tenant_stores = tenant_stores
        self.workdirs_root = Path(workdirs_root or DEFAULT_WORKDIRS_ROOT)
        self.workdirs_root.mkdir(parents=True, exist_ok=True)
        self.step_delay_s = step_delay_s
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def process_one(
        self,
        fail_after_step: Optional[int] = None,
    ) -> Optional[str]:
        """Claim and advance one queued/interrupted job; returns processed job_id or None."""
        job = self.store.claim_next_unfinished_job(self.worker_id)
        if not job:
            return None

        job_id = job["job_id"]
        tenant_id = job["tenant_id"]
        session_id = job["session_id"]
        total_steps = int(job["total_steps"])
        start_step = int(job["checkpoint_step"]) + 1
        partial_state = json.loads(job.get("partial_state_json") or "{}")
        steps_completed = list(partial_state.get("steps_completed", []))

        # Dedicated sandbox workdir per session
        sess_wd = self.workdirs_root / session_id
        sess_wd.mkdir(parents=True, exist_ok=True)

        principal = TenantPrincipal(
            token="worker_internal",
            user_id=job["user_id"],
            tenant_id=tenant_id,
            role="operator",
            permission_mode="ask-on-write",
        )

        try:
            for step in range(start_step, total_steps + 1):
                if self._stop_event.is_set():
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
                steps_completed.append(
                    {
                        "step": step,
                        "worker_id": self.worker_id,
                        "provider": gw_resp.provider,
                        "model": gw_resp.model,
                        "failover": gw_resp.failover_used,
                        "output_preview": gw_resp.content[:120],
                    }
                )
                partial_state["steps_completed"] = steps_completed
                self.store.update_job_progress(job_id, tenant_id, step, partial_state)

                if fail_after_step is not None and step >= fail_after_step:
                    # Simulate sudden worker crash leaving job in `running` state at checkpoint step!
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
) -> Starlette:
    """Create Starlette stateless API service with auth, SSE chat, jobs, webhooks, and admin UI."""
    active_store = store or ProductionStore()
    active_gw = gateway or MeridianAIGateway(store=active_store)
    active_ts = tenant_stores or TenantIsolatedStores()
    active_rel = release_mgr or ReleaseManager()

    # TODO(security): Move UI sessions to Redis for multi-replica horizontal scaling beyond 1 instance.
    _ui_sessions: Dict[str, Dict[str, Any]] = {}
    _sessions_lock = threading.Lock()

    def _is_https(request: Request) -> bool:
        proto = request.headers.get("x-forwarded-proto", "").lower().strip()
        return request.url.scheme == "https" or proto == "https"

    def _cookie_name(request: Request) -> str:
        # TODO(security): Local HTTP testing cannot enforce __Host- / Secure cookies; Azure TLS sets X-Forwarded-Proto=https.
        return "__Host-desk_session" if _is_https(request) else "desk_session"

    def _get_session_entry(request: Request) -> Optional[Dict[str, Any]]:
        sid = request.cookies.get("__Host-desk_session") or request.cookies.get("desk_session")
        if not sid:
            return None
        with _sessions_lock:
            entry = _ui_sessions.get(sid)
            if not entry:
                return None
            if time.time() >= float(entry["expires_at"]):
                _ui_sessions.pop(sid, None)
                return None
            return {"sid": sid, **entry}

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

    async def auth_login(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        raw_tok = str(body.get("token", "")).strip()
        principal = active_store.authenticate(raw_tok)
        if not principal:
            return JSONResponse({"error": "Invalid credentials"}, status_code=401)

        sid = secrets.token_urlsafe(32)
        csrf_tok = secrets.token_urlsafe(32)
        with _sessions_lock:
            _ui_sessions[sid] = {
                "principal": principal,
                "csrf_token": csrf_tok,
                "expires_at": time.time() + SESSION_TTL_SECONDS,
            }

        resp = JSONResponse(
            {
                "authenticated": True,
                "tenant_id": principal.tenant_id,
                "role": principal.role,
                "user_masked": mask_user_id(principal.user_id),
                "csrf_token": csrf_tok,
            }
        )
        resp.set_cookie(
            key=_cookie_name(request),
            value=sid,
            max_age=SESSION_TTL_SECONDS,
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
        with _sessions_lock:
            _ui_sessions.pop(sess["sid"], None)
        resp = JSONResponse({"logged_out": True})
        resp.delete_cookie("__Host-desk_session", path="/")
        resp.delete_cookie("desk_session", path="/")
        return resp

    async def auth_me(request: Request) -> JSONResponse:
        sess = _get_session_entry(request)
        if sess:
            p = sess["principal"]
            return JSONResponse(
                {
                    "authenticated": True,
                    "tenant_id": p.tenant_id,
                    "role": p.role,
                    "user_masked": mask_user_id(p.user_id),
                    "csrf_token": sess["csrf_token"],
                }
            )
        p = active_store.authenticate(request.headers.get("Authorization"))
        if not p:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        return JSONResponse(
            {
                "authenticated": True,
                "tenant_id": p.tenant_id,
                "role": p.role,
                "user_masked": mask_user_id(p.user_id),
                "csrf_token": "",
            }
        )

    async def health(request: Request) -> JSONResponse:
        rel = active_rel.get_active_release()
        return JSONResponse({"status": "ok", "active_release": rel.version})

    async def chat_stream(request: Request):
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        body = await request.json()
        prompt = str(body.get("prompt", "")).strip()
        session_id = str(body.get("session_id") or f"sess_{uuid.uuid4().hex[:8]}")
        task_type = str(body.get("task_type") or "planning")
        if not prompt:
            return JSONResponse({"error": "prompt is required"}, status_code=400)

        rel = active_rel.select_effective_version(session_id)
        try:
            gw_req = GatewayRequest(
                principal=principal,
                session_id=session_id,
                prompt=prompt,
                task_type=task_type,
                system_prompt=rel.system_prompt_prefix,
                release_version=rel.version,
            )
            chunks = await anyio.to_thread.run_sync(lambda: list(active_gw.stream_sse_chunks(gw_req)))
        except SecurityViolationError as exc:
            return JSONResponse({"error": str(exc), "layer": exc.layer}, status_code=403)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)

        async def _gen():
            for ch in chunks:
                yield {"event": ch["event"], "data": json.dumps(ch["data"])}

        return EventSourceResponse(_gen())

    async def chat_sync(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        body = await request.json()
        prompt = str(body.get("prompt", "")).strip()
        session_id = str(body.get("session_id") or f"sess_{uuid.uuid4().hex[:8]}")
        task_type = str(body.get("task_type") or "planning")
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
            )
            resp = await anyio.to_thread.run_sync(active_gw.execute, gw_req)
            return JSONResponse(resp.__dict__)
        except SecurityViolationError as exc:
            return JSONResponse({"error": str(exc), "layer": exc.layer}, status_code=403)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)

    async def submit_job(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        body = await request.json()
        task = str(body.get("task", "")).strip()
        if not task:
            return JSONResponse({"error": "task is required"}, status_code=400)
        jid = active_store.submit_job(
            principal=principal,
            task=task,
            session_id=body.get("session_id"),
            total_steps=int(body.get("total_steps", 3)),
        )
        return JSONResponse({"job_id": jid, "status": "queued", "tenant_id": principal.tenant_id}, status_code=202)

    async def get_job_status(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        jid = request.path_params["job_id"]
        job = active_store.get_job(jid, tenant_id=principal.tenant_id)
        if not job:
            return JSONResponse({"error": "Job not found for tenant"}, status_code=404)
        return JSONResponse(job)

    async def get_job_events_endpoint(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        jid = request.path_params["job_id"]
        events = active_store.get_job_events(jid, tenant_id=principal.tenant_id)
        return JSONResponse({"job_id": jid, "events": events})

    async def approval_webhook(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        if principal.role == "viewer":
            return JSONResponse({"error": "Forbidden: viewer role cannot approve jobs"}, status_code=403)
        jid = request.path_params["job_id"]
        job = active_store.get_job(jid, tenant_id=principal.tenant_id)
        if not job:
            return JSONResponse({"error": "Job not found for tenant"}, status_code=404)
        body = await request.json()
        decision = str(body.get("decision", "approve")).lower()
        state = dict(job["partial_state"])
        state["approved"] = decision == "approve"
        state["approver"] = principal.user_id

        if decision != "approve":
            active_store.complete_job(jid, principal.tenant_id, {"rejected_by": principal.user_id}, status="rejected")
            return JSONResponse({"job_id": jid, "status": "rejected"})

        # Re-queue job cleanly with approval state attached
        with active_store._lock:
            conn = active_store._connect()
            try:
                conn.execute(
                    "UPDATE jobs SET status = 'queued', partial_state_json = ? WHERE job_id = ?",
                    (json.dumps(state), jid),
                )
                conn.commit()
            finally:
                conn.close()
        return JSONResponse({"job_id": jid, "status": "queued_after_approval"})

    async def write_memory_ep(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        if principal.permission_mode == "read-only":
            return JSONResponse({"error": "Forbidden: read-only user cannot write memory"}, status_code=403)
        body = await request.json()
        res = active_ts.write_tenant_memory(principal.tenant_id, body["customer"], body["key"], body["value"])
        return JSONResponse(res)

    async def read_memory_ep(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        cust = request.path_params["customer"]
        return JSONResponse(active_ts.read_tenant_memory(principal.tenant_id, cust))

    async def ingest_doc_ep(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        if principal.permission_mode == "read-only":
            return JSONResponse({"error": "Forbidden: read-only user cannot ingest documents"}, status_code=403)
        body = await request.json()
        res = active_ts.ingest_tenant_document(principal.tenant_id, body["doc_id"], body["text"], body.get("metadata"))
        return JSONResponse(res)

    async def search_docs_ep(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        q = request.query_params.get("q", "")
        hits = active_ts.query_tenant_documents(principal.tenant_id, q)
        return JSONResponse({"tenant_id": principal.tenant_id, "results": hits})

    async def list_jobs_ep(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        scope_tenant = None if principal.role == "admin" else principal.tenant_id
        jobs = active_store.list_jobs(tenant_id=scope_tenant, limit=40)
        return JSONResponse({"jobs": jobs})

    async def metrics_ep(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        dash = active_store.build_observability_dashboard()
        if principal.role != "admin":
            dash["per_tenant_costs"] = [
                row for row in dash["per_tenant_costs"] if row.get("tenant_id") == principal.tenant_id
            ]
        dash["active_release"] = active_rel.get_active_release().version
        return JSONResponse(dash)

    async def traces_ep(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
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
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        body = await request.json()
        fb = active_store.record_feedback(
            principal=principal,
            session_id=str(body.get("session_id", "default")),
            prompt=str(body.get("prompt", "")),
            response=str(body.get("response", "")),
            rating=int(body.get("rating", 5)),
            comment=str(body.get("comment", "")),
        )
        return JSONResponse(fb)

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
        Route("/v1/traces", traces_ep, methods=["GET"]),
        Route("/v1/feedback", feedback_ep, methods=["POST"]),
        Route("/admin", admin_ui, methods=["GET"]),
    ]
    return Starlette(routes=routes, middleware=[Middleware(_SecurityHeadersMiddleware)])
