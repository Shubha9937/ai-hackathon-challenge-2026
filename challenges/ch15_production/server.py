"""Stateless Multi-Tenant API Service (SSE + Background Jobs + Webhooks + Admin UI) & Resumable Worker (Challenge 15)."""

import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from challenges.ch14_security.guardrails import SecurityViolationError
from challenges.ch15_production.gateway import GatewayRequest, MeridianAIGateway
from challenges.ch15_production.release import ReleaseManager
from challenges.ch15_production.storage import ProductionStore, TenantPrincipal
from challenges.ch15_production.tenant_isolation import TenantIsolatedStores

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

    def _require_principal(request: Request) -> Optional[TenantPrincipal]:
        return active_store.authenticate(request.headers.get("Authorization"))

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
            chunks = list(
                active_gw.stream_sse_chunks(
                    GatewayRequest(
                        principal=principal,
                        session_id=session_id,
                        prompt=prompt,
                        task_type=task_type,
                        system_prompt=rel.system_prompt_prefix,
                        release_version=rel.version,
                    )
                )
            )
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
            resp = active_gw.execute(
                GatewayRequest(
                    principal=principal,
                    session_id=session_id,
                    prompt=prompt,
                    task_type=task_type,
                    system_prompt=rel.system_prompt_prefix,
                    release_version=rel.version,
                    use_cache=bool(body.get("use_cache", False)),
                )
            )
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

    async def metrics_ep(request: Request) -> JSONResponse:
        principal = _require_principal(request)
        if not principal:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        dash = active_store.build_observability_dashboard()
        dash["active_release"] = active_rel.get_active_release().version
        return JSONResponse(dash)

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
        dash = active_store.build_observability_dashboard()
        rel = active_rel.get_active_release()
        rows_html = "".join(
            f"<tr><td>{t['tenant_id']}</td><td>{t['requests']}</td><td>${t['total_cost_usd']}</td><td>{t['failovers']}</td></tr>"
            for t in dash["per_tenant_costs"]
        )
        html = (
            "<html><head><title>Desk Admin</title></head><body>"
            f"<h1>Meridian Desk Production Admin (Release {rel.version})</h1>"
            f"<p>Requests: {dash['total_requests']} | Success: {dash['success_rate']:.1%} | "
            f"p50: {dash['p50_latency_ms']}ms | p95: {dash['p95_latency_ms']}ms | Alerts: {dash['alerts']}</p>"
            f"<table border='1'><tr><th>Tenant</th><th>Requests</th><th>Cost USD</th><th>Failovers</th></tr>{rows_html}</table>"
            "</body></html>"
        )
        return HTMLResponse(html)

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/v1/chat", chat_sync, methods=["POST"]),
        Route("/v1/chat/stream", chat_stream, methods=["POST"]),
        Route("/v1/jobs", submit_job, methods=["POST"]),
        Route("/v1/jobs/{job_id}", get_job_status, methods=["GET"]),
        Route("/v1/jobs/{job_id}/events", get_job_events_endpoint, methods=["GET"]),
        Route("/v1/webhooks/approvals/{job_id}", approval_webhook, methods=["POST"]),
        Route("/v1/tenant/memory", write_memory_ep, methods=["POST"]),
        Route("/v1/tenant/memory/{customer}", read_memory_ep, methods=["GET"]),
        Route("/v1/tenant/docs", ingest_doc_ep, methods=["POST"]),
        Route("/v1/tenant/docs/search", search_docs_ep, methods=["GET"]),
        Route("/v1/metrics", metrics_ep, methods=["GET"]),
        Route("/v1/feedback", feedback_ep, methods=["POST"]),
        Route("/admin", admin_ui, methods=["GET"]),
    ]
    return Starlette(routes=routes)
