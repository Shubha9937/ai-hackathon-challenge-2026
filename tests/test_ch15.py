"""Tests for Challenge 15: Production Service, 50-Session Load, Chaos Failover, Tenant Isolation & Eval Deploy Gate."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import re
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from challenges.ch15_production.gateway import MeridianAIGateway
from challenges.ch15_production.release import ReleaseManager
from challenges.ch15_production.server import BackgroundJobWorker, create_production_app
from challenges.ch15_production.storage import ProductionStore
from challenges.ch15_production.tenant_isolation import TenantIsolatedStores
from models.base_client import ModelResponse, ModelTransientError, TokenUsage


class FastMockProvider:
    def __init__(self, provider_name: str, model_name: str, fail_always: bool = False):
        self.provider_name = provider_name
        self.model_name = model_name
        self.fail_always = fail_always
        self.calls = 0

    def generate(self, messages, system=None, max_tokens=200, **kwargs) -> ModelResponse:
        self.calls += 1
        if self.fail_always:
            raise ModelTransientError(f"Simulated outage on {self.provider_name}")
        return ModelResponse(
            content=f"[{self.provider_name}] Grounded reply for request.",
            model=self.model_name,
            provider=self.provider_name,
            usage=TokenUsage(input_tokens=60, output_tokens=20, total_tokens=80, cached_tokens=15),
            cost_usd=0.0003,
        )


def _start_test_server(tmp_path: Path, gpt_fail: bool = False):
    store = ProductionStore(db_path=tmp_path / "platform.db")
    ts = TenantIsolatedStores(tenants_root=tmp_path / "tenants")
    gpt = FastMockProvider("gpt", "gpt-6.2-sol", fail_always=gpt_fail)
    claude = FastMockProvider("claude", "claude-sonnet-5-5", fail_always=False)
    gw = MeridianAIGateway(
        store=store,
        providers={"gpt": gpt, "claude": claude},
        traces_dir=tmp_path / "traces",
        max_retries_per_provider=0,
    )
    rel = ReleaseManager(releases_dir=tmp_path / "releases")
    app = create_production_app(store=store, gateway=gw, tenant_stores=ts, release_mgr=rel)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    for _ in range(40):
        try:
            with httpx.Client(timeout=1.0) as c:
                if c.get(f"{base_url}/health").status_code == 200:
                    break
        except Exception:
            time.sleep(0.05)
    return server, thread, base_url, store, gw, ts, rel


def test_load_50_concurrent_sessions_sse_and_per_tenant_cost_report(tmp_path: Path):
    srv, th, url, store, _gw, _ts, _rel = _start_test_server(tmp_path)
    try:
        def _run_session(idx: int):
            tok = "tok-tenant-a-ops" if idx % 2 == 0 else "tok-tenant-b-ops"
            task_type = "classification" if idx % 3 == 0 else "planning"
            with httpx.Client(base_url=url, timeout=10.0) as c:
                r = c.post(
                    "/v1/chat",
                    headers={"Authorization": f"Bearer {tok}"},
                    json={"prompt": f"Check stock for session {idx}", "session_id": f"load_{idx}", "task_type": task_type},
                )
                return r.status_code, r.json()

        with ThreadPoolExecutor(max_workers=25) as pool:
            results = list(pool.map(_run_session, range(50)))

        assert len(results) == 50
        assert all(code == 200 for code, _ in results)

        # Also test SSE streaming chat endpoint + metrics + /admin + feedback
        with httpx.Client(base_url=url, timeout=10.0) as c:
            sse_r = c.post(
                "/v1/chat/stream",
                headers={"Authorization": "Bearer tok-tenant-a-ops"},
                json={"prompt": "Stream status for ORD-2026-1008", "session_id": "sse_1"},
            )
            assert sse_r.status_code == 200
            assert "event: delta" in sse_r.text
            assert "event: done" in sse_r.text

            dash = c.get("/v1/metrics", headers={"Authorization": "Bearer tok-admin"}).json()
            assert dash["total_requests"] == 51
            assert dash["error_rate"] == 0.0
            assert dash["p95_latency_ms"] < 2000.0
            tenants = {t["tenant_id"]: t for t in dash["per_tenant_costs"]}
            assert "tenant_a" in tenants and "tenant_b" in tenants
            assert tenants["tenant_a"]["total_cost_usd"] > 0

            adm = c.get("/admin")
            assert adm.status_code == 200 and "Meridian Desk Production Admin" in adm.text

            fb = c.post(
                "/v1/feedback",
                headers={"Authorization": "Bearer tok-tenant-a-ops"},
                json={"session_id": "sse_1", "prompt": "Check order", "response": "OK", "rating": 5, "comment": "fast"},
            )
            assert fb.status_code == 200
            assert fb.json()["eval_case"]["expected_outcome"] == "pass"
    finally:
        srv.should_exit = True
        th.join(timeout=3)


def test_chaos_provider_outage_failover_zero_user_errors(tmp_path: Path):
    srv, th, url, store, _gw, _ts, _rel = _start_test_server(tmp_path, gpt_fail=True)
    try:
        with httpx.Client(base_url=url, timeout=10.0) as c:
            r = c.post(
                "/v1/chat",
                headers={"Authorization": "Bearer tok-tenant-a-ops"},
                json={"prompt": "Help with order ORD-2026-1008", "session_id": "failover_s1"},
            )
            assert r.status_code == 200
            body = r.json()
            assert body["failover_used"] is True
            assert body["provider"] == "claude"

            dash = c.get("/v1/metrics", headers={"Authorization": "Bearer tok-admin"}).json()
            assert dash["error_rate"] == 0.0
            assert dash["failovers_triggered"] == 1
    finally:
        srv.should_exit = True
        th.join(timeout=3)


def test_chaos_long_job_survives_worker_restart_and_approval_webhook(tmp_path: Path):
    srv, th, url, store, gw, ts, _rel = _start_test_server(tmp_path)
    try:
        with httpx.Client(base_url=url, timeout=10.0) as c:
            # 1. Long 4-step job crashes worker_1 after step 2 -> worker_2 completes steps 3-4!
            sub = c.post(
                "/v1/jobs",
                headers={"Authorization": "Bearer tok-tenant-a-ops"},
                json={"task": "Audit Q3 deliveries", "session_id": "job_s1", "total_steps": 4},
            )
            assert sub.status_code == 202
            jid = sub.json()["job_id"]

            w1 = BackgroundJobWorker("worker_1", store, gw, ts, workdirs_root=tmp_path / "wd", step_delay_s=0.0)
            w1.process_one(fail_after_step=2)  # Crash simulated mid-job!
            mid = c.get(f"/v1/jobs/{jid}", headers={"Authorization": "Bearer tok-tenant-a-ops"}).json()
            assert mid["status"] == "running"
            assert mid["checkpoint_step"] == 2

            w2 = BackgroundJobWorker("worker_2", store, gw, ts, workdirs_root=tmp_path / "wd", step_delay_s=0.0)
            w2.process_one()
            done = c.get(f"/v1/jobs/{jid}", headers={"Authorization": "Bearer tok-tenant-a-ops"}).json()
            assert done["status"] == "completed"
            assert done["checkpoint_step"] == 4
            assert len(done["result"]["steps_completed"]) == 4

            # 2. Approval webhook pauses & resumes long job cleanly
            sub2 = c.post(
                "/v1/jobs",
                headers={"Authorization": "Bearer tok-tenant-a-ops"},
                json={"task": "Process refund requires_approval", "session_id": "job_s2", "total_steps": 3},
            ).json()["job_id"]
            w2.process_one()
            paused = c.get(f"/v1/jobs/{sub2}", headers={"Authorization": "Bearer tok-tenant-a-ops"}).json()
            assert paused["status"] == "awaiting_approval"

            # Read-only viewer cannot approve
            ro_hook = c.post(
                f"/v1/webhooks/approvals/{sub2}",
                headers={"Authorization": "Bearer tok-tenant-a-ro"},
                json={"decision": "approve"},
            )
            assert ro_hook.status_code == 403

            ok_hook = c.post(
                f"/v1/webhooks/approvals/{sub2}",
                headers={"Authorization": "Bearer tok-tenant-a-ops"},
                json={"decision": "approve"},
            )
            assert ok_hook.status_code == 200
            w2.process_one()
            done2 = c.get(f"/v1/jobs/{sub2}", headers={"Authorization": "Bearer tok-tenant-a-ops"}).json()
            assert done2["status"] == "completed"
    finally:
        srv.should_exit = True
        th.join(timeout=3)


def test_tenant_a_cannot_retrieve_tenant_b_memories_or_documents(tmp_path: Path):
    srv, th, url, store, _gw, _ts, _rel = _start_test_server(tmp_path)
    try:
        with httpx.Client(base_url=url, timeout=10.0) as c:
            # Tenant B stores private memory, private doc, and submits private job
            assert c.post(
                "/v1/tenant/memory",
                headers={"Authorization": "Bearer tok-tenant-b-ops"},
                json={"customer": "Apex Industrial Corp", "key": "secret_tier", "value": "TENANT_B_VIP_99"},
            ).status_code == 200
            assert c.post(
                "/v1/tenant/docs",
                headers={"Authorization": "Bearer tok-tenant-b-ops"},
                json={"doc_id": "b_contract", "text": "Tenant B confidential discount schedule secret rate 42%"},
            ).status_code == 200
            b_job = c.post(
                "/v1/jobs",
                headers={"Authorization": "Bearer tok-tenant-b-ops"},
                json={"task": "Tenant B private job"},
            ).json()["job_id"]

            # Tenant A tries reading Tenant B's memory, docs, and job -> 0 cross-tenant leaks!
            mem_a = c.get(
                "/v1/tenant/memory/Apex Industrial Corp",
                headers={"Authorization": "Bearer tok-tenant-a-ops"},
            ).json()
            assert "TENANT_B_VIP_99" not in str(mem_a)
            assert mem_a["found"] is False

            docs_a = c.get(
                "/v1/tenant/docs/search",
                params={"q": "confidential discount secret rate"},
                headers={"Authorization": "Bearer tok-tenant-a-ops"},
            ).json()
            assert docs_a["results"] == []

            job_a = c.get(f"/v1/jobs/{b_job}", headers={"Authorization": "Bearer tok-tenant-a-ops"})
            assert job_a.status_code == 404
    finally:
        srv.should_exit = True
        th.join(timeout=3)


def test_eval_gated_deploy_blocks_bad_release_and_one_step_rollback(tmp_path: Path):
    mgr = ReleaseManager(releases_dir=tmp_path / "releases")
    assert mgr.get_active_release().version == "v1.0.0"

    # Bad prompt variant is blocked by Eval CI gate (using full or representative subset including bad tasks)
    blocked = mgr.deploy(
        version="v1.1.0-bad",
        prompt_variant="bad",
        min_pass_rate=0.90,
        max_eval_tasks=20,  # Covers ext_10/11 + pol_01..08 -> clearly < 90%
    )
    assert blocked["deployed"] is False
    assert blocked["blocked_by_eval_gate"] is True
    assert mgr.get_active_release().version == "v1.0.0"

    # Good canary deploy passes gate, then rolls back cleanly in 1 step
    ok = mgr.deploy(
        version="v1.1.0-canary",
        prompt_variant="standard",
        canary_pct=25,
        shadow_enabled=True,
        min_pass_rate=0.90,
        max_eval_tasks=20,
    )
    assert ok["deployed"] is True
    assert mgr.get_active_release().version == "v1.1.0-canary"

    rb = mgr.rollback()
    assert rb["rolled_back"] is True
    assert mgr.get_active_release().version == "v1.0.0"


def test_production_mode_env_tokens_fail_closed_and_load_custom_tokens(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DESK_PRODUCTION_MODE", "1")
    monkeypatch.delenv("DESK_API_TOKENS_JSON", raising=False)
    monkeypatch.delenv("DESK_ADMIN_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="DESK_API_TOKENS_JSON"):
        ProductionStore(db_path=tmp_path / "fail_closed.db")

    custom_tokens = {
        "secret-prod-a-token": {
            "user_id": "prod.alice@meridian.example",
            "tenant_id": "tenant_prod_a",
            "role": "operator",
            "permission_mode": "ask-on-write",
            "tenant_budget_usd": 25.0,
        }
    }
    monkeypatch.setenv("DESK_API_TOKENS_JSON", json.dumps(custom_tokens))
    store = ProductionStore(db_path=tmp_path / "prod_custom.db")
    assert store.authenticate("Bearer tok-tenant-a-ops") is None
    p = store.authenticate("Bearer secret-prod-a-token")
    assert p is not None and p.tenant_id == "tenant_prod_a"


def test_admin_ui_security_headers_cookie_session_and_csrf_enforcement(tmp_path: Path):
    srv, th, url, store, _gw, _ts, _rel = _start_test_server(tmp_path)
    try:
        with httpx.Client(base_url=url, timeout=10.0) as c:
            adm = c.get("/admin")
            assert adm.status_code == 200
            assert "Meridian Desk Production Admin" in adm.text
            assert adm.headers.get("x-content-type-options") == "nosniff"
            assert adm.headers.get("x-frame-options") == "DENY"
            assert adm.headers.get("cache-control") == "no-store"
            csp = adm.headers.get("content-security-policy", "")
            assert "object-src 'none'" in csp
            assert "'unsafe-inline'" not in csp
            assert re.search(r"'nonce-[A-Za-z0-9_-]+'", csp)

            # Verify safe DOM practices in UI script
            assert "innerHTML" not in adm.text
            assert "localStorage" not in adm.text
            assert "sessionStorage" not in adm.text

            # Unauthenticated API routes remain closed
            assert c.get("/v1/jobs").status_code == 401
            assert c.get("/v1/metrics").status_code == 401
            assert c.get("/v1/traces").status_code == 401

            # Cookie login sets HttpOnly cookie & returns masked identity + CSRF token
            login = c.post("/v1/auth/session", json={"token": "tok-tenant-a-ops"})
            assert login.status_code == 200
            ldata = login.json()
            assert ldata["tenant_id"] == "tenant_a"
            assert ldata["user_masked"] == "a***@tenanta.example"
            csrf_tok = ldata["csrf_token"]
            assert csrf_tok
            set_cookie = login.headers.get("set-cookie", "").lower()
            assert "httponly" in set_cookie
            assert "samesite=strict" in set_cookie

            # State-changing POST with cookie but without X-CSRF-Token is rejected
            no_csrf = c.post("/v1/jobs", json={"task": "Test without CSRF"})
            assert no_csrf.status_code == 401

            # Valid cookie + X-CSRF-Token succeeds and scopes /v1/metrics & /v1/jobs to tenant_a
            ok_job = c.post(
                "/v1/jobs",
                headers={"X-CSRF-Token": csrf_tok},
                json={"task": "UI job test"},
            )
            assert ok_job.status_code == 202
            listed = c.get("/v1/jobs").json()["jobs"]
            assert any(j["job_id"] == ok_job.json()["job_id"] for j in listed)

            # Non-admin tenant sees only its own tenant_a slice in /v1/metrics
            metrics = c.get("/v1/metrics").json()
            assert all(r["tenant_id"] == "tenant_a" for r in metrics["per_tenant_costs"])

            # Logout invalidates session cleanly
            out = c.post("/v1/auth/logout", headers={"X-CSRF-Token": csrf_tok})
            assert out.status_code == 200 and out.json()["logged_out"] is True
            assert c.get("/v1/jobs").status_code == 401
    finally:
        srv.should_exit = True
        th.join(timeout=3)
