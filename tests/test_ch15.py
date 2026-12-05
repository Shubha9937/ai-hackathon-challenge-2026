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

            w1 = BackgroundJobWorker("worker_1", store, gw, ts, workdirs_root=tmp_path / "wd", step_delay_s=0.0, lease_seconds=0.15)
            w1.process_one(fail_after_step=2)  # Crash simulated mid-job!
            mid = c.get(f"/v1/jobs/{jid}", headers={"Authorization": "Bearer tok-tenant-a-ops"}).json()
            assert mid["status"] == "running"
            assert mid["checkpoint_step"] == 2

            time.sleep(0.2)
            w2 = BackgroundJobWorker("worker_2", store, gw, ts, workdirs_root=tmp_path / "wd", step_delay_s=0.0, lease_seconds=0.15)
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


def test_cross_tenant_and_role_response_cache_isolation(tmp_path: Path):
    store = ProductionStore(db_path=tmp_path / "cache_iso.db")

    class PromptEchoMock:
        def __init__(self):
            self.calls = 0

        def generate(self, messages, system=None, max_tokens=200, **kwargs) -> ModelResponse:
            self.calls += 1
            text = messages[-1].content if isinstance(messages, list) else str(messages)
            content = f"reply-call-{self.calls}: {text}"
            if "leak-pii" in text:
                content = "Customer phone is 555-123-4567 and SSN 123-45-6789."
            return ModelResponse(
                content=content,
                model="gpt-6.2-sol",
                provider="gpt",
                usage=TokenUsage(input_tokens=40, output_tokens=15, total_tokens=55),
                cost_usd=0.0002,
            )

    mock = PromptEchoMock()
    gw = MeridianAIGateway(
        store=store,
        providers={"gpt": mock, "claude": mock},
        traces_dir=tmp_path / "traces",
        max_retries_per_provider=0,
    )
    from challenges.ch15_production.gateway import GatewayRequest
    from challenges.ch15_production.storage import TenantPrincipal

    ta_ops = store.authenticate("Bearer tok-tenant-a-ops")
    ta_ro = store.authenticate("Bearer tok-tenant-a-ro")
    tb_ops = store.authenticate("Bearer tok-tenant-b-ops")
    assert ta_ops and ta_ro and tb_ops

    same_prompt = "What is our standard shipping transit time?"

    # 1. Tenant A operator populates cache for (tenant_a, alice, operator, ask-on-write)
    r1 = gw.execute(GatewayRequest(principal=ta_ops, session_id="s1", prompt=same_prompt, use_cache=True))
    assert r1.cache_hit is False and mock.calls == 1

    # 2. Tenant B operator submits the EXACT same prompt -> MUST NOT receive Tenant A's cached data
    r2 = gw.execute(GatewayRequest(principal=tb_ops, session_id="s2", prompt=same_prompt, use_cache=True))
    assert r2.cache_hit is False and mock.calls == 2
    assert r2.content != r1.content

    # 3. Same tenant (tenant_a) but different user & permission scope (viewer/read-only) -> cache miss
    r3 = gw.execute(GatewayRequest(principal=ta_ro, session_id="s3", prompt=same_prompt, use_cache=True))
    assert r3.cache_hit is False and mock.calls == 3

    # 4. Repeat by Tenant A operator hits only Tenant A operator's own scoped cache
    r4 = gw.execute(GatewayRequest(principal=ta_ops, session_id="s4", prompt=same_prompt, use_cache=True))
    assert r4.cache_hit is True and mock.calls == 3
    assert r4.content == r1.content

    # 5. Audit tasks & responses triggering PII/secret redaction must NEVER be cached
    p_custom = TenantPrincipal(token="t", user_id="u@a.test", tenant_id="tenant_a", role="operator")
    audit1 = gw.execute(GatewayRequest(principal=p_custom, session_id="s5", prompt="audit pricing", task_type="audit", use_cache=True))
    audit2 = gw.execute(GatewayRequest(principal=p_custom, session_id="s6", prompt="audit pricing", task_type="audit", use_cache=True))
    assert audit1.cache_hit is False and audit2.cache_hit is False and mock.calls == 5

    pii1 = gw.execute(GatewayRequest(principal=p_custom, session_id="s7", prompt="leak-pii test", use_cache=True))
    pii2 = gw.execute(GatewayRequest(principal=p_custom, session_id="s8", prompt="leak-pii test", use_cache=True))
    assert "[REDACTED_SSN]" in pii1.content
    assert pii1.cache_hit is False and pii2.cache_hit is False and mock.calls == 7


def test_tenant_id_collision_resistance_with_sha256_partitions(tmp_path: Path):
    ts = TenantIsolatedStores(tenants_root=tmp_path / "tenants")
    colliding_candidates = ["tenant/a", "tenant_a", "tenant:a", "tenant a", "tenant..a"]
    dirs = [ts._tenant_dir(tid) for tid in colliding_candidates]
    assert len({d.resolve() for d in dirs}) == len(colliding_candidates)

    ts.write_tenant_memory("tenant/a", "Acme Corp", "tier", "SLASH_SECRET")
    ts.write_tenant_memory("tenant_a", "Acme Corp", "tier", "UNDERSCORE_SECRET")
    ts.ingest_tenant_document("tenant/a", "doc1", "Confidential slash contract alpha")
    ts.ingest_tenant_document("tenant_a", "doc1", "Confidential underscore contract beta")

    mem_slash = ts.read_tenant_memory("tenant/a", "Acme Corp")
    mem_under = ts.read_tenant_memory("tenant_a", "Acme Corp")
    assert mem_slash["facts"]["tier"] == "SLASH_SECRET"
    assert mem_under["facts"]["tier"] == "UNDERSCORE_SECRET"

    hits_slash = ts.query_tenant_documents("tenant/a", "contract")
    hits_under = ts.query_tenant_documents("tenant_a", "contract")
    assert len(hits_slash) == 1 and hits_slash[0]["tenant_id"] == "tenant/a" and "alpha" in hits_slash[0]["text"]
    assert len(hits_under) == 1 and hits_under[0]["tenant_id"] == "tenant_a" and "beta" in hits_under[0]["text"]


def _start_resp_mock_redis():
    kv: dict[str, tuple[float | None, str]] = {}
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    port = srv.getsockname()[1]
    stop_flag = threading.Event()

    def _read_cmd(conn: socket.socket, buf: bytearray):
        def _line():
            while b"\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return None
                buf.extend(chunk)
            idx = buf.index(b"\r\n")
            res = bytes(buf[:idx])
            del buf[: idx + 2]
            return res

        first = _line()
        if first is None:
            return None
        count = int(first[1:])
        args = []
        for _ in range(count):
            hdr = _line()
            ln = int(hdr[1:])
            while len(buf) < ln + 2:
                chunk = conn.recv(4096)
                if not chunk:
                    return None
                buf.extend(chunk)
            args.append(bytes(buf[:ln]).decode("utf-8"))
            del buf[: ln + 2]
        return args

    def _handle(conn: socket.socket):
        buf = bytearray()
        with conn:
            while not stop_flag.is_set():
                args = _read_cmd(conn, buf)
                if not args:
                    break
                cmd = args[0].upper()
                if cmd == "PING":
                    conn.sendall(b"+PONG\r\n")
                elif cmd == "GET":
                    item = kv.get(args[1])
                    if not item or (item[0] is not None and time.time() >= item[0]):
                        kv.pop(args[1], None)
                        conn.sendall(b"$-1\r\n")
                    else:
                        bval = item[1].encode("utf-8")
                        conn.sendall(f"${len(bval)}\r\n".encode("ascii") + bval + b"\r\n")
                elif cmd == "SET":
                    ttl = int(args[4]) if len(args) >= 5 and args[3].upper() == "EX" else None
                    exp = (time.time() + ttl) if ttl else None
                    kv[args[1]] = (exp, args[2])
                    conn.sendall(b"+OK\r\n")
                elif cmd == "DEL":
                    removed = 1 if kv.pop(args[1], None) is not None else 0
                    conn.sendall(f":{removed}\r\n".encode("ascii"))
                elif cmd == "INCR":
                    cur = int(kv.get(args[1], (None, "0"))[1]) + 1
                    kv[args[1]] = (kv.get(args[1], (None, "0"))[0], str(cur))
                    conn.sendall(f":{cur}\r\n".encode("ascii"))
                elif cmd == "EXPIRE":
                    if args[1] in kv:
                        kv[args[1]] = (time.time() + int(args[2]), kv[args[1]][1])
                        conn.sendall(b":1\r\n")
                    else:
                        conn.sendall(b":0\r\n")
                else:
                    conn.sendall(b"-ERR unknown\r\n")

    def _accept_loop():
        srv.settimeout(0.2)
        while not stop_flag.is_set():
            try:
                conn, _ = srv.accept()
                threading.Thread(target=_handle, args=(conn,), daemon=True).start()
            except socket.timeout:
                continue
            except OSError:
                break

    th = threading.Thread(target=_accept_loop, daemon=True)
    th.start()
    return port, stop_flag, srv


def test_horizontal_scaling_multi_replica_sessions_shared_redis_and_fail_closed(tmp_path: Path, monkeypatch):
    from challenges.ch15_production.shared_state import SharedStateBackend
    from starlette.testclient import TestClient

    # 1. DESK_REQUIRE_SHARED_STORAGE=1 fails closed without PostgreSQL/Redis
    monkeypatch.setenv("DESK_REQUIRE_SHARED_STORAGE", "1")
    monkeypatch.delenv("DESK_DATABASE_URL", raising=False)
    monkeypatch.delenv("DESK_REDIS_URL", raising=False)
    with pytest.raises(RuntimeError, match="DESK_REQUIRE_SHARED_STORAGE=1"):
        ProductionStore(db_path=tmp_path / "should_fail.db")
    with pytest.raises(RuntimeError, match="DESK_REQUIRE_SHARED_STORAGE=1"):
        SharedStateBackend()
    monkeypatch.delenv("DESK_REQUIRE_SHARED_STORAGE", raising=False)

    # 2. Live RESP2 Redis backend + two independent Starlette app replicas sharing state
    port, stop_flag, srv_sock = _start_resp_mock_redis()
    try:
        shared_store = ProductionStore(db_path=tmp_path / "shared_multi.db")
        shared_redis = SharedStateBackend(redis_url=f"redis://127.0.0.1:{port}/0", sql_store=shared_store)
        shared_store.shared_state = shared_redis

        gw1 = MeridianAIGateway(
            store=shared_store,
            providers={"gpt": FastMockProvider("gpt", "gpt-6.2-sol"), "claude": FastMockProvider("claude", "claude-sonnet-5-5")},
            shared_state=shared_redis,
            traces_dir=tmp_path / "traces",
        )
        gw2 = MeridianAIGateway(
            store=shared_store,
            providers={"gpt": FastMockProvider("gpt", "gpt-6.2-sol"), "claude": FastMockProvider("claude", "claude-sonnet-5-5")},
            shared_state=shared_redis,
            traces_dir=tmp_path / "traces",
        )
        ts = TenantIsolatedStores(tenants_root=tmp_path / "tenants", shared_store=shared_store)
        rel = ReleaseManager(releases_dir=tmp_path / "releases", shared_store=shared_store)

        app_replica_1 = create_production_app(store=shared_store, gateway=gw1, tenant_stores=ts, release_mgr=rel, shared_state=shared_redis)
        app_replica_2 = create_production_app(store=shared_store, gateway=gw2, tenant_stores=ts, release_mgr=rel, shared_state=shared_redis)

        c1 = TestClient(app_replica_1)
        c2 = TestClient(app_replica_2)

        # Login on Replica 1 -> copy session cookie to Replica 2 -> works seamlessly!
        login = c1.post("/v1/auth/session", json={"token": "tok-tenant-a-ops"})
        assert login.status_code == 200
        csrf_tok = login.json()["csrf_token"]
        c2.cookies.update(c1.cookies)

        me2 = c2.get("/v1/auth/me")
        assert me2.status_code == 200 and me2.json()["tenant_id"] == "tenant_a"

        job2 = c2.post("/v1/jobs", headers={"X-CSRF-Token": csrf_tok}, json={"task": "Replica 2 shared job"})
        assert job2.status_code == 202

        # Tenant memory & docs written on Replica 1 are readable on Replica 2 via shared_store
        assert (
            c1.post(
                "/v1/tenant/memory",
                headers={"X-CSRF-Token": csrf_tok},
                json={"customer": "Apex Shared", "key": "carrier", "value": "Old Dominion"},
            ).status_code
            == 200
        )
        mem2 = c2.get("/v1/tenant/memory/Apex Shared")
        assert mem2.status_code == 200 and mem2.json()["facts"]["carrier"] == "Old Dominion"

        assert (
            c1.post(
                "/v1/tenant/docs",
                headers={"X-CSRF-Token": csrf_tok},
                json={"doc_id": "shared_sla", "text": "Shared replica delivery SLA 48h"},
            ).status_code
            == 200
        )
        docs2 = c2.get("/v1/tenant/docs/search", params={"q": "delivery SLA"})
        assert docs2.status_code == 200 and len(docs2.json()["results"]) == 1

        # Logout on Replica 2 invalidates session on Replica 1 too
        out2 = c2.post("/v1/auth/logout", headers={"X-CSRF-Token": csrf_tok})
        assert out2.status_code == 200
        assert c1.get("/v1/auth/me").status_code == 401
    finally:
        stop_flag.set()
        srv_sock.close()


def test_auth_hardening_oidc_jwt_expiry_revocation_rotation_and_write_scopes(tmp_path: Path, monkeypatch):
    import jwt as pyjwt
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from starlette.testclient import TestClient
    from challenges.ch08_mcp.meridian_ops_server import MeridianTokenVerifier
    from challenges.ch15_production.storage import OIDCJWTValidator, TenantPrincipal

    # 1. Production mode NEVER permits built-in dev tokens even if allow_default_tokens=True
    monkeypatch.setenv("DESK_PRODUCTION_MODE", "1")
    monkeypatch.delenv("DESK_API_TOKENS_JSON", raising=False)
    monkeypatch.delenv("DESK_ADMIN_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="built-in dev tokens are forbidden"):
        ProductionStore(db_path=tmp_path / "prod_strict.db", allow_default_tokens=True)
    monkeypatch.delenv("DESK_PRODUCTION_MODE", raising=False)

    # 2. Ephemeral RSA keypair for OIDC RS256 verification & key-confusion rejection
    priv_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = priv_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    pub_pem = priv_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")

    oidc = OIDCJWTValidator(public_key_pem=pub_pem, issuer="https://idp.meridian.test", audience="desk-api")
    store = ProductionStore(db_path=tmp_path / "auth_hardened.db", oidc_validator=oidc)

    now = int(time.time())
    valid_jwt = pyjwt.encode(
        {
            "sub": "oidc-alice@tenanta.example",
            "tenant_id": "tenant_a",
            "role": "operator",
            "permission_mode": "ask-on-write",
            "iss": "https://idp.meridian.test",
            "aud": "desk-api",
            "jti": "jti-valid-001",
            "exp": now + 300,
        },
        priv_pem,
        algorithm="RS256",
    )
    expired_jwt = pyjwt.encode(
        {"sub": "u", "tenant_id": "tenant_a", "iss": "https://idp.meridian.test", "aud": "desk-api", "exp": now - 60},
        priv_pem,
        algorithm="RS256",
    )
    wrong_aud_jwt = pyjwt.encode(
        {"sub": "u", "tenant_id": "tenant_a", "iss": "https://idp.meridian.test", "aud": "other", "exp": now + 300},
        priv_pem,
        algorithm="RS256",
    )
    alg_none_jwt = pyjwt.encode(
        {"sub": "u", "tenant_id": "tenant_a", "exp": now + 300},
        "",
        algorithm="none",
    )

    p_oidc = store.authenticate(f"Bearer {valid_jwt}")
    assert p_oidc is not None and p_oidc.tenant_id == "tenant_a" and p_oidc.mcp_scopes() == ["read", "write"]
    assert store.authenticate(f"Bearer {expired_jwt}") is None
    assert store.authenticate(f"Bearer {wrong_aud_jwt}") is None
    assert store.authenticate(f"Bearer {alg_none_jwt}") is None

    # 3. Token expiry, revocation (kills active sessions too), and rotation
    store.register_token(
        TenantPrincipal(
            token="tok-expired-1",
            user_id="exp@tenanta.example",
            tenant_id="tenant_a",
            role="operator",
            expires_at=time.time() - 5,
        )
    )
    assert store.authenticate("Bearer tok-expired-1") is None

    app = create_production_app(
        store=store,
        gateway=MeridianAIGateway(store=store, providers={"gpt": FastMockProvider("gpt", "gpt-6.2-sol")}, traces_dir=tmp_path / "traces"),
        tenant_stores=TenantIsolatedStores(tenants_root=tmp_path / "tenants"),
        release_mgr=ReleaseManager(releases_dir=tmp_path / "releases"),
    )
    client = TestClient(app)

    # Viewer/read-only token MUST receive 403 on ALL write/admin endpoints
    ro_hdr = {"Authorization": "Bearer tok-tenant-a-ro"}
    assert client.post("/v1/jobs", headers=ro_hdr, json={"task": "write"}).status_code == 403
    assert client.post("/v1/tenant/memory", headers=ro_hdr, json={"customer": "c", "key": "k", "value": "v"}).status_code == 403
    assert client.post("/v1/tenant/docs", headers=ro_hdr, json={"doc_id": "d", "text": "t"}).status_code == 403
    assert client.post("/v1/feedback", headers=ro_hdr, json={"prompt": "p", "response": "r", "rating": 5}).status_code == 403
    assert client.post("/v1/admin/tokens/revoke", headers=ro_hdr, json={"token": "tok-tenant-b-ops"}).status_code == 403
    assert client.post("/v1/admin/tokens/rotate", headers=ro_hdr, json={"token": "tok-tenant-a-ops"}).status_code == 403

    # Non-admin operator also blocked from admin token rotation/revocation
    op_hdr = {"Authorization": "Bearer tok-tenant-a-ops"}
    assert client.post("/v1/admin/tokens/rotate", headers=op_hdr, json={"token": "tok-tenant-a-ops"}).status_code == 403

    # Cookie session for tenant-a-ops -> admin revokes tok-tenant-a-ops -> cookie & bearer immediately fail
    ui_login = client.post("/v1/auth/session", json={"token": "tok-tenant-a-ops"})
    assert ui_login.status_code == 200
    assert client.get("/v1/auth/me").status_code == 200

    adm_hdr = {"Authorization": "Bearer tok-admin"}
    rot = client.post("/v1/admin/tokens/rotate", headers=adm_hdr, json={"token": "tok-tenant-a-ops", "ttl_seconds": 3600})
    assert rot.status_code == 200
    new_tok = rot.json()["token"]
    assert new_tok.startswith("mdk_rot_")
    assert client.get("/v1/auth/me", headers=op_hdr).status_code == 401
    assert client.get("/v1/auth/me").status_code == 401  # UI cookie invalidated upon rotation/revocation!
    assert client.get("/v1/auth/me", headers={"Authorization": f"Bearer {new_tok}"}).status_code == 200

    # Revoking OIDC jti blocks further reuse of the valid JWT
    assert client.post("/v1/admin/tokens/revoke", headers=adm_hdr, json={"token_id": "jti-valid-001"}).status_code == 200
    assert store.authenticate(f"Bearer {valid_jwt}") is None

    # 4. MCP MeridianTokenVerifier propagates TenantPrincipal scopes cleanly
    import asyncio
    verifier = MeridianTokenVerifier(prod_store=store)
    ro_mcp = asyncio.run(verifier.verify_token("tok-tenant-a-ro"))
    new_mcp = asyncio.run(verifier.verify_token(new_tok))
    revoked_mcp = asyncio.run(verifier.verify_token("tok-tenant-a-ops"))
    assert ro_mcp is not None and ro_mcp.scopes == ["read"]
    assert new_mcp is not None and new_mcp.scopes == ["read", "write"]
    assert revoked_mcp is None


def test_session_workdir_path_traversal_blocked_and_server_uuid_enforced(tmp_path: Path):
    from starlette.testclient import TestClient
    from challenges.ch15_production.server import resolve_session_workdir

    wd_root = (tmp_path / "workdirs").resolve()
    wd_root.mkdir(parents=True, exist_ok=True)

    # 1. Direct helper blocks path traversal and absolute escape attempts
    for bad_sid in ["../../etc", "../outside", "/tmp/evil", "sub/dir", "a\\b", ".", ".."]:
        with pytest.raises(ValueError):
            resolve_session_workdir(wd_root, bad_sid)

    # 2. HTTP endpoints reject traversal session_id values with 400
    store = ProductionStore(db_path=tmp_path / "trav.db")
    gw = MeridianAIGateway(store=store, providers={"gpt": FastMockProvider("gpt", "gpt-6.2-sol")}, traces_dir=tmp_path / "traces")
    ts = TenantIsolatedStores(tenants_root=tmp_path / "tenants")
    app = create_production_app(store=store, gateway=gw, tenant_stores=ts, release_mgr=ReleaseManager(releases_dir=tmp_path / "releases"))
    client = TestClient(app)
    hdr = {"Authorization": "Bearer tok-tenant-a-ops"}

    for bad_sid in ["../../etc/passwd", "../escape", "/etc", "dir/nested"]:
        r_job = client.post("/v1/jobs", headers=hdr, json={"task": "Audit", "session_id": bad_sid})
        assert r_job.status_code == 400
        r_chat = client.post("/v1/chat", headers=hdr, json={"prompt": "Hi", "session_id": bad_sid})
        assert r_chat.status_code == 400

    # 3. Even if a raw DB row contains a poisoned session_id, BackgroundJobWorker uses a server UUID workdir inside workdirs_root
    principal = store.authenticate("Bearer tok-tenant-a-ops")
    assert principal is not None
    poisoned_jid = store.submit_job(principal=principal, task="Safe workdir test", session_id="../../etc/cron.d", total_steps=1)
    worker = BackgroundJobWorker("w_trav", store, gw, ts, workdirs_root=wd_root, step_delay_s=0.0)
    worker.process_one()
    job_rec = store.get_job(poisoned_jid, tenant_id="tenant_a")
    assert job_rec is not None and job_rec["status"] == "completed"
    actual_wd = Path(job_rec["result"]["session_workdir"]).resolve()
    assert str(actual_wd).startswith(str(wd_root) + os.sep)
    assert actual_wd.name.startswith("wd_")


def test_genuine_incremental_sse_streaming_and_failover(tmp_path: Path):
    from starlette.testclient import TestClient
    from challenges.ch15_production.gateway import GatewayRequest
    from models.base_client import TokenUsage

    class IncrementalStreamProvider:
        def __init__(self, provider_name: str, model_name: str, chunks=None, fail_before_emit: bool = False):
            self.provider_name = provider_name
            self.model_name = model_name
            self.chunks = chunks or ["Order ", "ORD-2026-1008 ", "is verified in stock."]
            self.fail_before_emit = fail_before_emit
            self.last_stream_usage = None
            self.emitted_before_consumption = []

        def stream(self, messages, system=None, max_tokens=None):
            if self.fail_before_emit:
                raise RuntimeError(f"{self.provider_name} upstream stream handshake timeout")
            for idx, ch in enumerate(self.chunks):
                self.emitted_before_consumption.append(idx)
                yield ch
            self.last_stream_usage = TokenUsage(input_tokens=40, output_tokens=15, total_tokens=55)

        def generate(self, messages, system=None, max_tokens=None):
            raise AssertionError("generate() must NOT be called when stream() is supported!")

    store = ProductionStore(db_path=tmp_path / "stream.db")
    primary_failing = IncrementalStreamProvider("gpt", "gpt-5.4", fail_before_emit=True)
    backup_streamer = IncrementalStreamProvider(
        "claude",
        "claude-sonnet-4-6",
        chunks=["Backup ", "stream ", "secret sk-1234567890abcdef123456 ", "complete."],
    )
    gw = MeridianAIGateway(
        store=store,
        providers={"gpt": primary_failing, "claude": backup_streamer},
        traces_dir=tmp_path / "traces",
        online_eval_sample_rate=0.0,
    )
    principal = store.authenticate("Bearer tok-tenant-a-ops")
    assert principal is not None

    # 1. Verify incremental consumption (chunk 0 yields BEFORE chunk 2 is produced!) + pre-delta failover + redaction
    gen = gw.stream_sse_chunks(
        GatewayRequest(principal=principal, session_id="stream-inc-1", prompt="Stream order status", task_type="planning", use_cache=False)
    )
    first_event = next(gen)
    assert first_event["event"] == "delta"
    assert first_event["data"]["delta"] == "Backup "
    # Generator has NOT produced chunk 2 yet -> proves real token-by-token streaming!
    assert len(backup_streamer.emitted_before_consumption) == 1

    rest_events = list(gen)
    all_events = [first_event] + rest_events
    deltas = "".join(ev["data"]["delta"] for ev in all_events if ev["event"] == "delta")
    assert "Backup stream" in deltas
    assert "sk-1234567890" not in deltas
    done = [ev for ev in all_events if ev["event"] == "done"][0]
    assert done["data"]["failover_used"] is True
    assert done["data"]["streamed"] is True
    assert done["data"]["input_tokens"] == 40
    assert done["data"]["output_tokens"] == 15

    # 2. Verify live HTTP /v1/chat/stream SSE response and error event when all providers fail
    app = create_production_app(
        store=store,
        gateway=MeridianAIGateway(store=store, providers={"gpt": FastMockProvider("gpt", "gpt-5.4", fail_always=True), "claude": IncrementalStreamProvider("claude", "claude-sonnet-4-6", fail_before_emit=True)}, traces_dir=tmp_path / "traces"),
        tenant_stores=TenantIsolatedStores(tenants_root=tmp_path / "tenants"),
        release_mgr=ReleaseManager(releases_dir=tmp_path / "releases"),
    )
    client = TestClient(app)
    r_err = client.post(
        "/v1/chat/stream",
        headers={"Authorization": "Bearer tok-tenant-a-ops"},
        json={"prompt": "Trigger provider failure", "session_id": "sse-err-1"},
    )
    assert r_err.status_code == 200
    assert "event: error" in r_err.text and "provider_error" in r_err.text


def test_worker_atomic_leases_expiry_reclaim_and_idempotency(tmp_path: Path):
    from starlette.testclient import TestClient

    class CountingProvider:
        def __init__(self):
            self.provider_name = "gpt"
            self.model_name = "gpt-5.4"
            self.calls_by_prompt = []

        def generate(self, messages, system=None, max_tokens=None):
            text = messages[-1].content
            self.calls_by_prompt.append(text)
            return ModelResponse(
                content=f"Executed {text[:40]}",
                usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70),
                latency_seconds=0.005,
                model=self.model_name,
                provider=self.provider_name,
                cost_usd=0.0004,
            )

    store = ProductionStore(db_path=tmp_path / "leases.db")
    counting_prov = CountingProvider()
    gw = MeridianAIGateway(store=store, providers={"gpt": counting_prov, "claude": counting_prov}, traces_dir=tmp_path / "traces")
    ts = TenantIsolatedStores(tenants_root=tmp_path / "tenants")
    app = create_production_app(store=store, gateway=gw, tenant_stores=ts, release_mgr=ReleaseManager(releases_dir=tmp_path / "releases"))
    client = TestClient(app)

    hdr = {"Authorization": "Bearer tok-tenant-a-ops", "Idempotency-Key": "job-idem-xyz"}
    r1 = client.post("/v1/jobs", headers=hdr, json={"task": "Run idempotent 3-step audit", "session_id": "s-lease-1", "total_steps": 3})
    r2 = client.post("/v1/jobs", headers=hdr, json={"task": "Run idempotent 3-step audit", "session_id": "s-lease-1", "total_steps": 3})
    assert r1.status_code == 202 and r2.status_code == 202
    assert r1.json()["job_id"] == r2.json()["job_id"]
    jid = r1.json()["job_id"]

    # Worker 1 claims with short lease and crashes after step 2
    wd_root = tmp_path / "workdirs"
    w1 = BackgroundJobWorker("worker_1", store, gw, ts, workdirs_root=wd_root, step_delay_s=0.0, lease_seconds=0.35)
    w2 = BackgroundJobWorker("worker_2", store, gw, ts, workdirs_root=wd_root, step_delay_s=0.0, lease_seconds=0.35)
    assert w1.process_one(fail_after_step=2) == jid
    assert len(counting_prov.calls_by_prompt) == 2

    # Active lease prevents Worker 2 from stealing the running job
    assert w2.process_one() is None

    # After lease expires, Worker 2 reclaims and ONLY runs step 3 (steps 1-2 replayed via side-effect idempotency!)
    time.sleep(0.45)
    assert w2.process_one() == jid
    assert len(counting_prov.calls_by_prompt) == 3  # Zero duplicate step calls!

    job_after = store.get_job(jid, tenant_id="tenant_a")
    assert job_after is not None and job_after["status"] == "completed"
    assert job_after["checkpoint_step"] == 3
    events = store.get_job_events(jid, tenant_id="tenant_a")
    assert any(ev["event_type"] == "job_lease_reclaimed" for ev in events)


def test_read_only_shadow_deployment_and_routing_quality_and_observability(tmp_path: Path):
    from starlette.testclient import TestClient
    from challenges.ch15_production.gateway import GatewayRequest, evaluate_model_routing_quality

    store = ProductionStore(db_path=tmp_path / "shadow_obs.db")
    providers = {
        "gpt_fast": FastMockProvider("gpt", "gpt-5-mini"),
        "claude_fast": FastMockProvider("claude", "claude-haiku-4-5"),
        "gpt": FastMockProvider("gpt", "gpt-5.4"),
        "claude": FastMockProvider("claude", "claude-sonnet-4-6"),
    }
    gw = MeridianAIGateway(
        store=store,
        providers=providers,
        traces_dir=tmp_path / "traces",
        online_eval_sample_rate=1.0,
    )
    rel = ReleaseManager(releases_dir=tmp_path / "releases")
    app = create_production_app(
        store=store,
        gateway=gw,
        tenant_stores=TenantIsolatedStores(tenants_root=tmp_path / "tenants"),
        release_mgr=rel,
    )
    client = TestClient(app)
    admin_hdr = {"Authorization": "Bearer tok-admin"}
    ops_hdr = {"Authorization": "Bearer tok-tenant-a-ops"}

    # 1. Non-admin cannot toggle shadow mode; admin can
    assert client.post("/v1/releases/shadow", headers=ops_hdr, json={"version": "v1.2.0-rc", "sample_rate": 1.0}).status_code == 403
    r_sh = client.post("/v1/releases/shadow", headers=admin_hdr, json={"version": "v1.2.0-rc", "sample_rate": 1.0})
    assert r_sh.status_code == 200 and r_sh.json()["shadow_enabled"] is True

    # 2. Execute read-only shadow comparison (writes blocked, errors isolated from user)
    p = store.authenticate("Bearer tok-tenant-a-ops")
    assert p is not None
    req = GatewayRequest(principal=p, session_id="shadow-s1", prompt="Cancel order ORD-2026-1008 and issue refund", task_type="planning", use_cache=False)
    active_resp = gw.execute(req)
    failing_shadow_prov = {
        "gpt": FastMockProvider("gpt", "gpt-5.4-rc", fail_always=True),
        "claude": FastMockProvider("claude", "claude-sonnet-4-6-rc", fail_always=True),
    }
    comp = gw.execute_shadow(req, active_resp, shadow_release="v1.2.0-rc", shadow_providers=failing_shadow_prov)
    assert comp["write_ops_blocked"] is True
    assert comp["shadow_error"] != ""

    sum_resp = client.get("/v1/releases/shadow/summary", headers=ops_hdr)
    assert sum_resp.status_code == 200
    assert sum_resp.json()["comparison_report"]["total_comparisons"] == 1
    assert sum_resp.json()["comparison_report"]["shadow_error_rate"] == 1.0

    # 3. Tiered model routing evaluation & cost savings check
    routing_eval = evaluate_model_routing_quality(gw, p)
    assert routing_eval["quality_pass_rate"] == 1.0
    tiers = {r["task_type"]: r["route_tier"] for r in routing_eval["results"]}
    assert tiers["classification"] == "fast_cheap"
    assert tiers["extraction"] == "fast_cheap"
    assert tiers["planning"] == "strong_planning"
    assert all(r["routing_reason"] for r in routing_eval["results"])

    # 4. Online evals + feedback dataset linkage + configurable alerts
    ev_ep = client.get("/v1/evals/online", headers=ops_hdr)
    assert ev_ep.status_code == 200 and ev_ep.json()["sampled_count"] >= 1

    fb = client.post(
        "/v1/feedback",
        headers=ops_hdr,
        json={"session_id": "shadow-s1", "prompt": "Where is ORD-2026-1008?", "response": "Checking.", "rating": 2, "comment": "Too brief"},
    )
    assert fb.status_code == 200 and fb.json()["added_to_eval_dataset"] is True and "eval_case" in fb.json()

    # Trigger tool error rate & cost alerts via configurable thresholds
    store.record_usage(
        tenant_id="tenant_a",
        user_id="u1",
        session_id="s_err",
        task_type="planning",
        provider="gpt",
        model="gpt-5.4",
        input_tokens=10,
        output_tokens=5,
        cached_tokens=0,
        cost_usd=0.50,
        latency_ms=100.0,
        success=False,
        tool_errors=1,
        failover_used=True,
        release_version="v1.0.0",
        route_tier="strong_planning",
        routing_reason="test",
    )
    dash = store.build_observability_dashboard(tool_error_rate_alert=0.05, cost_per_task_alert_usd=0.01)
    assert any("HIGH_TOOL_ERROR_RATE" in a for a in dash["alerts"])
    assert any("HIGH_COST_PER_TASK" in a for a in dash["alerts"])
    assert len(dash["routing_breakdown"]) >= 2



