# Desk Production On-Call Runbook

Standard operating procedures for triaging, recovering, rolling back, and verifying Meridian Desk (`challenges/ch15_production/` and `challenges/ch08_mcp/`).

---

## Quick Triage Commands

```bash
# Check API health & active release
curl -sS http://127.0.0.1:8080/health | python -m json.tool

# Check full observability dashboard, SLO alerts, per-tenant cost & routing breakdown
python -m challenges.ch15_production.desk metrics

# Check MCP Load Balancer backend health
curl -sS http://127.0.0.1:8760/health | python -m json.tool

# Instant one-step release & shadow rollback
python -m challenges.ch15_production.desk rollback
```

---

## 1. Model Provider Outage / `PROVIDER_FAILOVER_ACTIVE` / `HIGH_LATENCY`

- **Symptoms:** `/v1/metrics` reports `failovers_triggered > 0` or `HIGH_LATENCY` (`p95_latency_ms > DESK_ALERT_P95_MS`, default `5000ms`), or SSE clients receive `event: error`.
- **Expected Automatic Behavior:** `MeridianAIGateway` fails over across `gpt-5-mini`/`gpt-5.4` and `claude-haiku-4-5`/`claude-sonnet-4-6` before yielding errors (both `execute()` and pre-delta `stream_sse_chunks()`).
- **Investigation & Recovery:**
  1. Run `python -m challenges.ch15_production.desk metrics` and inspect `routing_breakdown` + `usage_ledger` rows in PostgreSQL.
  2. Check provider status dashboards and validate `.env` credentials (`GPT_ENDPOINT`, `GPT_API_KEY`, `CLAUDE_ENDPOINT`, `CLAUDE_API_KEY`).
  3. Confirm end-user error rate remains low (`success_rate >= 0.99`). If the primary provider stays degraded, swap candidate priority order in `MeridianAIGateway.select_route_with_reason()` or update model env vars (`GPT_MODEL`, `CLAUDE_MODEL`) and restart API pods cleanly.

---

## 2. Bad Release / `HIGH_ERROR_RATE` / `HIGH_TOOL_ERROR_RATE` / `LOW_ONLINE_EVAL` / `HIGH_COST_PER_TASK`

- **Symptoms:** Error rate exceeds `DESK_ALERT_ERROR_RATE` (`0.05`), tool errors exceed `DESK_ALERT_TOOL_ERROR_RATE` (`0.10`), cost/task spikes above `DESK_ALERT_COST_PER_TASK_USD` (`0.25`), or shadow comparison shows candidate regression.
- **Immediate Mitigation / Rollback:**
  1. Execute one-command rollback (clears canary/shadow state and restores `previous_release`):
     ```bash
     python -m challenges.ch15_production.desk rollback
     ```
  2. If only shadow traffic is degraded, disable shadow without touching active traffic:
     ```bash
     curl -X POST http://127.0.0.1:8080/v1/releases/shadow \
       -H "Authorization: Bearer $ADMIN_TOKEN" \
       -H "Content-Type: application/json" \
       -d '{"enabled": false}'
     ```
  3. Inspect `GET /health` and `GET /v1/metrics` to confirm `active_release` reverted and alert flags clear.
  4. Review failing redacted OTel traces (`GET /v1/traces` / `eval_store/traces/`) and verify negative feedback (`POST /v1/feedback`) landed in `eval_store/feedback_eval_cases.jsonl` so `desk deploy` blocks future regressions in CI.

---

## 3. API Replica Failure / Unhealthy Container

- **Symptoms:** Readiness probe `GET /health` returns 5xx or times out; edge load balancer drains pod; 502/504 spikes.
- **Recovery:**
  1. API replicas are stateless (UI sessions in Redis, durable state in PostgreSQL). Drain and restart the failed replica (`docker compose restart api` or pod restart).
  2. Verify Redis (`DESK_REDIS_URL`) and PostgreSQL (`DESK_DATABASE_URL`) connectivity from the restarted replica; confirm `DESK_REQUIRE_SHARED_STORAGE=1` passes startup checks.
  3. Confirm active user sessions continue uninterrupted (cookies validate against Redis `ui_session`).

---

## 4. Background Worker Crash, Lease Recovery & Duplicate-Side-Effect Prevention

- **Symptoms:** A job remains in `running` status after a worker process terminated or OOM-killed.
- **How Automatic Recovery Works:**
  1. **Exclusive Atomic Claiming:** Healthy workers poll PostgreSQL with `SELECT ... FOR UPDATE SKIP LOCKED` (`claim_next_unfinished_job`). Two active workers cannot claim the same unexpired job.
  2. **Lease & Heartbeat Expiration:** Workers hold a timed lease (`lease_owner`, `lease_expires_at`, `heartbeat_at`). While alive, `renew_job_lease()` extends the lease before every step. If a worker crashes, `lease_expires_at` expires and another worker reclaims the job from `checkpoint_step + 1`.
  3. **Idempotent Side-Effect Fence:** Before executing any step with external/workspace side effects, workers check `job_side_effects` (`effect_key = "<job_id>:step:<step>"`). Already-applied steps replay their saved receipt without re-calling upstream tools or double-writing artifacts. API job submission also honors `Idempotency-Key` / `idempotency_key` (`unique(tenant_id, idempotency_key)`).
- **Operator Recovery Steps:**
  1. Restart or scale out worker processes (`python -m challenges.ch15_production.desk serve`).
  2. Inspect job timeline via `GET /v1/jobs/{job_id}/events` (shows `lease_reclaimed` / `recovered` events if reclaimed after lease expiration).
  3. If a job is paused at `awaiting_approval`, check pending requests and submit manager sign-off to `POST /v1/webhooks/approvals/{job_id}`.

---

## 5. PostgreSQL Degradation or Connection Pool Exhaustion

- **Symptoms:** 503 errors on `/v1/jobs`, `/v1/chat`, `/v1/metrics`; DB connection timeouts in logs.
- **Recovery:**
  1. Check PostgreSQL health (`pg_isready`), active locks/long transactions (`pg_stat_activity`), and connection count.
  2. Do **not** downgrade production clusters to SQLite WAL (`DESK_REQUIRE_SHARED_STORAGE=1` prevents split-brain writes).
  3. Restart stalled DB connections or fail over to promoted PostgreSQL replica and update `DESK_DATABASE_URL`.
  4. Verify `GET /health` reports `"storage_backend": "postgresql"` and queued jobs resume cleanly.

---

## 6. Redis Outage (UI Sessions, Cache, Rate Windows)

- **Symptoms:** Elevated latency from cache misses, 401 logouts if ephemeral sessions flushed, or fail-closed errors when `DESK_REQUIRE_SHARED_STORAGE=1`.
- **Recovery:**
  1. Verify Redis process/cluster status (`redis-cli ping`) and memory usage (`INFO memory`).
  2. If Redis restarted empty: gateway cache (`gw_cache`) and rate windows rebuild cleanly on live traffic without data loss; affected UI users simply re-authenticate via `/v1/auth/session` or OIDC login.
  3. Confirm `/health` reports `"shared_state": "redis"`.

---

## 7. MCP Load Balancer & Upstream `meridian-ops` Instance Failure

- **Symptoms:** `GET http://127.0.0.1:8760/health` returns `"healthy_backends" < "total_backends"` or HTTP `503` if all upstreams are down; elevated tool error rate in `/v1/metrics`.
- **Expected Automatic Behavior:** `MCPLoadBalancer` probes `/health` on every upstream, trips the circuit breaker (`unhealthy_cooldown_seconds`) on 5xx/connection failures, and transparently retries `/mcp` calls on healthy instances while preserving `Authorization` and verified `X-Desk-*` identity/permission headers.
- **Recovery Steps:**
  1. Query `GET http://127.0.0.1:8760/health` to identify the unhealthy `instance_id` / URL and `last_error`.
  2. Restart the failed MCP backend:
     ```bash
     python -m challenges.ch08_mcp.desk serve --transport http --host 127.0.0.1 --port 8766
     ```
  3. Wait up to one cooldown/probe interval (`<= 10s`), then verify `healthy_backends == total_backends` on `GET /health`.
  4. Confirm unauthenticated requests are still rejected (`401`) and read-scoped callers cannot invoke write tools (`draft_email`).

---

## 8. Security / Tenant Budget / PII & Prompt Injection Incidents

- **Symptoms:** `403 TenantBudget`, `403 GatewayInputGuardrail`, `401 Unauthorized`, or `HIGH_COST_PER_TASK` alert.
- **Action:**
  1. Inspect per-tenant spend in `GET /v1/metrics` (`per_tenant_costs`) and verify tenant partition integrity.
  2. Revoke compromised tokens immediately via `POST /v1/admin/tokens/revoke` (admin only) or rotate credentials via `POST /v1/admin/tokens/rotate`.
  3. Audit redacted OTel spans (`GET /v1/traces`) to confirm zero raw SSNs, payment cards, or API keys persisted.
