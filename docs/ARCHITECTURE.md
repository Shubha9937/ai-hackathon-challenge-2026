# Meridian Supply Co. — Desk Production Architecture (`Challenge 15`)

```mermaid
flowchart TB
    Client["Multi-User Clients / SSE Streams / Approval Webhooks"] -->|Bearer / OIDC JWT + Cookies| LB["API Load Balancer / Edge Proxy"]
    LB --> API1["API Instance 1 (Stateless Starlette + Nonce CSP UI)"]
    LB --> API2["API Instance 2 (Stateless Starlette + Nonce CSP UI)"]

    API1 & API2 --> Redis[("Redis Cluster: UI Sessions, Scoped Response Cache, Rate Windows")]
    API1 & API2 --> PG[("PostgreSQL Primary: Jobs (FOR UPDATE SKIP LOCKED), Leases, Side-Effect Ledger, Approvals, Usage Ledger, Releases, Evals")]

    PG -->|"Atomic Claim + Lease Renewal (expires -> reclaim)"| W1["Worker Instance 1 (Heartbeats + UUID Workdirs + Idempotency Keys)"]
    PG -->|"Atomic Claim + Lease Renewal (expires -> reclaim)"| W2["Worker Instance 2 (Heartbeats + UUID Workdirs + Idempotency Keys)"]

    API1 & API2 & W1 & W2 --> GW["Meridian AI Gateway (Guardrails, Budgets, Caching, True Token SSE)"]
    GW -->|"fast_cheap tier: classification/extraction"| Fast["gpt-5-mini / claude-haiku-4-5"]
    GW -->|"strong_planning tier: planning/audit"| Strong["gpt-5.4 Primary -> claude-sonnet-4-6 Backup"]
    GW -.->|"Read-Only Shadow Mode (writes blocked)"| Shadow["Candidate Shadow Release Comparison"]

    API1 & API2 & W1 & W2 -->|"Identity + Scopes (Authorization + X-Desk-*)"| MCPLB["MCP Load Balancer (/health probes + Round-Robin + Failover)"]
    MCPLB --> MCP1["meridian-ops MCP Instance 1"]
    MCPLB --> MCP2["meridian-ops MCP Instance 2"]

    API1 & API2 & W1 & W2 --> TenantStore[("Tenant Partitions (PG tenant_documents/memories or SHA-256 dirs)")]
    Release["Release Manager (Ch13 Eval Gate >= 90%, Canary %, Shadow, 1-Step Rollback)"] --> PG
    Obs["Observability (p50/p95, Cost/Task, Tool Error Rate, Threshold Alerts, Online Eval Sampling, Feedback -> Ch13 Dataset)"] --> PG
    Obs --> Traces[("Redacted OTel Traces (eval_store/traces/)")]
```

## Production Components & Failover Architecture

1. **Stateless API Replicas (`challenges/ch15_production/server.py`):**
   - API instances store zero in-memory session or cache state (`DESK_REQUIRE_SHARED_STORAGE=1` fails closed in multi-replica deployments unless PostgreSQL and Redis are reachable).
   - Streams chat responses incrementally token-by-token (`POST /v1/chat/stream`) from `client.stream()` over `EventSourceResponse` with pre-token provider failover, live secret/PII redaction, `event: error` propagation, and final `event: done` usage/cost accounting.

2. **PostgreSQL Durable Queue, Leases & Idempotency (`challenges/ch15_production/storage.py`):**
   - **No SQLite WAL in multi-host production:** Production deployments persist `jobs`, `job_events`, `job_side_effects`, `usage_ledger`, `online_evals`, `shadow_comparisons`, `user_feedback`, `revoked_tokens`, `issued_tokens`, `tenant_memories`, `tenant_documents`, and release KV state in PostgreSQL (`DESK_DATABASE_URL=postgresql://...`). SQLite (`platform.db`) is restricted to local development/testing.
   - **Atomic Job Claiming & Worker Leases:** Workers claim queued jobs or jobs whose `lease_expires_at` has lapsed using `SELECT ... FOR UPDATE SKIP LOCKED`, preventing active concurrent workers from double-executing a running job.
   - **Heartbeats & Duplicate-Side-Effect Prevention:** `BackgroundJobWorker` renews its lease via `renew_job_lease()` before every step (fencing stale workers) and writes a permanent step idempotency record in `job_side_effects` (`effect_key = "<job_id>:step:<step>"`) plus HTTP `idempotency_key` deduplication on `POST /v1/jobs`.

3. **Redis Shared Ephemeral State (`challenges/ch15_production/shared_state.py`):**
   - Stores signed-in UI sessions (`__Host-desk_session` / `desk_session`), sliding 60-second distributed rate-limit counters, and tenant-/user-/permission-scoped gateway response cache entries (`DESK_REDIS_URL=redis://...` or `rediss://...`).

4. **Tiered Model Routing & Genuine Failover (`challenges/ch15_production/gateway.py`):**
   - Routes narrow classification and extraction tasks (`fast_cheap`) to `gpt-5-mini` / `claude-haiku-4-5`, and planning/complex tasks (`strong_planning`) to `gpt-5.4` / `claude-sonnet-4-6`, recording `route_tier` and `routing_reason` in both OTel spans and `usage_ledger`.
   - Automatically fails over across providers on API errors, 429s, or timeouts in both sync (`execute`) and SSE streaming (`stream_sse_chunks`) modes.

5. **Read-Only Shadow Deployment & Safe Releases (`challenges/ch15_production/release.py`):**
   - Candidate releases can run in non-blocking **shadow mode** (`shadow_enabled=True`) alongside active traffic using a forced `read-only` `TenantPrincipal`, `use_cache=False`, and explicit write-action blocking (`write_ops_blocked=True`).
   - Shadow outputs remain hidden from end users while `shadow_comparisons` compares latency, cost, errors, and quality scores against the active release.
   - `desk deploy` enforces Challenge 13's regression gate (`>= 90%` default) before promotion; `desk rollback` reverts active/canary/shadow config in one step.

6. **MCP Load Balancing & Identity Propagation (`challenges/ch08_mcp/load_balancer.py`):**
   - `MCPLoadBalancer` distributes stateless HTTP `/mcp` traffic round-robin across multiple `meridian-ops` instances, runs active `/health` probes + passive 5xx/connection circuit breaking, fails over failed calls onto healthy instances, and propagates verified Bearer identity and `X-Desk-*` tenant/role/scope headers.

7. **Production Observability & Continuous Eval Loop (`GET /v1/metrics`, `/admin`):**
   - Tracks `p50_latency_ms`, `p95_latency_ms`, `success_rate`, `cost_per_task_usd`, `tool_error_rate`, `failovers_triggered`, per-tenant spend (`per_tenant_costs`), online sampled trace evals (`online_evals`), shadow deltas (`shadow_summary`), and configurable threshold alerts (`DESK_ALERT_P95_MS`, `DESK_ALERT_ERROR_RATE`, `DESK_ALERT_TOOL_ERROR_RATE`, `DESK_ALERT_COST_PER_TASK_USD`).
   - Redacted user feedback (`POST /v1/feedback`) appends directly to Challenge 13's regression dataset (`eval_store/feedback_eval_cases.jsonl` / `DESK_FEEDBACK_DATASET_PATH`).
