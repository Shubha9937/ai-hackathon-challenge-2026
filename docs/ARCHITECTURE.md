# Meridian Supply Co. — Desk Production Architecture (`Challenge 15`)

```mermaid
flowchart TB
    Client[Multi-User Client / SSE Stream / Approval Webhook] -->|Bearer Identity| API[Stateless Starlette API Service]
    API --> Auth[TenantPrincipal + Role / Permissions]
    Auth -->|Sync Chat / SSE| GW[Meridian AI Gateway]
    Auth -->|Long Tasks 202| Queue[(SQLite WAL Jobs & Events Queue)]
    Queue --> Workers[Stateless Worker Pool + Session Workdirs]
    Workers --> GW

    GW -->|Model Routing| Fast[Fast/Cheap Tier: Classification & Extraction]
    GW -->|Model Routing & Failover| Primary[GPT-6.2-Sol Primary]
    Primary -.->|Auto Failover on Outage/429| Backup[Claude-Sonnet-5-5 Backup]
    GW --> Guards[Input/Output Guardrails + PII Redacted OTel]
    GW --> Ledger[(Usage Ledger & Per-Tenant Budgets)]

    API & Workers --> Tenants[(Per-Tenant Memory & Vector Partitions)]
    Release[Release Manager: Canary / Shadow / 1-Step Rollback] -->|Eval Gate CI >= 90%| API
    Obs[Observability: p50/p95, Alerts, Admin UI, Feedback -> Eval Set] --> API
```

## Key Production Properties
1. **Stateless Horizontal Scaling:** API nodes hold no in-memory conversation or session lock. Production clusters configure PostgreSQL (`DESK_DATABASE_URL=postgresql://...`) for jobs, events, approvals, usage ledger, revocations, tenant artifacts, and releases, plus Redis (`DESK_REDIS_URL=redis://...` or `rediss://...`) for UI sessions, scoped response cache, and distributed rate windows (`DESK_REQUIRE_SHARED_STORAGE=1` fails closed otherwise). Local SQLite WAL (`platform.db`) and local directories are retained only for single-node dev/test.
2. **Strict Collision-Resistant Tenant Isolation:** Every tenant directory derives a SHA-256 partition slug (`<prefix>_<sha256>`) verified against `tenant_meta.json`, and shared DB queries scope every row by `tenant_id` (while AI Gateway caches key by `tenant_id + user_id + role + permission_mode`).
3. **Hardened Auth & Identity Propagation:** Production (`DESK_PRODUCTION_MODE=1`) forbids built-in demo tokens, supports OIDC/JWT (`RS256`/`ES256`/`HS256` with strict algorithm pinning, `exp`/`iss`/`aud`, and `jti` revocation), token expiry/revocation/rotation, CSRF + `HttpOnly; SameSite=Strict` cookies, write-scope enforcement, and MCP `read`/`write` scope propagation.
4. **Resilient AI Gateway & Fail-Closed Sandbox:** Combines task-tier model routing, tenant-scoped caching, per-user/tenant spend caps, guardrails, redacted OTel traces, and zero-error provider failover; untrusted code execution requires an OS-level Docker or bubblewrap sandbox and fails closed otherwise.
5. **Safe Release Lifecycle:** `desk deploy` runs Challenge 13's regression suite before updating the active release, supports canary percentages, and reverts in one command (`desk rollback`).
