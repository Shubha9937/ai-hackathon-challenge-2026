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
1. **Stateless Horizontal Scaling:** API nodes hold no in-memory conversation lock; job checkpoints, event streams, usage telemetry, and tenant partitions live in durable shared storage (`prod_store/`).
2. **Strict Tenant Isolation:** Every memory and vector query resolves inside `prod_store/tenants/<tenant_id>/` and checks `tenant_id` equality metadata.
3. **Resilient AI Gateway:** Combines task-tier model routing, prefix/response caching, per-user/tenant spend caps, guardrails, redacted OTel traces, and zero-error provider failover.
4. **Safe Release Lifecycle:** `desk deploy` runs Challenge 13's regression suite before flipping `active_release.json`, supports canary percentages, and reverts in one command (`desk rollback`).
