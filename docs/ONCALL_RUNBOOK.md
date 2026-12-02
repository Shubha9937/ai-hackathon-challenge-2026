# Desk Production On-Call Runbook

Quick response procedures for production incidents in Meridian Desk (`challenges/ch15_production/`).

---

## 1. Alert: `PROVIDER_FAILOVER_ACTIVE` / Elevated Latency (`p95 > 5000ms`)
- **Symptoms:** `/v1/metrics` reports `failovers_triggered > 0` or `HIGH_LATENCY`.
- **Action:**
  1. Inspect `python -m challenges.ch15_production.desk metrics` to confirm whether `gpt` or `claude` is triggering failover.
  2. Verify API keys/quotas in `.env` and check upstream status.
  3. Confirm users experience `error_rate == 0.0` via automatic gateway backup routing; if latency persists, adjust `select_route()` priority in `gateway.py`.

## 2. Alert: `HIGH_ERROR_RATE (> 5%)` After a Release
- **Symptoms:** Canary error rate spikes or tool errors climb immediately after a deploy.
- **Action:**
  1. Execute instant one-step rollback:
     ```bash
     python -m challenges.ch15_production.desk rollback
     ```
  2. Verify `/health` confirms previous verified release version is active.
  3. Review failing OTel spans in `eval_store/traces/` and add any negative user feedback (`POST /v1/feedback`) into Challenge 13's eval dataset.

## 3. Stalled Background Job / Worker Crash
- **Symptoms:** A background job remains stuck in `running` after a worker process died.
- **Action:**
  1. Restart worker process (`python -m challenges.ch15_production.desk serve`).
  2. `BackgroundJobWorker.claim_next_unfinished_job()` automatically claims any unfinished `running` or `queued` job from `checkpoint_step + 1` with zero duplicate side effects.
  3. If paused at `awaiting_approval`, check `GET /v1/jobs/{job_id}/events` and post decision to `POST /v1/webhooks/approvals/{job_id}`.

## 4. Tenant Budget Exceeded / Suspicious Injection Spike
- **Symptoms:** Caller receives `403 TenantBudget` or `GatewayInputGuardrail`.
- **Action:**
  1. Review per-tenant breakdown via `GET /v1/metrics` (`per_tenant_costs`) and `GET /admin`.
  2. Confirm zero PII appeared in traces (`challenges/ch14_security/guardrails.py` `RedactedDeskTelemetry`).
  3. Approve legitimate quota increase on `TenantPrincipal.tenant_budget_usd` or revoke compromised Bearer token.
