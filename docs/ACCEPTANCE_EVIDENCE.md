# Challenge 15 Acceptance & Operational Verification Evidence

All verification results below were executed locally against the final repository state.

---

## 1. Full Test Suite (Challenges 1–15)

Command:
```bash
venv/bin/python -m pytest tests/ -q
```

Verified result:
```text
157 passed
```
*(Run in local offline mode using temporary SQLite stores, local Uvicorn HTTP/MCP processes on `127.0.0.1`, and mock/streaming provider harnesses without external cloud network calls.)*

### Covered Acceptance Checks in Automated Tests

| Acceptance Requirement | Automated Test Coverage |
|---|---|
| 50-concurrent-session load test (latency & 0 errors) & per-tenant cost report | `tests/test_ch15.py::test_load_50_concurrent_sessions_sse_and_per_tenant_cost_report` |
| Genuine incremental SSE streaming & mid-flight provider failover | `tests/test_ch15.py::test_chaos_provider_outage_failover_zero_user_errors`, `tests/test_ch15.py::test_genuine_incremental_sse_streaming_and_failover` |
| Worker crash recovery, lease exclusivity, lease-expiry reclaim & side-effect idempotency | `tests/test_ch15.py::test_chaos_long_job_survives_worker_restart_and_approval_webhook`, `tests/test_ch15.py::test_worker_atomic_leases_expiry_reclaim_and_idempotency` |
| Cross-tenant isolation (memory, documents, SHA-256 partition slugs, scoped cache) | `tests/test_ch15.py::test_tenant_a_cannot_retrieve_tenant_b_memories_or_documents`, `tests/test_ch15.py::test_tenant_id_collision_resistance_with_sha256_partitions`, `tests/test_ch15.py::test_cross_tenant_and_role_response_cache_isolation` |
| Read-only shadow rollout, tiered model routing quality, online evals & configurable alerts | `tests/test_ch15.py::test_read_only_shadow_deployment_and_routing_quality_and_observability` |
| User feedback flowing back into Challenge 13 regression eval dataset | `tests/test_ch13.py::test_feedback_dataset_integrates_into_eval_suite` |
| One-command eval-gated deploy blocking `--variant bad` & instant rollback | `tests/test_ch15.py::test_eval_gated_deploy_blocks_bad_release_and_one_step_rollback` |
| Multi-instance MCP load balancer, `/health` checks, scope propagation & live crash failover | `tests/test_ch08.py::test_mcp_load_balancer_health_failover_and_identity_propagation` |
| Shared Postgres/Redis horizontal session & state semantics | `tests/test_ch15.py::test_horizontal_scaling_multi_replica_sessions_shared_redis_and_fail_closed` |
| OIDC/JWT validation, expiry, revocation, rotation, workdir path traversal prevention | `tests/test_ch15.py::test_auth_hardening_oidc_jwt_expiry_revocation_rotation_and_write_scopes`, `tests/test_ch15.py::test_session_workdir_path_traversal_blocked_and_server_uuid_enforced` |

---

## 2. Live Pre-Cleanup Benchmark Capture

Before removing the temporary standalone runner, an integrated local Uvicorn + multi-process MCP run captured the following observed numbers on the exact same production code paths:
- **50-Session Load Test:** `50/50` passed (`0` errors), wall time `1.358s`, `p50_ms=587.54`, `p95_ms=756.01`.
- **Provider Kill Failover:** Sync HTTP `200` (`failover_used: true`, backup `claude`), SSE HTTP `200` (`event: delta` + `event: done`).
- **Worker Lease Recovery:** Active lease blocked early reclaim; expired lease reclaimed cleanly (`job_lease_reclaimed`) completing all `4` steps with zero duplicate step side effects.
- **Tiered Routing Eval:** `quality_pass_rate=1.0`, `fast_tier_savings_pct=87.4%` (`gpt-5-mini`/`claude-haiku-4-5` vs `gpt-5.4`).
- **Eval CI Gate & Rollback:** `--variant bad` blocked (`eval_pass_rate=0.6`), `--variant standard` passed (`0.9818`), rollback restored `v1.0.0`.
- **MCP Load Balancer Failover:** Unauthenticated `/mcp` rejected (`401`); after killing `mcp-1`, requests returned `200` served by `mcp-2` (`healthy_backends: 1`).

---

## 3. One-Command Production CLI Checks

```bash
# Eval-gated deploy (blocks bad prompt variant with exit code 1)
venv/bin/python -m challenges.ch15_production.desk deploy --version v1.1.0-bad --variant bad --min-pass-rate 0.90

# Verified deploy + instant rollback + dashboard report
venv/bin/python -m challenges.ch15_production.desk deploy --version v1.1.0 --variant standard --min-pass-rate 0.90
venv/bin/python -m challenges.ch15_production.desk rollback
venv/bin/python -m challenges.ch15_production.desk metrics
```
