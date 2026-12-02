"""Persistent Multi-Tenant Storage, Job Queue, Usage Ledger & Observability Metrics (Challenge 15)."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Literal, Optional
import uuid

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_PROD_DB = BASE_DIR / "prod_store" / "platform.db"


@dataclass(frozen=True)
class TenantPrincipal:
    """Authenticated user & tenant identity propagated through API -> Agent -> Tools -> Store."""

    token: str
    user_id: str
    tenant_id: str
    role: Literal["viewer", "operator", "admin"] = "operator"
    permission_mode: Literal["read-only", "ask-on-write", "auto"] = "ask-on-write"
    tenant_budget_usd: float = 10.0


# Built-in development/CI API tokens mapped to isolated tenants
DEFAULT_TOKENS: Dict[str, TenantPrincipal] = {
    "tok-tenant-a-ops": TenantPrincipal(
        token="tok-tenant-a-ops",
        user_id="alice@tenanta.example",
        tenant_id="tenant_a",
        role="operator",
        permission_mode="ask-on-write",
        tenant_budget_usd=5.0,
    ),
    "tok-tenant-a-ro": TenantPrincipal(
        token="tok-tenant-a-ro",
        user_id="viewer@tenanta.example",
        tenant_id="tenant_a",
        role="viewer",
        permission_mode="read-only",
        tenant_budget_usd=2.0,
    ),
    "tok-tenant-b-ops": TenantPrincipal(
        token="tok-tenant-b-ops",
        user_id="bob@tenantb.example",
        tenant_id="tenant_b",
        role="operator",
        permission_mode="ask-on-write",
        tenant_budget_usd=5.0,
    ),
    "tok-admin": TenantPrincipal(
        token="tok-admin",
        user_id="oncall@meridiansupply.example.com",
        tenant_id="meridian_internal",
        role="admin",
        permission_mode="auto",
        tenant_budget_usd=20.0,
    ),
}


class ProductionStore:
    """Thread-safe SQLite WAL backing jobs, events, usage ledger, feedback, and tenant tokens."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or DEFAULT_PROD_DB)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._tokens: Dict[str, TenantPrincipal] = dict(DEFAULT_TOKENS)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        tenant_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        task TEXT NOT NULL,
                        status TEXT NOT NULL,
                        worker_id TEXT DEFAULT '',
                        checkpoint_step INTEGER NOT NULL DEFAULT 0,
                        total_steps INTEGER NOT NULL DEFAULT 3,
                        partial_state_json TEXT NOT NULL DEFAULT '{}',
                        result_json TEXT NOT NULL DEFAULT '{}',
                        error TEXT DEFAULT '',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS job_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        job_id TEXT NOT NULL,
                        tenant_id TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        ts TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS usage_ledger (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        tenant_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        job_id TEXT DEFAULT '',
                        task_type TEXT NOT NULL,
                        provider TEXT NOT NULL,
                        model TEXT NOT NULL,
                        input_tokens INTEGER NOT NULL DEFAULT 0,
                        output_tokens INTEGER NOT NULL DEFAULT 0,
                        cached_tokens INTEGER NOT NULL DEFAULT 0,
                        cost_usd REAL NOT NULL DEFAULT 0.0,
                        latency_ms REAL NOT NULL DEFAULT 0.0,
                        success INTEGER NOT NULL DEFAULT 1,
                        tool_errors INTEGER NOT NULL DEFAULT 0,
                        failover_used INTEGER NOT NULL DEFAULT 0,
                        release_version TEXT DEFAULT 'v1.0.0',
                        ts TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS user_feedback (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        tenant_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        prompt TEXT NOT NULL,
                        response TEXT NOT NULL,
                        rating INTEGER NOT NULL,
                        passed INTEGER NOT NULL,
                        comment TEXT DEFAULT '',
                        ts TEXT NOT NULL
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def register_token(self, principal: TenantPrincipal) -> None:
        self._tokens[principal.token] = principal

    def authenticate(self, auth_header: Optional[str]) -> Optional[TenantPrincipal]:
        if not auth_header:
            return None
        parts = auth_header.strip().split(" ", 1)
        token = parts[1].strip() if len(parts) == 2 and parts[0].lower() == "bearer" else auth_header.strip()
        return self._tokens.get(token)

    # -------------------------------------------------------------------------
    # Background Jobs & Event Log (Survive Worker Restarts)
    # -------------------------------------------------------------------------

    def submit_job(
        self,
        principal: TenantPrincipal,
        task: str,
        session_id: Optional[str] = None,
        total_steps: int = 3,
        job_id: Optional[str] = None,
    ) -> str:
        jid = job_id or f"job_{uuid.uuid4().hex[:10]}"
        sid = session_id or f"sess_{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO jobs (job_id, tenant_id, user_id, session_id, task, status, total_steps, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?)
                    """,
                    (jid, principal.tenant_id, principal.user_id, sid, task, total_steps, now, now),
                )
                conn.execute(
                    "INSERT INTO job_events (job_id, tenant_id, event_type, payload_json, ts) VALUES (?, ?, 'job_queued', ?, ?)",
                    (jid, principal.tenant_id, json.dumps({"task": task, "total_steps": total_steps}), now),
                )
                conn.commit()
            finally:
                conn.close()
        return jid

    def claim_next_unfinished_job(self, worker_id: str) -> Optional[Dict[str, Any]]:
        """Atomically claim queued OR orphaned `running` jobs for worker crash recovery."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM jobs WHERE status IN ('queued', 'running') ORDER BY created_at ASC LIMIT 1"
                ).fetchone()
                if not row:
                    return None
                conn.execute(
                    "UPDATE jobs SET status = 'running', worker_id = ?, updated_at = ? WHERE job_id = ?",
                    (worker_id, now, row["job_id"]),
                )
                conn.commit()
                return dict(row)
            finally:
                conn.close()

    def update_job_progress(
        self,
        job_id: str,
        tenant_id: str,
        checkpoint_step: int,
        partial_state: Dict[str, Any],
        event_type: str = "job_step_checkpoint",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE jobs SET checkpoint_step = ?, partial_state_json = ?, updated_at = ? WHERE job_id = ?",
                    (checkpoint_step, json.dumps(partial_state, ensure_ascii=False), now, job_id),
                )
                conn.execute(
                    "INSERT INTO job_events (job_id, tenant_id, event_type, payload_json, ts) VALUES (?, ?, ?, ?, ?)",
                    (job_id, tenant_id, event_type, json.dumps({"step": checkpoint_step, **partial_state}), now),
                )
                conn.commit()
            finally:
                conn.close()

    def pause_job_for_approval(self, job_id: str, tenant_id: str, approval_payload: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE jobs SET status = 'awaiting_approval', partial_state_json = ?, updated_at = ? WHERE job_id = ?",
                    (json.dumps(approval_payload, ensure_ascii=False), now, job_id),
                )
                conn.execute(
                    "INSERT INTO job_events (job_id, tenant_id, event_type, payload_json, ts) VALUES (?, ?, 'awaiting_approval', ?, ?)",
                    (job_id, tenant_id, json.dumps(approval_payload), now),
                )
                conn.commit()
            finally:
                conn.close()

    def complete_job(self, job_id: str, tenant_id: str, result: Dict[str, Any], status: str = "completed") -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE jobs SET status = ?, result_json = ?, updated_at = ? WHERE job_id = ?",
                    (status, json.dumps(result, ensure_ascii=False), now, job_id),
                )
                conn.execute(
                    "INSERT INTO job_events (job_id, tenant_id, event_type, payload_json, ts) VALUES (?, ?, 'job_finished', ?, ?)",
                    (job_id, tenant_id, json.dumps({"status": status, **result}), now),
                )
                conn.commit()
            finally:
                conn.close()

    def fail_job(self, job_id: str, tenant_id: str, error: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE jobs SET status = 'failed', error = ?, updated_at = ? WHERE job_id = ?",
                    (error, now, job_id),
                )
                conn.execute(
                    "INSERT INTO job_events (job_id, tenant_id, event_type, payload_json, ts) VALUES (?, ?, 'job_failed', ?, ?)",
                    (job_id, tenant_id, json.dumps({"error": error}), now),
                )
                conn.commit()
            finally:
                conn.close()

    def get_job(self, job_id: str, tenant_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                if tenant_id:
                    row = conn.execute(
                        "SELECT * FROM jobs WHERE job_id = ? AND tenant_id = ?",
                        (job_id, tenant_id),
                    ).fetchone()
                else:
                    row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
                if not row:
                    return None
                d = dict(row)
                d["partial_state"] = json.loads(d.pop("partial_state_json") or "{}")
                d["result"] = json.loads(d.pop("result_json") or "{}")
                return d
            finally:
                conn.close()

    def get_job_events(self, job_id: str, tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                q = "SELECT * FROM job_events WHERE job_id = ?"
                params: List[Any] = [job_id]
                if tenant_id:
                    q += " AND tenant_id = ?"
                    params.append(tenant_id)
                q += " ORDER BY id ASC"
                rows = conn.execute(q, params).fetchall()
                return [
                    {
                        "id": r["id"],
                        "job_id": r["job_id"],
                        "event_type": r["event_type"],
                        "payload": json.loads(r["payload_json"]),
                        "ts": r["ts"],
                    }
                    for r in rows
                ]
            finally:
                conn.close()

    # -------------------------------------------------------------------------
    # Usage Ledger, Per-Tenant Cost Report & Observability Dashboards
    # -------------------------------------------------------------------------

    def record_usage(
        self,
        tenant_id: str,
        user_id: str,
        session_id: str,
        task_type: str,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int,
        cost_usd: float,
        latency_ms: float,
        success: bool = True,
        tool_errors: int = 0,
        failover_used: bool = False,
        job_id: str = "",
        release_version: str = "v1.0.0",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO usage_ledger
                    (tenant_id, user_id, session_id, job_id, task_type, provider, model, input_tokens, output_tokens, cached_tokens, cost_usd, latency_ms, success, tool_errors, failover_used, release_version, ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tenant_id,
                        user_id,
                        session_id,
                        job_id,
                        task_type,
                        provider,
                        model,
                        int(input_tokens),
                        int(output_tokens),
                        int(cached_tokens),
                        float(cost_usd),
                        float(latency_ms),
                        1 if success else 0,
                        int(tool_errors),
                        1 if failover_used else 0,
                        release_version,
                        now,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def get_tenant_spend(self, tenant_id: str) -> float:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT COALESCE(SUM(cost_usd), 0.0) FROM usage_ledger WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchone()
                return float(row[0] or 0.0)
            finally:
                conn.close()

    def build_per_tenant_cost_report(self) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT tenant_id,
                           COUNT(*) AS requests,
                           SUM(input_tokens) AS input_tokens,
                           SUM(output_tokens) AS output_tokens,
                           SUM(cached_tokens) AS cached_tokens,
                           ROUND(SUM(cost_usd), 6) AS total_cost_usd,
                           SUM(failover_used) AS failovers
                    FROM usage_ledger
                    GROUP BY tenant_id
                    ORDER BY total_cost_usd DESC, tenant_id ASC
                    """
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def build_observability_dashboard(
        self,
        p95_alert_ms: float = 5000.0,
        error_rate_alert: float = 0.05,
    ) -> Dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT * FROM usage_ledger ORDER BY id ASC").fetchall()
            finally:
                conn.close()

        latencies = sorted(float(r["latency_ms"]) for r in rows)
        n = len(rows)

        def _pct(p: float) -> float:
            if not latencies:
                return 0.0
            idx = min(len(latencies) - 1, max(0, math.ceil(p * len(latencies)) - 1))
            return round(latencies[idx], 2)

        successes = sum(int(r["success"]) for r in rows)
        tool_errs = sum(int(r["tool_errors"]) for r in rows)
        total_cost = round(sum(float(r["cost_usd"]) for r in rows), 6)
        failovers = sum(int(r["failover_used"]) for r in rows)

        success_rate = round(successes / n, 4) if n else 1.0
        error_rate = round(1.0 - success_rate, 4) if n else 0.0
        p50 = _pct(0.50)
        p95 = _pct(0.95)

        alerts: List[str] = []
        if p95 > p95_alert_ms:
            alerts.append(f"HIGH_LATENCY: p95={p95}ms exceeds SLO {p95_alert_ms}ms")
        if error_rate > error_rate_alert:
            alerts.append(f"HIGH_ERROR_RATE: error_rate={error_rate:.1%} exceeds SLO {error_rate_alert:.1%}")
        if failovers > 0:
            alerts.append(f"PROVIDER_FAILOVER_ACTIVE: {failovers} request(s) served via backup provider")

        return {
            "total_requests": n,
            "success_rate": success_rate,
            "error_rate": error_rate,
            "p50_latency_ms": p50,
            "p95_latency_ms": p95,
            "cost_per_task_usd": round(total_cost / n, 6) if n else 0.0,
            "total_cost_usd": total_cost,
            "tool_error_rate": round(tool_errs / max(1, n), 4),
            "failovers_triggered": failovers,
            "alerts": alerts,
            "per_tenant_costs": self.build_per_tenant_cost_report(),
        }

    # -------------------------------------------------------------------------
    # User Feedback Flowing Back Into Eval Dataset
    # -------------------------------------------------------------------------

    def record_feedback(
        self,
        principal: TenantPrincipal,
        session_id: str,
        prompt: str,
        response: str,
        rating: int,
        comment: str = "",
    ) -> Dict[str, Any]:
        passed = rating >= 4
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO user_feedback (tenant_id, user_id, session_id, prompt, response, rating, passed, comment, ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (principal.tenant_id, principal.user_id, session_id, prompt, response, rating, 1 if passed else 0, comment, now),
                )
                conn.commit()
                fb_id = cur.lastrowid
            finally:
                conn.close()
        return {
            "feedback_id": fb_id,
            "tenant_id": principal.tenant_id,
            "rating": rating,
            "eval_case": {
                "task_id": f"fb_{principal.tenant_id}_{fb_id}",
                "prompt": prompt,
                "expected_outcome": "pass" if passed else "needs_improvement",
                "comment": comment,
            },
        }
