"""SQLite-Backed Durable Workflow State-Graph Engine for Challenge 11.

Provides:
- Deterministic node-and-edge state graph execution (`add_node`, `add_edge`, `add_conditional_edge`)
- Durable checkpoints persisted in SQLite (`workflow_runs`, `workflow_checkpoints`)
- Full state transition audit trail & chronological timeline (`workflow_transitions`)
- Durable human-in-the-loop interrupt & resume (`paused_for_approval` -> `resume`)
- Atomic idempotency keys (`idempotency_keys`) ensuring side effects run strictly once
- Per-step retries with exponential backoff (`TransientStepError`)
- Stretch: 24h approval escalation check & checkpoint replay with changed prompts
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_WORKFLOW_DB = BASE_DIR / "workflow_store" / "workflows.db"

END = "__END__"


class TransientStepError(RuntimeError):
    """Recoverable step error eligible for automatic retry with backoff."""


@dataclass
class InterruptRequest:
    """Returned by a step when durable human input is required."""

    reason: str
    payload: Dict[str, Any] = field(default_factory=dict)
    resume_step: Optional[str] = None


@dataclass
class StepOutcome:
    """Explicit return value from workflow node functions."""

    state: Dict[str, Any]
    next_step: Optional[str] = None
    interrupt: Optional[InterruptRequest] = None
    status_override: Optional[str] = None


class StepContext:
    """Execution helpers exposed inside every workflow node."""

    def __init__(self, engine: "DurableWorkflowEngine", run_id: str, step_name: str):
        self.engine = engine
        self.run_id = run_id
        self.step_name = step_name

    def record_event(self, event_type: str, status: str = "ok", detail: Optional[Dict[str, Any]] = None) -> None:
        self.engine.record_transition(
            run_id=self.run_id,
            from_step=self.step_name,
            to_step=self.step_name,
            event_type=event_type,
            status=status,
            detail=detail or {},
        )

    def run_parallel(self, branches: Dict[str, Callable[[], Any]]) -> Dict[str, Any]:
        """Run independent branch callables concurrently and record branch transitions."""
        results: Dict[str, Any] = {}
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, len(branches))) as pool:
            future_map = {name: pool.submit(fn) for name, fn in branches.items()}
            for name, fut in future_map.items():
                results[name] = fut.result()
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        self.engine.record_transition(
            run_id=self.run_id,
            from_step=self.step_name,
            to_step=self.step_name,
            event_type="parallel_fan_out_join",
            status="ok",
            duration_ms=elapsed_ms,
            detail={"branches": list(branches.keys())},
        )
        return results

    def run_idempotent(
        self, key: str, fn: Callable[[], Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], bool]:
        """Execute side-effecting `fn` at most once per idempotency `key`.

        Returns (result_dict, was_newly_executed).
        """
        existing = self.engine.get_idempotent_result(key)
        if existing is not None:
            self.record_event("idempotency_hit", status="reused", detail={"key": key})
            return existing, False

        result = fn()
        inserted = self.engine.save_idempotent_result(key, self.run_id, self.step_name, result)
        if not inserted:
            cached = self.engine.get_idempotent_result(key) or result
            self.record_event("idempotency_race_hit", status="reused", detail={"key": key})
            return cached, False

        self.record_event("idempotency_committed", status="executed", detail={"key": key})
        return result, True


NodeFn = Callable[[Dict[str, Any], StepContext], StepOutcome]
RouterFn = Callable[[Dict[str, Any]], str]


@dataclass
class RunSnapshot:
    """Full persisted view of a workflow run."""

    run_id: str
    workflow_name: str
    status: str
    current_step: str
    state: Dict[str, Any]
    step_order: List[str]
    created_at: str
    updated_at: str
    paused_at: Optional[str] = None
    escalated: bool = False


class DurableWorkflowEngine:
    """Checkpoint-backed explicit workflow graph runner stored in SQLite."""

    def __init__(
        self,
        workflow_name: str,
        entry_point: str,
        db_path: Optional[Path] = None,
        max_retries: int = 3,
        backoff_base_seconds: float = 0.05,
    ):
        self.workflow_name = workflow_name
        self.entry_point = entry_point
        self.db_path = Path(db_path or DEFAULT_WORKFLOW_DB)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds

        self._nodes: Dict[str, NodeFn] = {}
        self._edges: Dict[str, str] = {}
        self._conditional_edges: Dict[str, RouterFn] = {}
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    run_id TEXT PRIMARY KEY,
                    workflow_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_step TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    step_order_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    paused_at TEXT,
                    escalated INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS workflow_transitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    from_step TEXT NOT NULL,
                    to_step TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempt INTEGER NOT NULL DEFAULT 1,
                    duration_ms REAL NOT NULL DEFAULT 0.0,
                    detail_json TEXT NOT NULL DEFAULT '{}',
                    timestamp TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS workflow_checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_name TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    step_order_json TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS idempotency_keys (
                    key TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    step_name TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    def add_node(self, name: str, fn: NodeFn) -> None:
        self._nodes[name] = fn

    def add_edge(self, from_step: str, to_step: str) -> None:
        self._edges[from_step] = to_step

    def add_conditional_edge(self, from_step: str, router_fn: RouterFn) -> None:
        self._conditional_edges[from_step] = router_fn

    def get_idempotent_result(self, key: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT result_json FROM idempotency_keys WHERE key = ?",
                (key,),
            ).fetchone()
            return json.loads(row["result_json"]) if row else None
        finally:
            conn.close()

    def save_idempotent_result(
        self, key: str, run_id: str, step_name: str, result: Dict[str, Any]
    ) -> bool:
        now = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            try:
                conn.execute(
                    "INSERT INTO idempotency_keys (key, run_id, step_name, result_json, created_at) VALUES (?, ?, ?, ?, ?)",
                    (key, run_id, step_name, json.dumps(result, ensure_ascii=False), now),
                )
                conn.commit()
                return True
            except sqlite3.IntegrityError:
                return False
        finally:
            conn.close()

    def record_transition(
        self,
        run_id: str,
        from_step: str,
        to_step: str,
        event_type: str,
        status: str,
        attempt: int = 1,
        duration_ms: float = 0.0,
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO workflow_transitions
                (run_id, from_step, to_step, event_type, status, attempt, duration_ms, detail_json, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    from_step,
                    to_step,
                    event_type,
                    status,
                    attempt,
                    duration_ms,
                    json.dumps(detail or {}, ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def _save_checkpoint(
        self,
        run_id: str,
        status: str,
        current_step: str,
        state: Dict[str, Any],
        step_order: List[str],
        save_history: bool = True,
        paused_at: Optional[str] = None,
        escalated: Optional[bool] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        state_str = json.dumps(state, ensure_ascii=False)
        order_str = json.dumps(step_order, ensure_ascii=False)
        conn = self._connect()
        try:
            existing = conn.execute(
                "SELECT paused_at, escalated FROM workflow_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            paused_val = paused_at if paused_at is not None else (existing["paused_at"] if existing else None)
            esc_val = int(escalated) if escalated is not None else (existing["escalated"] if existing else 0)
            if status != "paused_for_approval" and paused_at is None and existing and status in {"running", "completed", "rejected"}:
                if status in {"completed", "rejected"}:
                    paused_val = existing["paused_at"]

            conn.execute(
                """
                INSERT INTO workflow_runs (run_id, workflow_name, status, current_step, state_json, step_order_json, created_at, updated_at, paused_at, escalated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status=excluded.status,
                    current_step=excluded.current_step,
                    state_json=excluded.state_json,
                    step_order_json=excluded.step_order_json,
                    updated_at=excluded.updated_at,
                    paused_at=excluded.paused_at,
                    escalated=excluded.escalated
                """,
                (run_id, self.workflow_name, status, current_step, state_str, order_str, now, now, paused_val, esc_val),
            )
            if save_history and current_step != END:
                conn.execute(
                    "INSERT INTO workflow_checkpoints (run_id, step_name, state_json, step_order_json, timestamp) VALUES (?, ?, ?, ?, ?)",
                    (run_id, current_step, state_str, order_str, now),
                )
            conn.commit()
        finally:
            conn.close()

    def get_run(self, run_id: str) -> RunSnapshot:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM workflow_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                raise KeyError(f"Workflow run '{run_id}' not found.")
            return RunSnapshot(
                run_id=row["run_id"],
                workflow_name=row["workflow_name"],
                status=row["status"],
                current_step=row["current_step"],
                state=json.loads(row["state_json"]),
                step_order=json.loads(row["step_order_json"]),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                paused_at=row["paused_at"],
                escalated=bool(row["escalated"]),
            )
        finally:
            conn.close()

    def list_runs(self, limit: int = 25) -> List[RunSnapshot]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM workflow_runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                RunSnapshot(
                    run_id=r["run_id"],
                    workflow_name=r["workflow_name"],
                    status=r["status"],
                    current_step=r["current_step"],
                    state=json.loads(r["state_json"]),
                    step_order=json.loads(r["step_order_json"]),
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    paused_at=r["paused_at"],
                    escalated=bool(r["escalated"]),
                )
                for r in rows
            ]
        finally:
            conn.close()

    def get_timeline(self, run_id: str) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM workflow_transitions WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "from_step": r["from_step"],
                    "to_step": r["to_step"],
                    "event_type": r["event_type"],
                    "status": r["status"],
                    "attempt": r["attempt"],
                    "duration_ms": r["duration_ms"],
                    "detail": json.loads(r["detail_json"]),
                    "timestamp": r["timestamp"],
                }
                for r in rows
            ]
        finally:
            conn.close()

    def format_timeline(self, run_id: str) -> str:
        snap = self.get_run(run_id)
        events = self.get_timeline(run_id)
        lines = [
            f"Workflow Timeline | run_id={snap.run_id} | status={snap.status} | steps={' -> '.join(snap.step_order)}",
            "-" * 88,
        ]
        for ev in events:
            detail_str = json.dumps(ev["detail"], ensure_ascii=False) if ev["detail"] else ""
            if len(detail_str) > 100:
                detail_str = detail_str[:100] + "..."
            lines.append(
                f"  #{ev['id']:02d} [{ev['timestamp'][:19]}] {ev['from_step']} -> {ev['to_step']} | "
                f"{ev['event_type']} ({ev['status']}, try={ev['attempt']}, {ev['duration_ms']:.1f}ms) {detail_str}"
            )
        return "\n".join(lines)

    def start(self, initial_state: Dict[str, Any], run_id: Optional[str] = None) -> RunSnapshot:
        """Create a new durable workflow run and execute until completion or interrupt."""
        rid = run_id or f"wf_{uuid.uuid4().hex[:10]}"
        state = dict(initial_state)
        self._save_checkpoint(rid, "running", self.entry_point, state, [], save_history=True)
        self.record_transition(rid, "START", self.entry_point, "workflow_started", "running")
        return self._execute_from(rid, self.entry_point, state, [])

    def resume(
        self,
        run_id: str,
        human_input: Optional[Dict[str, Any]] = None,
        from_step: Optional[str] = None,
    ) -> RunSnapshot:
        """Resume a paused or crashed run cleanly from its last SQLite checkpoint."""
        snap = self.get_run(run_id)
        if snap.status in {"completed", "rejected"} and from_step is None:
            return snap

        state = dict(snap.state)
        step_order = list(snap.step_order)
        if human_input is not None:
            state["human_decision"] = dict(human_input)
            self.record_transition(
                run_id,
                snap.current_step,
                snap.current_step,
                "human_decision_received",
                "ok",
                detail=dict(human_input),
            )

        target_step = from_step or snap.current_step
        self._save_checkpoint(run_id, "running", target_step, state, step_order, save_history=False)
        return self._execute_from(run_id, target_step, state, step_order)

    def replay_from_step(
        self,
        run_id: str,
        step_name: str,
        prompt_overrides: Optional[Dict[str, str]] = None,
    ) -> RunSnapshot:
        """Stretch: restore state at a checkpoint step and replay forward with a changed prompt."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM workflow_checkpoints WHERE run_id = ? AND step_name = ? ORDER BY id DESC LIMIT 1",
                (run_id, step_name),
            ).fetchone()
            if not row:
                raise KeyError(f"No checkpoint found for run_id='{run_id}' at step='{step_name}'")
            state = json.loads(row["state_json"])
            step_order = json.loads(row["step_order_json"])
        finally:
            conn.close()

        if prompt_overrides:
            existing_overrides = dict(state.get("prompt_overrides", {}))
            existing_overrides.update(prompt_overrides)
            state["prompt_overrides"] = existing_overrides

        self.record_transition(
            run_id,
            "REPLAY",
            step_name,
            "checkpoint_replay",
            "running",
            detail={"prompt_overrides": list((prompt_overrides or {}).keys())},
        )
        # Allow notification replay when testing prompt tweaks cleanly
        if step_name == "notify_customer":
            state["replay_nonce"] = uuid.uuid4().hex[:6]

        self._save_checkpoint(run_id, "running", step_name, state, step_order, save_history=False)
        return self._execute_from(run_id, step_name, state, step_order)

    def check_escalations(
        self, max_wait_hours: float = 24.0, now: Optional[datetime] = None
    ) -> List[str]:
        """Stretch: escalate runs waiting for human approval longer than `max_wait_hours`."""
        ref_now = now or datetime.now(timezone.utc)
        cutoff = ref_now - timedelta(hours=max_wait_hours)
        escalated_ids: List[str] = []

        for snap in self.list_runs(limit=100):
            if snap.status != "paused_for_approval" or snap.escalated or not snap.paused_at:
                continue
            paused_dt = datetime.fromisoformat(snap.paused_at)
            if paused_dt.tzinfo is None:
                paused_dt = paused_dt.replace(tzinfo=timezone.utc)
            if paused_dt <= cutoff:
                new_state = dict(snap.state)
                new_state["escalated_reason"] = f"Approval SLA breached (> {max_wait_hours}h)"
                self._save_checkpoint(
                    snap.run_id,
                    "escalated",
                    snap.current_step,
                    new_state,
                    snap.step_order,
                    save_history=False,
                    escalated=True,
                )
                self.record_transition(
                    snap.run_id,
                    snap.current_step,
                    "ESCALATION_QUEUE",
                    "approval_sla_escalated",
                    "escalated",
                    detail={"wait_hours": round((ref_now - paused_dt).total_seconds() / 3600.0, 2)},
                )
                escalated_ids.append(snap.run_id)
        return escalated_ids

    def _resolve_next_step(self, step_name: str, outcome: StepOutcome) -> str:
        if outcome.next_step:
            return outcome.next_step
        if step_name in self._conditional_edges:
            return self._conditional_edges[step_name](outcome.state)
        return self._edges.get(step_name, END)

    def _execute_from(
        self,
        run_id: str,
        start_step: str,
        state: Dict[str, Any],
        step_order: List[str],
    ) -> RunSnapshot:
        current = start_step
        cur_state = dict(state)
        cur_order = list(step_order)
        final_status_override: Optional[str] = None

        while current != END:
            if current not in self._nodes:
                self._save_checkpoint(run_id, "failed", current, cur_state, cur_order, save_history=False)
                self.record_transition(run_id, current, END, "step_missing", "failed")
                raise KeyError(f"Unknown workflow node: '{current}'")

            # Snapshot before executing node so replay/crash recovery has exact pre-step state
            self._save_checkpoint(run_id, "running", current, cur_state, cur_order, save_history=True)

            node_fn = self._nodes[current]
            ctx = StepContext(self, run_id, current)
            outcome: Optional[StepOutcome] = None

            for attempt in range(1, self.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    outcome = node_fn(dict(cur_state), ctx)
                    dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    break
                except TransientStepError as exc:
                    dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.record_transition(
                        run_id,
                        current,
                        current,
                        "step_retry",
                        "retrying" if attempt < self.max_retries else "failed",
                        attempt=attempt,
                        duration_ms=dur_ms,
                        detail={"error": str(exc)},
                    )
                    if attempt >= self.max_retries:
                        cur_state["error"] = str(exc)
                        self._save_checkpoint(run_id, "failed", current, cur_state, cur_order, save_history=False)
                        raise
                    time.sleep(self.backoff_base_seconds * (2 ** (attempt - 1)))
                except Exception as exc:
                    dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    cur_state["error"] = str(exc)
                    self.record_transition(
                        run_id,
                        current,
                        END,
                        "step_error",
                        "failed",
                        attempt=attempt,
                        duration_ms=dur_ms,
                        detail={"error": str(exc)},
                    )
                    self._save_checkpoint(run_id, "failed", current, cur_state, cur_order, save_history=False)
                    raise

            assert outcome is not None
            cur_state = dict(outcome.state)
            if not cur_order or cur_order[-1] != current:
                cur_order.append(current)
            if outcome.status_override:
                final_status_override = outcome.status_override

            # Check durable interrupt (pause for human approval)
            if outcome.interrupt is not None:
                resume_at = outcome.interrupt.resume_step or current
                paused_ts = datetime.now(timezone.utc).isoformat()
                cur_state["interrupt_payload"] = dict(outcome.interrupt.payload)
                self.record_transition(
                    run_id,
                    current,
                    resume_at,
                    "interrupt_paused",
                    "paused_for_approval",
                    attempt=attempt,
                    duration_ms=dur_ms,
                    detail={"reason": outcome.interrupt.reason, **outcome.interrupt.payload},
                )
                self._save_checkpoint(
                    run_id,
                    "paused_for_approval",
                    resume_at,
                    cur_state,
                    cur_order,
                    save_history=True,
                    paused_at=paused_ts,
                )
                return self.get_run(run_id)

            next_step = self._resolve_next_step(current, outcome)
            self.record_transition(
                run_id,
                current,
                next_step,
                "step_completed",
                "ok",
                attempt=attempt,
                duration_ms=dur_ms,
            )
            current = next_step

        final_status = final_status_override or ("rejected" if cur_state.get("route") == "reject" else "completed")
        self._save_checkpoint(run_id, final_status, END, cur_state, cur_order, save_history=False)
        self.record_transition(run_id, cur_order[-1] if cur_order else self.entry_point, END, "workflow_finished", final_status)
        return self.get_run(run_id)
