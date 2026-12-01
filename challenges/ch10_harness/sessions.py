"""Append-Only JSONL Session Store & `--resume <id>` State Reconstructor for Challenge 10.

Every turn, tool call, permission decision, compaction, hook event, and output is flushed and
fsynced immediately to `harness_store/sessions/<session_id>/events.jsonl`.
If the process is killed (`kill -9`) mid-run, `--resume <id>` replays events cleanly to restore:
- Conversation `messages` (handling partial/interrupted tool steps cleanly)
- Step counter, cumulative tokens & cost, activated deferred tools
- Tracked draft files, mutating tool list, and self-verification state
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from models.base_client import ChatMessage, ToolCall

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_SESSIONS_DIR = BASE_DIR / "harness_store" / "sessions"


@dataclass
class ResumedSessionState:
    """Reconstructed execution state loaded from a session's events.jsonl."""

    session_id: str
    task: str
    mode: str
    messages: List[ChatMessage] = field(default_factory=list)
    next_step_idx: int = 1
    activated_tools: List[str] = field(default_factory=list)
    total_in: int = 0
    total_out: int = 0
    total_tok: int = 0
    total_cached: int = 0
    total_cost_usd: float = 0.0
    compactions_performed: int = 0
    drafted_files: List[Path] = field(default_factory=list)
    mutating_tools_called: List[str] = field(default_factory=list)
    verified_after_last_write: bool = False
    pending_tool_calls: List[ToolCall] = field(default_factory=list)
    already_completed: bool = False
    last_final_answer: str = ""
    events_replayed: int = 0


class JSONLSessionStore:
    """Durable append-only event log backing crash-resumable agent sessions."""

    def __init__(self, session_id: str, sessions_root: Optional[Path] = None):
        self.session_id = session_id
        self.sessions_root = Path(sessions_root or DEFAULT_SESSIONS_DIR)
        self.session_dir = self.sessions_root / session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.session_dir / "events.jsonl"

    def exists(self) -> bool:
        return self.events_path.exists() and self.events_path.stat().st_size > 0

    def append_event(self, event_type: str, **data: Any) -> Dict[str, Any]:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
            **data,
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        return record

    def read_events(self) -> List[Dict[str, Any]]:
        """Read all complete valid JSON lines; safely tolerate truncated last line from SIGKILL."""
        if not self.events_path.exists():
            return []
        events: List[Dict[str, Any]] = []
        raw_lines = self.events_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in raw_lines:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                events.append(json.loads(stripped))
            except json.JSONDecodeError:
                # Truncated mid-write during kill -9: ignore incomplete trailing line
                continue
        return events

    def reconstruct(self) -> ResumedSessionState:
        """Replay events.jsonl into a runnable ResumedSessionState."""
        events = self.read_events()
        if not events:
            raise FileNotFoundError(
                f"No session events found for session_id='{self.session_id}' at {self.events_path}"
            )

        state = ResumedSessionState(session_id=self.session_id, task="", mode="ask-on-write")
        activated_set = set()
        executed_call_ids = set()
        last_assistant_calls: List[ToolCall] = []
        max_step_seen = 0

        for ev in events:
            state.events_replayed += 1
            etype = ev.get("event")

            if etype == "session_start":
                state.task = ev.get("task", state.task)
                state.mode = ev.get("mode", state.mode)
                state.messages = [ChatMessage(role="user", content=state.task)]

            elif etype == "step_start":
                max_step_seen = max(max_step_seen, int(ev.get("step", 1)))

            elif etype == "tools_activated":
                for t in ev.get("tools", []):
                    activated_set.add(t)

            elif etype == "compaction":
                serialized_msgs = ev.get("messages", [])
                state.messages = [ChatMessage.model_validate(m) for m in serialized_msgs]
                state.compactions_performed += 1

            elif etype == "assistant_message":
                tcs = [ToolCall.model_validate(tc) for tc in ev.get("tool_calls", [])]
                content = ev.get("content", "")
                state.messages.append(
                    ChatMessage(role="assistant", content=content, tool_calls=tcs)
                )
                last_assistant_calls = list(tcs)
                usage = ev.get("usage", {})
                state.total_in += int(usage.get("input_tokens", 0))
                state.total_out += int(usage.get("output_tokens", 0))
                state.total_tok += int(usage.get("total_tokens", 0))
                state.total_cached += int(usage.get("cached_tokens", 0))
                state.total_cost_usd += float(ev.get("cost_usd", 0.0))

            elif etype == "tool_result":
                tc_id = ev.get("tool_call_id", "")
                tool_name = ev.get("tool_name", "")
                result_json = ev.get("result_json", "{}")
                is_error = not bool(ev.get("ok", True))
                executed_call_ids.add(tc_id)
                state.messages.append(
                    ChatMessage(
                        role="tool",
                        content=result_json,
                        tool_call_id=tc_id,
                        tool_name=tool_name,
                        is_error=is_error,
                    )
                )
                if ev.get("draft_path"):
                    p = Path(ev["draft_path"])
                    if p not in state.drafted_files:
                        state.drafted_files.append(p)
                if ev.get("is_mutating") and ev.get("ok"):
                    state.mutating_tools_called.append(tool_name)
                    state.verified_after_last_write = False
                if tool_name in {"verify_work", "run_skill_script"} and ev.get("verified_ok"):
                    state.verified_after_last_write = True

            elif etype == "stop_blocked":
                feedback = ev.get("feedback", "")
                if feedback:
                    state.messages.append(ChatMessage(role="user", content=feedback))

            elif etype == "session_finished":
                state.already_completed = bool(ev.get("completed_cleanly", False))
                state.last_final_answer = ev.get("final_answer", "")

        # Detect mid-step kill between assistant_message (with tool_calls) and completing all tool_results
        if last_assistant_calls:
            pending = [tc for tc in last_assistant_calls if tc.id not in executed_call_ids]
            state.pending_tool_calls = pending
        state.next_step_idx = max(1, max_step_seen + (0 if state.pending_tool_calls else 1))
        state.activated_tools = sorted(activated_set)
        return state
