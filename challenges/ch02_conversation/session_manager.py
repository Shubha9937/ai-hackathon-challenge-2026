"""Session management and conversation sliding window for Challenge 2."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field

from models.base_client import ChatMessage

SESSIONS_DIR = Path(__file__).resolve().parent.parent.parent / "sessions"


class SessionData(BaseModel):
    """Data structure for a persisted chat session."""
    session_id: str
    session_name: str
    provider: str
    model: str
    created_at: str
    updated_at: str
    messages: List[ChatMessage] = Field(default_factory=list)
    turn_count: int = 0
    running_input_tokens: int = 0
    running_output_tokens: int = 0
    running_total_tokens: int = 0
    running_cost_usd: float = 0.0


def estimate_tokens(text: str) -> int:
    """Fast approximation of token count (~4 characters per token)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def apply_sliding_window(
    messages: List[ChatMessage],
    max_tokens: int,
    pinned_system_prompt: Optional[str] = None,
) -> List[ChatMessage]:
    """Prune conversation messages to fit within max_tokens budget.

    CRITICAL REQUIREMENT:
    The system prompt is always pinned (budgeted first) and is never trimmed.
    Older conversation turns are trimmed from the beginning of the list until
    the total estimated tokens of messages + pinned system prompt <= max_tokens.

    Args:
        messages: List of conversation messages (user / assistant).
        max_tokens: Total token budget for the context window.
        pinned_system_prompt: Pinned system prompt string.

    Returns:
        Pruned list of ChatMessage objects that fit within the remaining budget.
    """
    if not messages:
        return []

    system_tokens = estimate_tokens(pinned_system_prompt) if pinned_system_prompt else 0
    available_budget = max(50, max_tokens - system_tokens)

    # Calculate token estimate for each message
    msg_tokens = [estimate_tokens(m.content) + 4 for m in messages]  # +4 for message formatting overhead

    total_tokens = sum(msg_tokens)
    if total_tokens <= available_budget:
        return list(messages)

    # Trim oldest messages from the front until within budget
    start_index = 0
    while start_index < len(messages) and total_tokens > available_budget:
        total_tokens -= msg_tokens[start_index]
        start_index += 1

    # Ensure we don't start with an orphaned assistant message if possible
    trimmed = messages[start_index:]
    if trimmed and trimmed[0].role == "assistant" and len(trimmed) > 1:
        trimmed = trimmed[1:]

    return trimmed


class SessionManager:
    """Manages saving, loading, and listing conversation sessions."""

    def __init__(self, sessions_dir: Optional[Path] = None):
        self.sessions_dir = sessions_dir or SESSIONS_DIR
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def _get_session_path(self, name: str) -> Path:
        sanitized = "".join(c for c in name if c.isalnum() or c in ("-", "_")).strip()
        if not sanitized:
            sanitized = "default_session"
        return self.sessions_dir / f"{sanitized}.json"

    def save_session(self, session: SessionData, name: Optional[str] = None) -> Path:
        """Persist session data to JSON file in sessions/."""
        session_name = name or session.session_name
        session.session_name = session_name
        session.updated_at = datetime.now(timezone.utc).isoformat()

        file_path = self._get_session_path(session_name)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(session.model_dump_json(indent=2))

        return file_path

    def load_session(self, name: str) -> SessionData:
        """Load session data from JSON file in sessions/."""
        file_path = self._get_session_path(name)
        if not file_path.exists():
            raise FileNotFoundError(f"Session '{name}' not found at {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return SessionData.model_validate(data)

    def list_sessions(self) -> List[str]:
        """List all saved session names."""
        return sorted([p.stem for p in self.sessions_dir.glob("*.json")])

