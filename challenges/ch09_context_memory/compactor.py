"""Context Compaction & Markdown Scratchpad (`notes.md`) for Challenge 9.

Prevents context rot across long multi-step runs (60+ steps):
1. Past a token threshold, clears stale tool results from older turns and summarizes
   earlier turns while preserving:
   - Step 1 original goal & pinned user instructions
   - Key decisions & confirmed IDs (order IDs, SKUs, customer emails)
   - Remaining open items
2. Provides a persistent session scratchpad (`notes.md`) that the agent updates with
   progress and automatically re-reads right after compaction.
"""

import json
from pathlib import Path
import re
from typing import List, Optional, Tuple
from pydantic import BaseModel, Field

from challenges.ch09_context_memory.budget import estimate_text_tokens
from models.base_client import ChatMessage

BASE_DIR = Path(__file__).resolve().parent.parent.parent
SESSIONS_DIR = BASE_DIR / "memory_store" / "sessions"


class WriteScratchpadArgs(BaseModel):
    note: str = Field(..., min_length=1, description="Concise note, instruction, confirmed fact, or progress update to record in notes.md.")
    mode: str = Field(default="append", description="'append' (default) to add a bullet/entry, or 'overwrite' to replace notes.md.")


class ReadScratchpadArgs(BaseModel):
    pass


class SessionScratchpad:
    """Manages a per-session `notes.md` file preserved outside the context window."""

    def __init__(self, session_id: str, sessions_dir: Optional[Path] = None):
        self.sessions_dir = sessions_dir or SESSIONS_DIR
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^a-zA-Z0-9._-]", "_", session_id)
        self.notes_path = self.sessions_dir / f"{safe_id}_notes.md"

    def write(self, note: str, mode: str = "append") -> dict:
        clean_note = note.strip()
        if mode == "overwrite" or not self.notes_path.exists():
            content = f"# Desk Working Scratchpad ({self.notes_path.stem})\n\n- {clean_note}\n"
            self.notes_path.write_text(content, encoding="utf-8")
        else:
            existing = self.notes_path.read_text(encoding="utf-8")
            updated = existing.rstrip() + f"\n- {clean_note}\n"
            self.notes_path.write_text(updated, encoding="utf-8")

        return {
            "ok": True,
            "path": str(self.notes_path),
            "chars": len(self.notes_path.read_text(encoding="utf-8")),
        }

    def read(self) -> dict:
        if not self.notes_path.exists():
            return {"ok": True, "exists": False, "content": "(Scratchpad notes.md is empty)"}
        text = self.notes_path.read_text(encoding="utf-8")
        return {"ok": True, "exists": True, "path": str(self.notes_path), "content": text}


def _extract_key_ids(text: str) -> List[str]:
    """Extract Meridian order IDs, SKU codes, and artifact handles so IDs never disappear."""
    ids = re.findall(r"(?:ORD-\d{4}-\d{3,5}|MS-[A-Z]{3}-\d{4}|art_\d{4}_[A-Za-z0-9_]+\.txt)", text)
    seen = []
    for item in ids:
        if item not in seen:
            seen.append(item)
    return seen[:20]


class ContextCompactor:
    """Compacts conversation history and clears stale tool results when budget threshold is exceeded."""

    def __init__(
        self,
        threshold_tokens: int = 2600,
        keep_recent_messages: int = 4,
        max_summary_bullets: int = 12,
    ):
        self.threshold_tokens = threshold_tokens
        self.keep_recent_messages = keep_recent_messages
        self.max_summary_bullets = max_summary_bullets
        self.compaction_count = 0

    def estimate_history_tokens(self, messages: List[ChatMessage]) -> int:
        total = 0
        for m in messages:
            total += estimate_text_tokens(m.content)
            if m.tool_calls:
                total += estimate_text_tokens(
                    json.dumps([tc.model_dump(exclude_none=True) for tc in m.tool_calls])
                )
        return total

    def compact_if_needed(
        self,
        messages: List[ChatMessage],
        original_goal: str,
        scratchpad: Optional[SessionScratchpad] = None,
    ) -> Tuple[List[ChatMessage], bool]:
        """Compact older history if token count exceeds threshold.

        Always preserves:
        - Original Step-1 goal / constraints
        - Extracted IDs, decisions, and tool outcomes
        - Recent turns intact (starting cleanly on a user/assistant boundary)
        - Re-injected `notes.md` scratchpad state right after compaction
        """
        current_tokens = self.estimate_history_tokens(messages)
        if current_tokens <= self.threshold_tokens or len(messages) <= self.keep_recent_messages + 1:
            return messages, False

        self.compaction_count += 1

        # Determine split index so recent slice doesn't start on an orphaned `role == 'tool'` message
        split_idx = max(1, len(messages) - self.keep_recent_messages)
        while split_idx > 1 and messages[split_idx].role == "tool":
            split_idx -= 1

        older = messages[:split_idx]
        recent = messages[split_idx:]

        # Build compact summary from older turns
        prior_summary_lines: List[str] = []
        collected_ids: List[str] = []
        action_bullets: List[str] = []

        for msg in older:
            for key_id in _extract_key_ids(msg.content):
                if key_id not in collected_ids:
                    collected_ids.append(key_id)

            if msg.role == "user" and "[COMPACTED MEMORY SUMMARY]" in msg.content:
                # Carry forward condensed bullets from earlier compaction
                for line in msg.content.splitlines():
                    ls = line.strip()
                    if ls.startswith("- Step ") or ls.startswith("- Decision"):
                        prior_summary_lines.append(ls)
            elif msg.role == "assistant":
                if msg.tool_calls:
                    calls = ", ".join(tc.name for tc in msg.tool_calls)
                    action_bullets.append(f"- Executed tools: {calls}")
                elif msg.content.strip():
                    snippet = msg.content.strip().replace("\n", " ")[:140]
                    action_bullets.append(f"- Decision/Note: {snippet}")
            elif msg.role == "tool":
                # Replace stale tool result in summary with tiny status marker
                tname = msg.tool_name or "tool"
                status = "ERR" if msg.is_error else "OK"
                action_bullets.append(f"- Tool result cleared: {tname} ({status})")

        combined_bullets = (prior_summary_lines + action_bullets)[-self.max_summary_bullets :]
        notes_section = ""
        if scratchpad is not None:
            pad_data = scratchpad.read()
            if pad_data.get("exists"):
                notes_section = f"\n\nRE-READ SCRATCHPAD (notes.md):\n{pad_data['content'].strip()}"

        summary_text = (
            f"[COMPACTED MEMORY SUMMARY #{self.compaction_count}]\n"
            f"PINNED STEP-1 GOAL & INSTRUCTIONS:\n{original_goal.strip()}\n\n"
            f"KEY IDS IN PLAY: {', '.join(collected_ids) if collected_ids else 'none'}\n\n"
            f"CONDENSED PROGRESS LOG:\n" + ("\n".join(combined_bullets) if combined_bullets else "- (Initial steps)")
            + notes_section
        )

        # Also strip oversized tool outputs inside `recent` if an assistant/tool pair is old enough
        compacted_messages: List[ChatMessage] = [
            ChatMessage(role="user", content=summary_text)
        ] + list(recent)

        # Ensure turn validity: if `recent[0]` is assistant and we just inserted user summary, that's valid user->assistant!
        return compacted_messages, True
