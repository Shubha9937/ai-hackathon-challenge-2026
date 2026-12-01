"""Tool-Result Hygiene & File-Handle Pagination for Challenge 9.

Large tool outputs (above `max_inline_chars`) are saved out-of-band to files in
`memory_store/artifacts/` and replaced in context by a compact summary plus a handle.
The agent can inspect pages of the full payload on demand using `read_artifact(handle, offset, limit)`.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = BASE_DIR / "memory_store" / "artifacts"


class ReadArtifactArgs(BaseModel):
    handle: str = Field(..., min_length=1, description="Artifact filename handle returned by a truncated tool result (e.g., 'art_0001.txt').")
    offset: int = Field(default=0, ge=0, description="Character offset to start reading from (default: 0).")
    limit: int = Field(default=1000, ge=50, le=4000, description="Maximum characters to return per page (default: 1000).")


class ToolResultHygiene:
    """Truncates large tool outputs to file handles and serves paginated slices."""

    def __init__(
        self,
        artifacts_dir: Optional[Path] = None,
        max_inline_chars: int = 750,
        preview_chars: int = 240,
    ):
        self.artifacts_dir = artifacts_dir or ARTIFACTS_DIR
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.max_inline_chars = max_inline_chars
        self.preview_chars = preview_chars
        self._counter = 0

    def process_output(self, tool_name: str, raw_output: str) -> str:
        """If output fits inline, return untouched. Otherwise spill to disk and return handle."""
        if not raw_output or len(raw_output) <= self.max_inline_chars:
            return raw_output

        self._counter += 1
        safe_tool = "".join(c if c.isalnum() or c == "_" else "_" for c in tool_name)
        handle = f"art_{self._counter:04d}_{safe_tool}.txt"
        target_path = self.artifacts_dir / handle
        target_path.write_text(raw_output, encoding="utf-8")

        preview = raw_output[: self.preview_chars].replace("\n", " ").strip()
        summary: Dict[str, Any] = {
            "ok": True,
            "truncated": True,
            "tool": tool_name,
            "handle": handle,
            "total_chars": len(raw_output),
            "preview": f"{preview}...",
            "pagination_hint": f"Call read_artifact(handle='{handle}', offset=0, limit=1000) to paginate.",
        }
        return json.dumps(summary, ensure_ascii=False)

    def read_artifact(self, args: ReadArtifactArgs) -> Dict[str, Any]:
        """Return a paginated slice of a previously spilled artifact."""
        safe_handle = Path(args.handle).name
        target_path = self.artifacts_dir / safe_handle
        if not target_path.exists():
            return {"ok": False, "error": f"Artifact handle '{safe_handle}' not found."}

        full_text = target_path.read_text(encoding="utf-8")
        total = len(full_text)
        start = min(args.offset, total)
        end = min(start + args.limit, total)
        chunk = full_text[start:end]

        return {
            "ok": True,
            "handle": safe_handle,
            "offset": start,
            "limit": args.limit,
            "returned_chars": len(chunk),
            "total_chars": total,
            "has_more": end < total,
            "next_offset": end if end < total else None,
            "content": chunk,
        }
