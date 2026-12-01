"""File-Based Blackboard Artifact Store for Challenge 12.

Shared state and large batch slices live on disk rather than passing giant JSON blobs
through inter-agent messages. Agents pass lightweight file handles + compact structured summaries.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_MULTI_AGENT_DIR = BASE_DIR / "multi_agent_store"


class AuditBlackboard:
    """Isolated per-run directory storing batch slices, worker findings, and verification logs."""

    def __init__(self, run_id: str, store_root: Optional[Path] = None):
        self.run_id = run_id
        self.store_root = Path(store_root or DEFAULT_MULTI_AGENT_DIR)
        self.run_dir = self.store_root / run_id
        self.batches_dir = self.run_dir / "batches"
        self.artifacts_dir = self.run_dir / "artifacts"
        self.batches_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.run_dir / "manifest.json"

    def write_batch_slice(self, batch_id: str, orders: List[Dict[str, Any]]) -> Path:
        path = self.batches_dir / f"{batch_id}.json"
        payload = {
            "run_id": self.run_id,
            "batch_id": batch_id,
            "order_count": len(orders),
            "orders": orders,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def read_batch_slice(self, batch_path: Path) -> Dict[str, Any]:
        return json.loads(Path(batch_path).read_text(encoding="utf-8"))

    def write_artifact(self, filename: str, data: Any) -> Path:
        path = self.artifacts_dir / filename
        if isinstance(data, str):
            path.write_text(data, encoding="utf-8")
        else:
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def read_artifact(self, filename: str) -> Any:
        path = self.artifacts_dir / filename
        raw = path.read_text(encoding="utf-8")
        if filename.endswith(".json"):
            return json.loads(raw)
        return raw

    def write_manifest(self, manifest: Dict[str, Any]) -> Path:
        enriched = {
            "run_id": self.run_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            **manifest,
        }
        self.manifest_path.write_text(json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.manifest_path
