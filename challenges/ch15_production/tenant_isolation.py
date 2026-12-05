"""Strict Per-Tenant Memory & Vector Store Isolation for Challenge 15.

Ensures Tenant A can NEVER retrieve, list, or pollute Tenant B's customer memories or documents.
Uses isolated per-tenant storage roots + strict tenant_id scoping + thread safety for 50+ concurrent sessions.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional

from challenges.ch09_context_memory.memory_store import CustomerMemoryStore

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_TENANTS_DIR = BASE_DIR / "prod_store" / "tenants"

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


def _safe_tenant_slug(tenant_id: str) -> str:
    """Derive a collision-resistant filesystem directory identifier using SHA-256."""
    raw = str(tenant_id or "").strip()
    if not raw:
        raise ValueError("Invalid empty tenant_id.")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw)[:24].strip("_-") or "tenant"
    return f"{prefix}_{digest}"


class TenantIsolatedStores:
    """Manages isolated customer memory & document search indexes per tenant."""

    def __init__(self, tenants_root: Optional[Path] = None, shared_store: Optional[Any] = None):
        env_root = os.getenv("DESK_TENANTS_ROOT", "").strip()
        if tenants_root is not None:
            resolved_root = Path(tenants_root)
        elif env_root:
            resolved_root = Path(env_root)
        else:
            shared_dir = os.getenv("DESK_SHARED_DATA_DIR", "").strip()
            resolved_root = (Path(shared_dir) / "tenants") if shared_dir else DEFAULT_TENANTS_DIR
        self.tenants_root = resolved_root
        self.tenants_root.mkdir(parents=True, exist_ok=True)
        self.shared_store = shared_store
        self._lock = threading.Lock()

    def _tenant_dir(self, tenant_id: str) -> Path:
        raw = str(tenant_id or "").strip()
        slug = _safe_tenant_slug(raw)
        tdir = self.tenants_root / slug
        # Guard against directory traversal outside tenants_root
        resolved_root = self.tenants_root.resolve()
        resolved_tdir = tdir.resolve()
        if resolved_tdir != resolved_root and not str(resolved_tdir).startswith(str(resolved_root) + os.sep):
            raise ValueError("Tenant storage path escapes tenants_root.")
        (tdir / "customers").mkdir(parents=True, exist_ok=True)
        (tdir / "vectors").mkdir(parents=True, exist_ok=True)
        meta_path = tdir / "tenant_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("tenant_id") != raw:
                raise ValueError(f"Tenant partition mismatch for '{raw}'.")
        else:
            meta_path.write_text(json.dumps({"tenant_id": raw, "partition": slug}, indent=2), encoding="utf-8")
        return tdir

    # -------------------------------------------------------------------------
    # Isolated Customer Memory
    # -------------------------------------------------------------------------

    def get_memory_store(self, tenant_id: str) -> CustomerMemoryStore:
        tdir = self._tenant_dir(tenant_id)
        return CustomerMemoryStore(customers_dir=tdir / "customers")

    def write_tenant_memory(
        self, tenant_id: str, customer: str, key: str, value: str
    ) -> Dict[str, Any]:
        if self.shared_store is not None and hasattr(self.shared_store, "write_tenant_memory"):
            return self.shared_store.write_tenant_memory(tenant_id, customer, key, value)
        with self._lock:
            store = self.get_memory_store(tenant_id)
            res = store.write_memory(customer, key, value)
            res["tenant_id"] = tenant_id
            return res

    def read_tenant_memory(self, tenant_id: str, customer: str) -> Dict[str, Any]:
        if self.shared_store is not None and hasattr(self.shared_store, "read_tenant_memory"):
            return self.shared_store.read_tenant_memory(tenant_id, customer)
        with self._lock:
            store = self.get_memory_store(tenant_id)
            res = store.read_memory(customer)
            res["tenant_id"] = tenant_id
            return res

    # -------------------------------------------------------------------------
    # Isolated Per-Tenant Vector / Document Store
    # -------------------------------------------------------------------------

    def _vec_file(self, tenant_id: str) -> Path:
        return self._tenant_dir(tenant_id) / "vectors" / "chunks.json"

    def ingest_tenant_document(
        self, tenant_id: str, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if self.shared_store is not None and hasattr(self.shared_store, "ingest_tenant_document"):
            return self.shared_store.ingest_tenant_document(tenant_id, doc_id, text, metadata)
        with self._lock:
            vf = self._vec_file(tenant_id)
            docs = json.loads(vf.read_text(encoding="utf-8")) if vf.exists() else []
            # Remove duplicate doc_id inside THIS tenant only (idempotent ingest)
            docs = [d for d in docs if d["doc_id"] != doc_id]
            docs.append(
                {
                    "doc_id": doc_id,
                    "tenant_id": tenant_id,
                    "text": text,
                    "metadata": dict(metadata or {}),
                }
            )
            vf.write_text(json.dumps(docs, indent=2, ensure_ascii=False), encoding="utf-8")
            return {"ok": True, "tenant_id": tenant_id, "doc_id": doc_id, "count": len(docs)}

    def query_tenant_documents(
        self, tenant_id: str, query: str, top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """Query strictly inside `tenant_id`'s partitioned document store."""
        if self.shared_store is not None and hasattr(self.shared_store, "list_tenant_documents"):
            docs = self.shared_store.list_tenant_documents(tenant_id)
        else:
            with self._lock:
                vf = self._vec_file(tenant_id)
                if not vf.exists():
                    return []
                docs = json.loads(vf.read_text(encoding="utf-8"))

        q_tokens = {t.lower() for t in TOKEN_RE.findall(query)}
        scored: List[tuple[float, Dict[str, Any]]] = []
        for d in docs:
            # Defense in depth: double check tenant_id metadata parity
            if d.get("tenant_id") != tenant_id:
                continue
            d_tokens = {t.lower() for t in TOKEN_RE.findall(d["text"])}
            overlap = len(q_tokens & d_tokens)
            score = overlap / max(1.0, math.sqrt(len(d_tokens) + 1.0))
            if overlap > 0 or not q_tokens:
                scored.append((round(score, 4), d))

        scored.sort(key=lambda pair: (-pair[0], pair[1]["doc_id"]))
        return [
            {
                "doc_id": d["doc_id"],
                "tenant_id": d["tenant_id"],
                "score": sc,
                "text": d["text"],
                "metadata": d["metadata"],
            }
            for sc, d in scored[:top_k]
        ]
