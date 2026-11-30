"""Hybrid search engine combining ChromaDB dense vectors and BM25 lexical search.

Uses Reciprocal Rank Fusion (RRF) to merge dense and lexical rankings:
    RRF(d) = sum_{m in {dense, bm25}} 1 / (k + rank_m(d))
with standard k=60.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import chromadb
from chromadb.config import Settings as ChromaSettings

from challenges.ch05_advanced_rag.bm25 import BM25Okapi
from challenges.ch05_advanced_rag.chunker import (
    StructuredChunk,
    chunk_catalog_csv,
    chunk_policy_markdown,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
POLICIES_DIR = DATA_DIR / "policies"
CATALOG_PATH = DATA_DIR / "catalog.csv"
CHROMA_PERSIST_DIR = DATA_DIR / "chroma_db_v2"
ADVANCED_COLLECTION = "meridian_advanced_policies"


@dataclass
class SearchResult:
    """Represents a unified search result with hybrid scoring metadata."""
    chunk: StructuredChunk
    rrf_score: float
    dense_rank: Optional[int]
    bm25_rank: Optional[int]
    dense_score: float
    bm25_score: float


class HybridSearchEngine:
    """Orchestrates dense vector search, BM25 keyword search, and RRF fusion."""

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        collection_name: str = ADVANCED_COLLECTION,
        client: Optional[chromadb.ClientAPI] = None,
    ):
        self.persist_dir = persist_dir or CHROMA_PERSIST_DIR
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        if client is not None:
            self.client = client
        else:
            self.client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )

        self._collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Meridian Advanced RAG (Policies + Catalog)"},
        )

        self.chunks: List[StructuredChunk] = []
        self.chunk_by_id: Dict[str, StructuredChunk] = {}
        self.bm25: Optional[BM25Okapi] = None

    def ingest(
        self,
        policies_dir: Optional[Path] = None,
        catalog_path: Optional[Path] = None,
        index_catalog: bool = True,
    ) -> Dict[str, Any]:
        """Ingest policies and catalog into ChromaDB and initialize BM25 index."""
        p_dir = policies_dir or POLICIES_DIR
        cat_file = catalog_path or CATALOG_PATH

        all_chunks: List[StructuredChunk] = []

        # 1. Chunk policies
        policy_files = sorted(p_dir.glob("*.md"))
        for pf in policy_files:
            p_chunks = chunk_policy_markdown(pf)
            all_chunks.extend(p_chunks)

        # 2. Chunk catalog (Stretch goal: exact SKU indexing)
        if index_catalog and cat_file.exists():
            cat_chunks = chunk_catalog_csv(cat_file)
            all_chunks.extend(cat_chunks)

        self.chunks = all_chunks
        self.chunk_by_id = {c.chunk_id: c for c in all_chunks}

        # 3. Build BM25 Index
        corpus = [c.text for c in all_chunks]
        self.bm25 = BM25Okapi(corpus=corpus)

        # 4. Ingest into ChromaDB (Idempotent collection recreation)
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass

        self._collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "Meridian Advanced RAG (Policies + Catalog)"},
        )

        ids = [c.chunk_id for c in all_chunks]
        documents = [c.text for c in all_chunks]
        metadatas = [
            {
                "doc_name": c.doc_name,
                "title": c.title,
                "section": c.section,
                "effective_date": c.effective_date,
                "status": c.status,
                "type": c.metadata.get("type", "policy"),
                "sku": c.metadata.get("sku", ""),
            }
            for c in all_chunks
        ]

        # Chroma batch insertion (under 500 items per batch)
        batch_size = 200
        for i in range(0, len(ids), batch_size):
            self._collection.add(
                ids=ids[i : i + batch_size],
                documents=documents[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

        return {
            "policy_files": len(policy_files),
            "total_chunks": len(all_chunks),
            "policy_chunks": len([c for c in all_chunks if c.metadata.get("type") == "policy"]),
            "catalog_chunks": len([c for c in all_chunks if c.metadata.get("type") == "catalog"]),
        }

    def dense_search(self, query: str, top_k: int = 20) -> List[Tuple[str, float, int]]:
        """Dense semantic search in ChromaDB. Returns [(chunk_id, distance, rank)]."""
        if self._collection.count() == 0:
            return []

        results = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]

        dense_ranked: List[Tuple[str, float, int]] = []
        for rank, (cid, dist) in enumerate(zip(ids, distances), 1):
            dense_ranked.append((cid, float(dist), rank))
        return dense_ranked

    def bm25_search(self, query: str, top_k: int = 20) -> List[Tuple[str, float, int]]:
        """Lexical BM25 search. Returns [(chunk_id, bm25_score, rank)]."""
        if not self.bm25 or not self.chunks:
            return []

        scored_indices = self.bm25.search(query=query, top_k=top_k)
        bm25_ranked: List[Tuple[str, float, int]] = []
        for rank, (idx, score) in enumerate(scored_indices, 1):
            if score > 0.0:
                cid = self.chunks[idx].chunk_id
                bm25_ranked.append((cid, score, rank))
        return bm25_ranked

    def hybrid_search(
        self,
        query: str,
        top_k: int = 20,
        rrf_k: int = 60,
    ) -> List[SearchResult]:
        """Perform hybrid search merging dense vectors and BM25 with RRF.

        Args:
            query: User search query.
            top_k: Number of unified candidates to return (default 20).
            rrf_k: Reciprocal rank constant (default 60).

        Returns:
            List of SearchResult objects sorted by descending RRF score.
        """
        # Fetch top-k from both branches
        dense_results = self.dense_search(query=query, top_k=top_k)
        bm25_results = self.bm25_search(query=query, top_k=top_k)

        dense_map: Dict[str, Tuple[float, int]] = {cid: (dist, rank) for cid, dist, rank in dense_results}
        bm25_map: Dict[str, Tuple[float, int]] = {cid: (score, rank) for cid, score, rank in bm25_results}

        # Union of candidate IDs
        all_candidate_ids = set(dense_map.keys()).union(set(bm25_map.keys()))
        scored_candidates: List[SearchResult] = []

        for cid in all_candidate_ids:
            chunk = self.chunk_by_id.get(cid)
            if not chunk:
                continue

            dense_info = dense_map.get(cid)
            bm25_info = bm25_map.get(cid)

            dense_rank = dense_info[1] if dense_info else None
            dense_dist = dense_info[0] if dense_info else 2.0
            dense_score = max(0.0, 1.0 - (dense_dist / 2.0))

            bm25_rank = bm25_info[1] if bm25_info else None
            bm25_score = bm25_info[0] if bm25_info else 0.0

            # Compute Reciprocal Rank Fusion
            rrf_score = 0.0
            if dense_rank is not None:
                rrf_score += 1.0 / (rrf_k + dense_rank)
            if bm25_rank is not None:
                rrf_score += 1.0 / (rrf_k + bm25_rank)

            scored_candidates.append(
                SearchResult(
                    chunk=chunk,
                    rrf_score=round(rrf_score, 6),
                    dense_rank=dense_rank,
                    bm25_rank=bm25_rank,
                    dense_score=round(dense_score, 4),
                    bm25_score=round(bm25_score, 4),
                )
            )

        # Sort by RRF score descending
        scored_candidates.sort(key=lambda x: x.rrf_score, reverse=True)
        return scored_candidates[:top_k]
