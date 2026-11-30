"""Reranking and metadata filtering module for Challenge 5 Advanced RAG.

Capabilities:
1. Temporal & Status Filtering:
   - Filters out or penalties 'superseded' policies (e.g. returns_policy_2024.md)
     unless the user explicitly asks about legacy / 2024 terms.
   - Prefers latest effective dates.
2. Reranker:
   - Receives top-20 candidates from hybrid search.
   - Re-scores candidates using contextual query-document relevance.
   - Selects the top 5 highest-quality chunks for prompt injection.
"""

from dataclasses import dataclass
from typing import List, Optional
from challenges.ch05_advanced_rag.hybrid_search import SearchResult


@dataclass
class RerankedResult:
    """Represents a reranked chunk with final relevance score."""
    result: SearchResult
    rerank_score: float
    explanation: str


class AdvancedReranker:
    """Applies temporal metadata filtering and relevance reranking."""

    def __init__(self, filter_superseded: bool = True):
        self.filter_superseded = filter_superseded

    def apply_metadata_filter(
        self,
        candidates: List[SearchResult],
        query: str,
    ) -> List[SearchResult]:
        """Apply temporal and status filtering to candidate chunks.

        If the query explicitly asks about '2024' or 'legacy', keep 2024.
        Otherwise, boost active 2025 policies and penalize superseded ones.
        """
        query_lower = query.lower()
        asks_about_2024 = "2024" in query_lower or "legacy" in query_lower or "prior" in query_lower

        filtered: List[SearchResult] = []
        for cand in candidates:
            status = cand.chunk.status
            doc_name = cand.chunk.doc_name

            # If user does NOT ask for 2024, downweight or exclude superseded 2024 docs
            if not asks_about_2024 and status == "superseded":
                # Apply a severe penalty to RRF score
                cand.rrf_score *= 0.1
            elif asks_about_2024 and "2024" in doc_name:
                # Boost 2024 document when explicitly requested
                cand.rrf_score *= 1.5

            # Boost active policies
            if status == "current":
                cand.rrf_score *= 1.2

            filtered.append(cand)

        # Re-sort after metadata adjustment
        filtered.sort(key=lambda x: x.rrf_score, reverse=True)
        return filtered

    def rerank(
        self,
        candidates: List[SearchResult],
        query: str,
        top_n: int = 5,
    ) -> List[SearchResult]:
        """Rerank top-20 candidate chunks down to the top-5 cleanest chunks.

        Scoring combines:
        - Base RRF score from hybrid search
        - Exact keyword / phrase density in raw content
        - Title & section relevance matches
        - Exact SKU token match boost (e.g. MS-VLV-0200)
        """
        if not candidates:
            return []

        # 1. Apply metadata filtering first
        filtered = self.apply_metadata_filter(candidates, query)

        query_terms = set(query.lower().split())
        scored: List[Tuple[SearchResult, float]] = []

        for cand in filtered:
            score = cand.rrf_score * 10.0  # Scale RRF
            chunk = cand.chunk
            content_lower = chunk.text.lower()

            # 1. Header/Section relevance
            for term in query_terms:
                if len(term) > 2:
                    if term in chunk.section.lower():
                        score += 0.5
                    if term in chunk.title.lower():
                        score += 0.3

            # 2. Exact SKU match boost (e.g., MS-VLV-0200)
            sku = chunk.metadata.get("sku", "").lower()
            if sku and sku in query.lower():
                score += 5.0  # Massive boost for exact product SKU match

            # 3. Table query boost
            if chunk.metadata.get("is_table") and any(
                w in query.lower() for w in ["table", "tier", "fee", "matrix", "schedule", "rate", "window", "%"]
            ):
                score += 0.8

            scored.append((cand, score))

        # Sort by final reranked score descending
        scored.sort(key=lambda x: x[1], reverse=True)
        return [cand for cand, _ in scored[:top_n]]
