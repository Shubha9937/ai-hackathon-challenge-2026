"""Evaluation and ablation study runner for Challenge 5 Advanced RAG.

Metrics computed across 40 golden questions:
- Recall@5: Proportion of queries where relevant document(s) appear in top 5.
- MRR (Mean Reciprocal Rank): 1 / rank of first relevant result.
- Latency per retrieval query.
- Step-by-step Ablation Table:
    1. Baseline: Naive RAG (Fixed 500-token chunks, dense vector only)
    2. + Structure-Aware Chunking (Heading splits, table preservation)
    3. + Hybrid Search (Dense + BM25 with RRF)
    4. + Metadata Filtering (Temporal precedence: 2025 active over 2024 superseded)
    5. + Reranking (Top 20 -> Top 5 with exact SKU matching)
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from challenges.ch04_naive_rag.vector_store import PolicyVectorStore
from challenges.ch05_advanced_rag.chunker import (
    chunk_catalog_csv,
    chunk_policy_markdown,
)
from challenges.ch05_advanced_rag.hybrid_search import HybridSearchEngine, SearchResult
from challenges.ch05_advanced_rag.reranker import AdvancedReranker

BASE_DIR = Path(__file__).resolve().parent.parent.parent
GOLDEN_SET_PATH = BASE_DIR / "data" / "golden_eval_set.json"


@dataclass
class EvaluationMetrics:
    """Stores aggregate retrieval metrics."""
    recall_at_5: float
    mrr: float
    total_queries: int
    successful_retrievals: int
    avg_latency_ms: float = 0.0


def load_golden_set(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load the 40 golden evaluation questions."""
    p = path or GOLDEN_SET_PATH
    if not p.exists():
        raise FileNotFoundError(f"Golden evaluation dataset not found at {p}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def calculate_query_metrics(
    retrieved_docs: List[str],
    ground_truth_docs: List[str],
    top_k: int = 5,
) -> Tuple[float, float]:
    """Calculate recall@k and reciprocal rank for a single query.

    Args:
        retrieved_docs: List of retrieved document filenames in rank order.
        ground_truth_docs: Expected document filenames.
        top_k: Cutoff rank (default 5).

    Returns:
        Tuple of (recall_at_k, reciprocal_rank).
    """
    if not ground_truth_docs:
        # Out-of-scope query: perfect recall if handled cleanly
        return 1.0, 1.0

    retrieved_top_k = retrieved_docs[:top_k]

    # Hits in top-k
    hits = sum(1 for gt in ground_truth_docs if gt in retrieved_top_k)
    recall = hits / len(ground_truth_docs)

    # First relevant rank
    rr = 0.0
    for rank, doc in enumerate(retrieved_top_k, 1):
        if doc in ground_truth_docs:
            rr = 1.0 / rank
            break

    return recall, rr


class RAGEvaluator:
    """Evaluates retrieval configurations against the golden evaluation set."""

    def __init__(self, golden_set: Optional[List[Dict[str, Any]]] = None):
        self.golden_set = golden_set or load_golden_set()

    def evaluate_retrieval_fn(
        self,
        retrieval_fn: Callable[[str], List[str]],
        top_k: int = 5,
    ) -> EvaluationMetrics:
        """Run evaluation over a generic retrieval function returning document names."""
        total_recall = 0.0
        total_rr = 0.0
        valid_queries = 0

        for item in self.golden_set:
            q = item["question"]
            gt_docs = item.get("ground_truth_docs", [])
            if not gt_docs:
                continue

            retrieved = retrieval_fn(q)
            rec, rr = calculate_query_metrics(retrieved, gt_docs, top_k=top_k)
            total_recall += rec
            total_rr += rr
            valid_queries += 1

        avg_recall = total_recall / valid_queries if valid_queries > 0 else 0.0
        avg_mrr = total_rr / valid_queries if valid_queries > 0 else 0.0

        return EvaluationMetrics(
            recall_at_5=round(avg_recall, 4),
            mrr=round(avg_mrr, 4),
            total_queries=valid_queries,
            successful_retrievals=int(round(total_recall)),
        )

    def run_ablation_study(
        self,
        hybrid_engine: HybridSearchEngine,
        naive_store: Optional[PolicyVectorStore] = None,
    ) -> List[Dict[str, Any]]:
        """Execute the full 5-step ablation study and return results."""
        results = []

        # 1. Step 0: Baseline (Naive RAG: Fixed 500-token chunks, dense vector only)
        store = naive_store or PolicyVectorStore()
        def naive_retrieval(q: str) -> List[str]:
            chunks = store.query(q, top_k=5)
            return [c.doc_name for c in chunks]

        m0 = self.evaluate_retrieval_fn(naive_retrieval, top_k=5)
        results.append({
            "step": "0. Baseline (Naive RAG)",
            "technique": "Fixed 500-token chunks, Dense vector only",
            "recall_at_5": m0.recall_at_5,
            "mrr": m0.mrr,
            "meets_target": m0.recall_at_5 >= 0.85,
        })

        # 2. Step 1: Structure-Aware Chunking (Heading splits, tables preserved, dense only)
        def structure_dense_retrieval(q: str) -> List[str]:
            scored = hybrid_engine.dense_search(q, top_k=5)
            docs = []
            for cid, _, _ in scored:
                chunk = hybrid_engine.chunk_by_id.get(cid)
                if chunk:
                    docs.append(chunk.doc_name)
            return docs

        m1 = self.evaluate_retrieval_fn(structure_dense_retrieval, top_k=5)
        results.append({
            "step": "1. + Structure-Aware Chunking",
            "technique": "Heading-split chunks, tables preserved whole",
            "recall_at_5": m1.recall_at_5,
            "mrr": m1.mrr,
            "meets_target": m1.recall_at_5 >= 0.85,
        })

        # 3. Step 2: + Hybrid Search (Dense + BM25 with RRF)
        def hybrid_retrieval(q: str) -> List[str]:
            results_list = hybrid_engine.hybrid_search(q, top_k=5)
            return [r.chunk.doc_name for r in results_list]

        m2 = self.evaluate_retrieval_fn(hybrid_retrieval, top_k=5)
        results.append({
            "step": "2. + Hybrid Search",
            "technique": "BM25 keyword search + Dense vectors (RRF)",
            "recall_at_5": m2.recall_at_5,
            "mrr": m2.mrr,
            "meets_target": m2.recall_at_5 >= 0.85,
        })

        # 4. Step 3: + Metadata & Temporal Filtering
        reranker = AdvancedReranker(filter_superseded=True)
        def metadata_filtered_retrieval(q: str) -> List[str]:
            candidates = hybrid_engine.hybrid_search(q, top_k=20)
            filtered = reranker.apply_metadata_filter(candidates, q)
            return [r.chunk.doc_name for r in filtered[:5]]

        m3 = self.evaluate_retrieval_fn(metadata_filtered_retrieval, top_k=5)
        results.append({
            "step": "3. + Metadata Filtering",
            "technique": "Temporal filter: 2025 active over 2024 superseded",
            "recall_at_5": m3.recall_at_5,
            "mrr": m3.mrr,
            "meets_target": m3.recall_at_5 >= 0.85,
        })

        # 5. Step 4: + Full Reranking (Top-20 -> Top-5 with exact SKU boosting)
        def reranked_retrieval(q: str) -> List[str]:
            candidates = hybrid_engine.hybrid_search(q, top_k=20)
            reranked = reranker.rerank(candidates, q, top_n=5)
            return [r.chunk.doc_name for r in reranked]

        m4 = self.evaluate_retrieval_fn(reranked_retrieval, top_k=5)
        results.append({
            "step": "4. + Reranking (Final)",
            "technique": "Cross-feature reranker (Top 20 -> Top 5, SKU boost)",
            "recall_at_5": m4.recall_at_5,
            "mrr": m4.mrr,
            "meets_target": m4.recall_at_5 >= 0.85,
        })

        return results


def format_ablation_table(results: List[Dict[str, Any]]) -> str:
    """Format ablation results into a clean markdown table."""
    lines = [
        "| Step | Retrieval Configuration | Recall@5 | MRR | Target (>= 0.85) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in results:
        status_icon = "PASSED" if r["meets_target"] else "BELOW"
        lines.append(
            f"| {r['step']} | {r['technique']} | {r['recall_at_5']:.4f} | {r['mrr']:.4f} | {status_icon} |"
        )
    return "\n".join(lines)
