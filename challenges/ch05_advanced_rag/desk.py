"""Desk Assistant CLI for Challenge 5: Advanced RAG, Measured.

Subcommands:
- ingest: Structure-aware chunking of policies and catalog into ChromaDB & BM25.
- ask: Grounded Q&A with hybrid search, metadata filtering, reranking, and citations.
- ablate: Runs 5-step ablation study on 40 golden questions, printing Recall@5 and MRR.
- eval: Detailed question-by-question evaluation against ground truth.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from challenges.ch05_advanced_rag.evaluator import (
    RAGEvaluator,
    format_ablation_table,
    load_golden_set,
)
from challenges.ch05_advanced_rag.hybrid_search import (
    HybridSearchEngine,
    SearchResult,
)
from challenges.ch05_advanced_rag.query_rewriter import QueryRewriter
from challenges.ch05_advanced_rag.reranker import AdvancedReranker
from config.settings import ConfigurationError, get_settings
from models import BaseModelClient, ModelClientError, ModelResponse, get_client

ADVANCED_RAG_SYSTEM_PROMPT = """You are Desk, an intelligent customer operations assistant for Meridian Supply Co.

You must answer the customer's question strictly based ONLY on the provided policy documents and catalog context below.

CRITICAL RULES:
1. Grounding: Answer ONLY from the retrieved context excerpts provided. Do not invent or assume outside facts.
2. Refusal Guardrail: If the context does not explicitly contain enough information to answer the question, your entire response MUST be exactly: "not in the documents".
3. Citations: Every factual claim, fee, window, specification, or term MUST carry an inline citation tag matching the source, for example [returns_policy_2025.md#extended_return_window_0] or [catalog.csv#MS-VLV-0200].
4. Temporal Precedence & Contradictions: Always quote current governing policy (2025/2026 Edition) over superseded legacy policy (2024 Edition). When addressing rules that changed, explicitly mention that the 2024 terms are superseded.
5. Catalog Specifications: When answering SKU questions, include the exact product name, specifications, and unit price from the catalog excerpt.
"""


def build_advanced_rag_prompt(question: str, results: List[SearchResult]) -> str:
    """Format prompt with retrieved context chunks, metadata headers, and user question."""
    if not results:
        context_text = "NO CONTEXT AVAILABLE."
    else:
        parts = []
        for r in results:
            c = r.chunk
            header = (
                f"--- BEGIN EXCERPT {c.citation} "
                f"[Doc: {c.title} | Section: {c.section} | Status: {c.status} | Effective: {c.effective_date}] ---"
            )
            parts.append(f"{header}\n{c.text}\n--- END EXCERPT ---")
        context_text = "\n\n".join(parts)

    return (
        f"CONTEXT KNOWLEDGE BASE (POLICIES & CATALOG):\n"
        f"{context_text}\n\n"
        f"CUSTOMER QUESTION:\n"
        f"{question}\n\n"
        f"Instructions: Answer strictly from the excerpts above, citing every fact with its citation tag like [filename.md#section] or [catalog.csv#SKU]. "
        f"If the answer is not in the documents, respond exactly: not in the documents"
    )


def format_debug_output(results: List[SearchResult]) -> str:
    """Format retrieved hybrid search results and scores for debug inspection."""
    lines = [
        "",
        "=== [DEBUG] Advanced RAG Top Retrieved Candidates ===",
    ]
    if not results:
        lines.append("  (No candidate chunks retrieved)")
    for i, r in enumerate(results, 1):
        c = r.chunk
        lines.append(f"[{i}] Citation:   {c.citation}")
        lines.append(f"    File:       {c.doc_name} | Section: {c.section}")
        lines.append(f"    Status:     {c.status} | Effective: {c.effective_date}")
        lines.append(f"    RRF Score:  {r.rrf_score:.6f} (Dense Rank: #{r.dense_rank}, BM25 Rank: #{r.bm25_rank})")
        lines.append(f"    Scores:     Dense={r.dense_score:.4f}, BM25={r.bm25_score:.4f}")
        preview = c.raw_content.replace("\n", " ")[:120]
        lines.append(f"    Preview:    {preview}...")
        lines.append("-" * 60)
    lines.append("=== [DEBUG] End of Candidates ===\n")
    return "\n".join(lines)


def format_response_output(
    response: ModelResponse,
    results: List[SearchResult],
    debug: bool = False,
) -> str:
    """Format model response, telemetry, and citations."""
    out = []
    if debug:
        out.append(format_debug_output(results))

    out.extend([
        "=" * 60,
        "Desk Response (Advanced RAG Grounded):",
        "=" * 60,
        response.content.strip(),
        "-" * 60,
        f"Provider:       {response.provider} (Model: {response.model})",
        f"Context Chunks: {len(results)} chunks (Hybrid Dense+BM25 + Reranked)",
        f"Latency:        {response.latency_seconds:.3f} s",
        f"Input Tokens:   {response.usage.input_tokens}",
        f"Output Tokens:  {response.usage.output_tokens}",
        f"Total Tokens:   {response.usage.total_tokens}",
        f"Estimated Cost: ${response.cost_usd:.6f}",
        "=" * 60,
    ])
    return "\n".join(out)


def ask_advanced_rag(
    question: str,
    hybrid_engine: Optional[HybridSearchEngine] = None,
    client: Optional[BaseModelClient] = None,
    provider: Optional[str] = None,
    top_k: int = 5,
    filter_superseded: bool = True,
) -> Tuple[ModelResponse, List[SearchResult]]:
    """Execute full Advanced RAG pipeline: Hybrid search -> Filter/Rerank -> Prompt -> Generate."""
    engine = hybrid_engine or HybridSearchEngine()
    active_client = client or get_client(provider=provider)

    # 1. Hybrid search (Top 20)
    candidates = engine.hybrid_search(query=question, top_k=20)

    # 2. Rerank and filter to top-k
    reranker = AdvancedReranker(filter_superseded=filter_superseded)
    top_results = reranker.rerank(candidates=candidates, query=question, top_n=top_k)

    # 3. Build prompt
    prompt = build_advanced_rag_prompt(question=question, results=top_results)

    # 4. Model generation
    response = active_client.generate(prompt=prompt, system=ADVANCED_RAG_SYSTEM_PROMPT)

    return response, top_results


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for Challenge 5."""
    parser = argparse.ArgumentParser(
        prog="python -m challenges.ch05_advanced_rag.desk",
        description="Desk Assistant - Challenge 5: Advanced RAG, Measured",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Subcommand to execute")

    # Ingest
    ingest_p = subparsers.add_parser("ingest", help="Ingest policies and catalog with structure-aware chunking")
    ingest_p.add_argument("--dir", type=str, default=None, help="Custom policies directory")
    ingest_p.add_argument("--catalog", type=str, default=None, help="Custom catalog CSV path")

    # Ask
    ask_p = subparsers.add_parser("ask", help="Ask Desk a question using Advanced RAG")
    ask_p.add_argument("question", type=str, help="Customer question")
    ask_p.add_argument("--provider", "-p", type=str, choices=["gpt", "claude"], default=None)
    ask_p.add_argument("--debug", action="store_true", default=False, help="Show retrieval debug scores")
    ask_p.add_argument("--top-k", type=int, default=5, help="Number of final context chunks (default 5)")

    # Ablate
    ablate_p = subparsers.add_parser("ablate", help="Run 5-step ablation study across 40 golden questions")

    # Eval
    eval_p = subparsers.add_parser("eval", help="Evaluate retrieval recall@5 and MRR on golden dataset")
    eval_p.add_argument("--top-k", type=int, default=5, help="Cutoff rank for recall (default 5)")

    return parser


def main(args: Optional[list[str]] = None) -> int:
    """CLI entry point for Challenge 5."""
    parser = build_parser()
    parsed_args = parser.parse_args(args)

    if parsed_args.subcommand == "ingest":
        try:
            engine = HybridSearchEngine()
            stats = engine.ingest()
            print("\n" + "=" * 55)
            print("  Meridian Advanced RAG - Ingestion Complete")
            print("=" * 55)
            print(f"Policy Files Loaded:  {stats['policy_files']}")
            print(f"Policy Chunks:        {stats['policy_chunks']}")
            print(f"Catalog Chunks (SKUs):{stats['catalog_chunks']}")
            print(f"Total Chunks Indexed: {stats['total_chunks']}")
            print(f"BM25 Index:           Initialized in-memory")
            print(f"ChromaDB Collection:  {engine.collection_name}")
            print("=" * 55 + "\n")
            return 0
        except Exception as e:
            print(f"\nIngestion failed: {e}", file=sys.stderr)
            return 1

    elif parsed_args.subcommand == "ask":
        question = parsed_args.question.strip()
        if not question:
            print("Error: Question cannot be empty.", file=sys.stderr)
            return 1

        try:
            # Ensure index is populated
            engine = HybridSearchEngine()
            if not engine.chunks:
                engine.ingest()

            response, results = ask_advanced_rag(
                question=question,
                hybrid_engine=engine,
                provider=parsed_args.provider,
                top_k=parsed_args.top_k,
            )
            print(format_response_output(response, results, debug=parsed_args.debug))
            return 0
        except ConfigurationError as e:
            print(f"\nConfiguration Error: {e}", file=sys.stderr)
            return 2
        except ModelClientError as e:
            print(f"\nModel Call Failed: {e}", file=sys.stderr)
            return 3
        except Exception as e:
            print(f"\nUnexpected Error: {e}", file=sys.stderr)
            return 4

    elif parsed_args.subcommand == "ablate":
        try:
            print("\nRunning Challenge 5 Ablation Study across 40 Golden Questions...")
            engine = HybridSearchEngine()
            engine.ingest()

            evaluator = RAGEvaluator()
            results = evaluator.run_ablation_study(hybrid_engine=engine)

            print("\n" + "=" * 70)
            print("  Meridian Supply Co. - Challenge 5 Retrieval Ablation Table")
            print("=" * 70)
            print(format_ablation_table(results))
            print("=" * 70 + "\n")

            final_recall = results[-1]["recall_at_5"]
            if final_recall >= 0.85:
                print(f"SUCCESS: Final Recall@5 reached {final_recall:.4f} (>= 0.85 target met!)")
                return 0
            else:
                print(f"WARNING: Final Recall@5 is {final_recall:.4f} (< 0.85 target)")
                return 1
        except Exception as e:
            print(f"\nAblation study failed: {e}", file=sys.stderr)
            return 1

    elif parsed_args.subcommand == "eval":
        try:
            engine = HybridSearchEngine()
            engine.ingest()
            evaluator = RAGEvaluator()

            reranker = AdvancedReranker(filter_superseded=True)
            def retrieval_fn(q: str) -> List[str]:
                candidates = engine.hybrid_search(q, top_k=20)
                reranked = reranker.rerank(candidates, q, top_n=parsed_args.top_k)
                return [r.chunk.doc_name for r in reranked]

            metrics = evaluator.evaluate_retrieval_fn(retrieval_fn, top_k=parsed_args.top_k)
            print("\n" + "=" * 50)
            print("  Advanced RAG Evaluation Metrics (Golden Set)")
            print("=" * 50)
            print(f"Evaluated Queries: {metrics.total_queries}")
            print(f"Recall@{parsed_args.top_k}:         {metrics.recall_at_5:.4f}")
            print(f"MRR:               {metrics.mrr:.4f}")
            print(f"Target (>= 0.85):  {'PASSED' if metrics.recall_at_5 >= 0.85 else 'BELOW'}")
            print("=" * 50 + "\n")
            return 0
        except Exception as e:
            print(f"\nEvaluation failed: {e}", file=sys.stderr)
            return 1

    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
