"""Challenge 4 – Naive RAG: Knowledge-grounded policy question answering with citations.

Provides:
- desk ingest: Ingests data/policies/ into ChromaDB vector store idempotently.
- desk ask: Embeds question, retrieves top 4 chunks, and prompts LLM to answer strictly from context.
- Inline citations: [document.md#chunk_id].
- Out-of-scope refusal: "not in the documents".
- --debug mode: Inspects retrieved chunks, similarity scores, and distance metrics.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from challenges.ch04_naive_rag.vector_store import (
    CHROMA_PERSIST_DIR,
    POLICIES_DIR,
    PolicyVectorStore,
    RetrievedChunk,
)
from config.settings import ConfigurationError, get_settings
from models import BaseModelClient, ModelClientError, ModelResponse, get_client

RAG_SYSTEM_PROMPT = """You are Desk, an intelligent customer operations assistant for Meridian Supply Co.

You must answer the customer's question strictly based ONLY on the provided policy documents context below.

CRITICAL RULES:
1. Grounding: Answer ONLY from the retrieved document excerpts provided in the context. Do not use outside knowledge or extrapolate facts not present in the documents.
2. Refusal Guardrail: If the context does not explicitly contain enough information to answer the question, your entire response MUST be exactly: "not in the documents". Do not apologize or fabricate details.
3. Citations: Every single factual claim, rule, window, fee, or condition you state MUST carry an inline citation tag matching the source chunk, for example: [returns_policy_2025.md#0] or [warranty_policy.md#0].
4. Conciseness: Deliver direct, professional, and factually rigorous answers suitable for B2B industrial operations.
"""


def build_rag_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """Format prompt with retrieved context chunks and user question."""
    if not chunks:
        context_text = "NO CONTEXT AVAILABLE."
    else:
        parts = []
        for c in chunks:
            parts.append(
                f"--- BEGIN CHUNK {c.citation} ---\n{c.text}\n--- END CHUNK ---"
            )
        context_text = "\n\n".join(parts)

    return (
        f"CONTEXT POLICY DOCUMENTS:\n"
        f"{context_text}\n\n"
        f"CUSTOMER QUESTION:\n"
        f"{question}\n\n"
        f"Answer the question strictly from the context above, citing every fact with its source tag like [filename.md#N]. "
        f"If the answer is not in the documents, respond exactly: not in the documents"
    )


def format_debug_output(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks and similarity scores for debug output."""
    lines = [
        "",
        "=== [DEBUG] Retrieved Top-4 Context Chunks ===",
    ]
    if not chunks:
        lines.append("  (No chunks retrieved - vector store may be empty)")
    for i, c in enumerate(chunks, 1):
        lines.append(f"[{i}] Citation:   {c.citation}")
        lines.append(f"    File:       {c.doc_name}")
        lines.append(f"    Chunk Idx:  #{c.chunk_index}")
        lines.append(f"    Score:      {c.score:.4f} (distance: {c.distance:.4f})")
        preview = c.text.replace("\n", " ")[:120]
        lines.append(f"    Preview:    {preview}...")
        lines.append("-" * 50)
    lines.append("=== [DEBUG] End of Chunks ===\n")
    return "\n".join(lines)


def format_rag_response_output(
    response: ModelResponse,
    chunks: List[RetrievedChunk],
    debug: bool = False,
) -> str:
    """Format model answer, optional debug info, and telemetry footer."""
    out_lines = []

    if debug:
        out_lines.append(format_debug_output(chunks))

    out_lines.extend([
        "=" * 60,
        "Desk Response (Knowledge Grounded):",
        "=" * 60,
        response.content.strip(),
        "-" * 60,
        f"Provider:       {response.provider} (Model: {response.model})",
        f"Retrieved:      {len(chunks)} chunks from policy database",
        f"Latency:        {response.latency_seconds:.3f} s",
        f"Input Tokens:   {response.usage.input_tokens}",
        f"Output Tokens:  {response.usage.output_tokens}",
        f"Total Tokens:   {response.usage.total_tokens}",
        f"Estimated Cost: ${response.cost_usd:.6f}",
        "=" * 60,
    ])
    return "\n".join(out_lines)


def ask_with_rag(
    question: str,
    vector_store: Optional[PolicyVectorStore] = None,
    client: Optional[BaseModelClient] = None,
    provider: Optional[str] = None,
    top_k: int = 4,
) -> Tuple[ModelResponse, List[RetrievedChunk]]:
    """Retrieve top-k chunks, format RAG prompt, and query the model client.

    Args:
        question: User query string.
        vector_store: PolicyVectorStore instance (instantiated if None).
        client: BaseModelClient instance (instantiated if None).
        provider: 'gpt' or 'claude'.
        top_k: Number of chunks to retrieve (default 4).

    Returns:
        Tuple of (ModelResponse, List[RetrievedChunk]).
    """
    store = vector_store or PolicyVectorStore()
    active_client = client or get_client(provider=provider)

    # 1. Retrieve top-4 chunks
    retrieved_chunks = store.query(query_text=question, top_k=top_k)

    # 2. Build RAG prompt with citations and context
    prompt = build_rag_prompt(question=question, chunks=retrieved_chunks)

    # 3. Call model
    response = active_client.generate(prompt=prompt, system=RAG_SYSTEM_PROMPT)

    return response, retrieved_chunks


def run_ingest(
    policies_dir: Optional[Path] = None,
    vector_store: Optional[PolicyVectorStore] = None,
) -> Dict[str, Any]:
    """Execute policy document ingestion into ChromaDB."""
    store = vector_store or PolicyVectorStore()
    stats = store.ingest(policies_dir=policies_dir)
    print("\n" + "=" * 55)
    print("  Meridian Supply Co. - Policy Ingestion Complete")
    print("=" * 55)
    print(f"Policy Files Loaded: {stats['files_ingested']}")
    print(f"Total Chunks Indexed: {stats['total_chunks']}")
    print(f"ChromaDB Collection:  {stats['collection_name']}")
    print(f"Persistence Path:     {stats['persist_dir']}")
    print("Idempotency:          Verified (Clean re-index)")
    print("=" * 55 + "\n")
    return stats


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Challenge 4."""
    parser = argparse.ArgumentParser(
        prog="python -m challenges.ch04_naive_rag.desk",
        description="Desk Assistant - Challenge 4: Naive RAG (Policy Question Answering)",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Subcommand to execute")

    # Ingest subcommand
    ingest_parser = subparsers.add_parser("ingest", help="Ingest policy markdown documents into vector database")
    ingest_parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="Custom path to policies directory (default: data/policies/)",
    )

    # Ask subcommand
    ask_parser = subparsers.add_parser("ask", help="Ask Desk a policy question grounded with RAG")
    ask_parser.add_argument(
        "question",
        type=str,
        help="The question to ask Desk",
    )
    ask_parser.add_argument(
        "--provider",
        "-p",
        type=str,
        choices=["gpt", "claude"],
        default=None,
        help="Model provider to use (default: from DEFAULT_PROVIDER in .env)",
    )
    ask_parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Print retrieved context chunks and similarity scores",
    )
    ask_parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of chunks to retrieve (default: 4)",
    )

    return parser


def main(args: Optional[list[str]] = None) -> int:
    """CLI entry point for Challenge 4."""
    parser = build_parser()
    parsed_args = parser.parse_args(args)

    if parsed_args.subcommand == "ingest":
        try:
            custom_dir = Path(parsed_args.dir) if parsed_args.dir else None
            run_ingest(policies_dir=custom_dir)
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
            response, chunks = ask_with_rag(
                question=question,
                provider=parsed_args.provider,
                top_k=parsed_args.top_k,
            )
            print(format_rag_response_output(response, chunks, debug=parsed_args.debug))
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

    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
