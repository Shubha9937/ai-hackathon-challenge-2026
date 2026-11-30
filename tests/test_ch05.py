"""Acceptance tests for Challenge 5: Advanced RAG, Measured."""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from challenges.ch05_advanced_rag.bm25 import BM25Okapi, tokenize
from challenges.ch05_advanced_rag.chunker import (
    StructuredChunk,
    chunk_catalog_csv,
    chunk_policy_markdown,
    extract_policy_metadata,
)
from challenges.ch05_advanced_rag.desk import (
    ADVANCED_RAG_SYSTEM_PROMPT,
    ask_advanced_rag,
    build_advanced_rag_prompt,
    main,
)
from challenges.ch05_advanced_rag.evaluator import (
    RAGEvaluator,
    calculate_query_metrics,
    format_ablation_table,
    load_golden_set,
)
from challenges.ch05_advanced_rag.hybrid_search import (
    HybridSearchEngine,
    SearchResult,
)
from challenges.ch05_advanced_rag.query_rewriter import QueryRewriter
from challenges.ch05_advanced_rag.reranker import AdvancedReranker
from models.base_client import ChatMessage, ModelResponse, TokenUsage


# -----------------------------------------------------------------------------
# 1. Structure-Aware Chunker Tests
# -----------------------------------------------------------------------------

def test_extract_policy_metadata():
    sample_text = """# Meridian Supply Co. - Returns Policy (Current 2025/2026 Edition)
**Effective Date:** January 1, 2025
**Status:** Current Governing Policy
"""
    meta = extract_policy_metadata(sample_text)
    assert meta["title"] == "Meridian Supply Co. - Returns Policy (Current 2025/2026 Edition)"
    assert meta["effective_date"] == "January 1, 2025"
    assert meta["status"] == "current"


def test_extract_policy_metadata_superseded():
    sample_text = """# Meridian Supply Co. - Returns Policy (2024 Edition)
**Effective Date:** January 1, 2024
**Status:** Archived / Reference Only
"""
    meta = extract_policy_metadata(sample_text)
    assert meta["status"] == "superseded"


def test_chunk_policy_markdown_preserves_tables(tmp_path: Path):
    doc_path = tmp_path / "test_policy.md"
    content = """# Meridian Sample Policy
**Effective Date:** January 1, 2025
**Status:** Current

### Section 1: Standard Rules
Standard returns are 30 days.

### Section 2: Fee Schedule Table
| Product | Fee | Window |
| :--- | :--- | :--- |
| Valves | 10% | 45 Days |
| Pumps | 12% | 45 Days |
"""
    doc_path.write_text(content, encoding="utf-8")
    chunks = chunk_policy_markdown(doc_path)

    assert len(chunks) == 2
    # Verify section 2 contains the whole table intact
    table_chunk = chunks[1]
    assert table_chunk.section == "Section 2: Fee Schedule Table"
    assert "| Valves | 10% | 45 Days |" in table_chunk.raw_content
    assert "| Pumps | 12% | 45 Days |" in table_chunk.raw_content
    assert table_chunk.metadata["is_table"] is True
    # Verify prepended context header
    assert "[Document: Meridian Sample Policy" in table_chunk.text
    assert "Section: Section 2: Fee Schedule Table" in table_chunk.text


def test_chunk_catalog_csv(tmp_path: Path):
    cat_path = tmp_path / "catalog.csv"
    cat_content = '''sku,name,category,unit_price,stock,specifications
MS-VLV-0200,"High-Pressure Ball Valve 2""",Valves,121.54,495,"2"" ANSI 300, PTFE Seal"
'''
    cat_path.write_text(cat_content, encoding="utf-8")
    chunks = chunk_catalog_csv(cat_path)

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "catalog.csv#MS-VLV-0200"
    assert chunks[0].metadata["sku"] == "MS-VLV-0200"
    assert "$121.54" in chunks[0].text


# -----------------------------------------------------------------------------
# 2. BM25 Lexical Engine Tests
# -----------------------------------------------------------------------------

def test_bm25_tokenize():
    text = "Return SKU MS-VLV-0200 within 45 days with 10% restocking fee ($48.50)."
    tokens = tokenize(text)
    assert "ms-vlv-0200" in tokens
    assert "45" in tokens
    assert "10%" in tokens
    assert "$48.50" in tokens


def test_bm25_exact_match_ranking():
    corpus = [
        "Centrifugal slurry pumps have a 24-month warranty.",
        "SKU MS-VLV-0200 High-Pressure Ball Valve 2 inch ANSI 300.",
        "General office supplies and stationery request form.",
    ]
    bm25 = BM25Okapi(corpus=corpus)

    # Exact SKU search
    sku_results = bm25.search("MS-VLV-0200", top_k=1)
    assert sku_results[0][0] == 1  # Index 1 is the valve
    assert sku_results[0][1] > 0.0

    # Warranty query
    warr_results = bm25.search("slurry pumps warranty", top_k=1)
    assert warr_results[0][0] == 0  # Index 0 is slurry pumps


# -----------------------------------------------------------------------------
# 3. Hybrid Search & RRF Tests
# -----------------------------------------------------------------------------

def test_hybrid_search_rrf_combination():
    mock_engine = MagicMock(spec=HybridSearchEngine)
    mock_chunk1 = StructuredChunk(
        chunk_id="doc1#0", doc_name="doc1.md", title="Doc 1", section="Sec 1",
        text="Content 1", raw_content="Content 1", effective_date="2025-01-01",
        status="current", citation="[doc1#0]"
    )
    mock_chunk2 = StructuredChunk(
        chunk_id="doc2#0", doc_name="doc2.md", title="Doc 2", section="Sec 2",
        text="Content 2", raw_content="Content 2", effective_date="2025-01-01",
        status="current", citation="[doc2#0]"
    )

    mock_engine.chunk_by_id = {"doc1#0": mock_chunk1, "doc2#0": mock_chunk2}
    mock_engine.dense_search.return_value = [("doc1#0", 0.2, 1), ("doc2#0", 0.5, 2)]
    mock_engine.bm25_search.return_value = [("doc2#0", 4.5, 1), ("doc1#0", 2.1, 2)]

    # Use the real hybrid_search logic
    results = HybridSearchEngine.hybrid_search(mock_engine, query="test query", top_k=2, rrf_k=60)
    assert len(results) == 2
    # Both items should receive RRF scores: 1/(60+1) + 1/(60+2)
    expected_rrf = (1.0 / 61.0) + (1.0 / 62.0)
    assert pytest.approx(results[0].rrf_score, 0.0001) == expected_rrf


# -----------------------------------------------------------------------------
# 4. Metadata Filtering & Reranker Tests
# -----------------------------------------------------------------------------

def test_reranker_penalizes_superseded_policy():
    reranker = AdvancedReranker(filter_superseded=True)
    c2024 = StructuredChunk(
        chunk_id="returns_2024#0", doc_name="returns_policy_2024.md", title="2024 Policy",
        section="Legacy", text="Text", raw_content="Text", effective_date="2024-01-01",
        status="superseded", citation="[2024#0]"
    )
    c2025 = StructuredChunk(
        chunk_id="returns_2025#0", doc_name="returns_policy_2025.md", title="2025 Policy",
        section="Current", text="Text", raw_content="Text", effective_date="2025-01-01",
        status="current", citation="[2025#0]"
    )

    r2024 = SearchResult(chunk=c2024, rrf_score=0.03, dense_rank=1, bm25_rank=1, dense_score=0.9, bm25_score=5.0)
    r2025 = SearchResult(chunk=c2025, rrf_score=0.03, dense_rank=2, bm25_rank=2, dense_score=0.85, bm25_score=4.5)

    # Standard query without "2024": 2025 must rank ahead of 2024
    reranked = reranker.rerank([r2024, r2025], query="What is the return window?", top_n=2)
    assert reranked[0].chunk.doc_name == "returns_policy_2025.md"


def test_reranker_boosts_exact_sku():
    reranker = AdvancedReranker()
    c_sku = StructuredChunk(
        chunk_id="catalog#MS-VLV-0200", doc_name="catalog.csv", title="Catalog",
        section="Valves", text="SKU MS-VLV-0200", raw_content="SKU MS-VLV-0200",
        effective_date="2025-01-01", status="current", citation="[catalog#MS-VLV-0200]",
        metadata={"sku": "MS-VLV-0200"}
    )
    c_gen = StructuredChunk(
        chunk_id="gen#0", doc_name="general.md", title="General",
        section="Intro", text="General text", raw_content="General text",
        effective_date="2025-01-01", status="current", citation="[gen#0]"
    )

    r_sku = SearchResult(chunk=c_sku, rrf_score=0.01, dense_rank=10, bm25_rank=5, dense_score=0.5, bm25_score=2.0)
    r_gen = SearchResult(chunk=c_gen, rrf_score=0.02, dense_rank=1, bm25_rank=1, dense_score=0.9, bm25_score=8.0)

    # Query specifically asking for SKU MS-VLV-0200
    reranked = reranker.rerank([r_gen, r_sku], query="What are specs for MS-VLV-0200?", top_n=2)
    assert reranked[0].chunk.chunk_id == "catalog#MS-VLV-0200"


# -----------------------------------------------------------------------------
# 5. Query Rewriter Tests
# -----------------------------------------------------------------------------

def test_query_rewriter_standalone():
    rewriter = QueryRewriter()
    q = "What is the return window under the 2025 return policy?"
    assert rewriter.rewrite(q, history=[]) == q


def test_query_rewriter_followup_with_history():
    rewriter = QueryRewriter()
    history = [
        ChatMessage(role="user", content="What is the return policy for valves?"),
        ChatMessage(role="assistant", content="Valves have a 45-day window with 10% fee."),
    ]
    follow_up = "what about for bulk?"
    rewritten = rewriter.rewrite(follow_up, history=history)
    assert "bulk" in rewritten.lower()
    assert "return" in rewritten.lower() or "policy" in rewritten.lower()


# -----------------------------------------------------------------------------
# 6. Evaluator & Metrics Tests
# -----------------------------------------------------------------------------

def test_calculate_query_metrics():
    retrieved = ["docA.md", "docB.md", "docC.md", "docD.md", "docE.md"]
    ground_truth = ["docB.md"]
    recall, rr = calculate_query_metrics(retrieved, ground_truth, top_k=5)
    assert recall == 1.0
    assert rr == 0.5  # docB is at rank 2 -> 1/2 = 0.5


def test_calculate_query_metrics_miss():
    retrieved = ["docA.md", "docB.md"]
    ground_truth = ["docZ.md"]
    recall, rr = calculate_query_metrics(retrieved, ground_truth, top_k=5)
    assert recall == 0.0
    assert rr == 0.0


def test_format_ablation_table():
    sample_results = [
        {"step": "0. Baseline", "technique": "Naive RAG", "recall_at_5": 0.65, "mrr": 0.55, "meets_target": False},
        {"step": "4. Final", "technique": "Advanced RAG", "recall_at_5": 0.92, "mrr": 0.88, "meets_target": True},
    ]
    tbl = format_ablation_table(sample_results)
    assert "| 0. Baseline | Naive RAG | 0.6500 | 0.5500 | BELOW |" in tbl
    assert "| 4. Final | Advanced RAG | 0.9200 | 0.8800 | PASSED |" in tbl


# -----------------------------------------------------------------------------
# 7. Desk CLI & Ask Tests
# -----------------------------------------------------------------------------

def test_build_advanced_rag_prompt():
    chunk = StructuredChunk(
        chunk_id="returns#sec0", doc_name="returns.md", title="Returns Policy",
        section="Window", text="Return window is 45 days.", raw_content="Return window is 45 days.",
        effective_date="2025-01-01", status="current", citation="[returns#sec0]"
    )
    result = SearchResult(chunk=chunk, rrf_score=0.03, dense_rank=1, bm25_rank=1, dense_score=0.9, bm25_score=5.0)

    prompt = build_advanced_rag_prompt("What is the window?", [result])
    assert "[Doc: Returns Policy | Section: Window" in prompt
    assert "[returns#sec0]" in prompt
    assert "CUSTOMER QUESTION:\nWhat is the window?" in prompt


def test_ask_advanced_rag_mocked():
    mock_engine = MagicMock(spec=HybridSearchEngine)
    mock_chunk = StructuredChunk(
        chunk_id="returns_policy_2025.md#win_0", doc_name="returns_policy_2025.md",
        title="2025 Policy", section="Window", text="Window is 45 days.",
        raw_content="Window is 45 days.", effective_date="2025-01-01",
        status="current", citation="[returns_policy_2025.md#win_0]"
    )
    mock_engine.hybrid_search.return_value = [
        SearchResult(chunk=mock_chunk, rrf_score=0.03, dense_rank=1, bm25_rank=1, dense_score=0.9, bm25_score=5.0)
    ]

    mock_client = MagicMock()
    mock_client.generate.return_value = ModelResponse(
        content="The return window is 45 calendar days [returns_policy_2025.md#win_0].",
        usage=TokenUsage(input_tokens=150, output_tokens=20, total_tokens=170),
        latency_seconds=0.6, model="gpt-6.2-sol", provider="gpt", cost_usd=0.0005
    )

    response, results = ask_advanced_rag(
        question="What is the return window?",
        hybrid_engine=mock_engine,
        client=mock_client,
    )

    assert "[returns_policy_2025.md#win_0]" in response.content
    assert len(results) == 1
    mock_client.generate.assert_called_once()
    called_args = mock_client.generate.call_args[1]
    assert called_args["system"] == ADVANCED_RAG_SYSTEM_PROMPT


def test_cli_ingest_command():
    with patch("challenges.ch05_advanced_rag.desk.HybridSearchEngine") as mock_engine_cls:
        instance = mock_engine_cls.return_value
        instance.ingest.return_value = {
            "policy_files": 12, "policy_chunks": 35, "catalog_chunks": 200, "total_chunks": 235
        }
        exit_code = main(["ingest"])
        assert exit_code == 0
        instance.ingest.assert_called_once()


def test_cli_empty_question():
    exit_code = main(["ask", "   "])
    assert exit_code == 1
