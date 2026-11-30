"""Acceptance tests for Challenge 4: Naive RAG."""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from challenges.ch04_naive_rag.chunker import (
    DocumentChunk,
    approximate_tokens,
    chunk_document_file,
    chunk_text,
)
from challenges.ch04_naive_rag.desk import (
    RAG_SYSTEM_PROMPT,
    ask_with_rag,
    build_parser,
    build_rag_prompt,
    format_debug_output,
    format_rag_response_output,
    main,
)
from challenges.ch04_naive_rag.vector_store import (
    PolicyVectorStore,
    RetrievedChunk,
)
from models.base_client import ModelResponse, TokenUsage


# -----------------------------------------------------------------------------
# 1. Chunker Unit Tests
# -----------------------------------------------------------------------------

def test_approximate_tokens():
    assert approximate_tokens("") == 0
    assert approximate_tokens("Meridian Supply Co.") >= 3
    assert approximate_tokens("One two three four five.") >= 5


def test_chunk_text_empty():
    assert chunk_text("", "test.md") == []
    assert chunk_text("   \n\t  ", "test.md") == []


def test_chunk_text_single_chunk():
    text = "Meridian Supply Co. offers a standard 30-day return policy for unopened items."
    chunks = chunk_text(text, doc_name="returns.md", chunk_size=500, overlap=50)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.doc_name == "returns.md"
    assert chunk.chunk_index == 0
    assert chunk.chunk_id == "returns.md#0"
    assert chunk.citation == "[returns.md#0]"
    assert "30-day return policy" in chunk.text


def test_chunk_text_multiple_chunks_with_overlap():
    # Generate 1200 words
    words = [f"word{i}" for i in range(1200)]
    text = " ".join(words)

    chunks = chunk_text(text, doc_name="long_doc.md", chunk_size=500, overlap=50)
    assert len(chunks) > 1

    # Verify chunk indexing and citation formatting
    for idx, c in enumerate(chunks):
        assert c.chunk_index == idx
        assert c.chunk_id == f"long_doc.md#{idx}"
        assert c.citation == f"[long_doc.md#{idx}]"

    # Verify overlap: end of chunk 0 should overlap with start of chunk 1
    chunk0_words = chunks[0].text.split()
    chunk1_words = chunks[1].text.split()
    overlap_words = chunk0_words[-50:]
    assert overlap_words == chunk1_words[:50]


def test_chunk_document_file(tmp_path: Path):
    doc_path = tmp_path / "sample_policy.md"
    doc_path.write_text("# Return Policy\n\nAll returns require RMA approval.", encoding="utf-8")

    chunks = chunk_document_file(doc_path, chunk_size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].doc_name == "sample_policy.md"
    assert "RMA approval" in chunks[0].text


# -----------------------------------------------------------------------------
# 2. Vector Store Ingestion & Idempotency Tests
# -----------------------------------------------------------------------------

def test_vector_store_ingest_and_idempotency(tmp_path: Path):
    persist_dir = tmp_path / "chroma_test_db"
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()

    # Create 2 test markdown files
    (policies_dir / "returns.md").write_text(
        "Standard returns are accepted within 30 days of invoice date with 15% restocking fee.",
        encoding="utf-8",
    )
    (policies_dir / "shipping.md").write_text(
        "Standard ground freight is free for domestic orders over $500. Hazmat fees apply.",
        encoding="utf-8",
    )

    store = PolicyVectorStore(persist_dir=persist_dir, collection_name="test_collection")
    assert store.count() == 0

    # First ingestion
    stats1 = store.ingest(policies_dir=policies_dir)
    assert stats1["files_ingested"] == 2
    assert stats1["total_chunks"] == 2
    assert store.count() == 2

    # Second ingestion (IDEMPOTENCY TEST: must not duplicate chunks)
    stats2 = store.ingest(policies_dir=policies_dir)
    assert stats2["files_ingested"] == 2
    assert stats2["total_chunks"] == 2
    assert store.count() == 2, "Idempotency violated: duplicate chunks created"


def test_vector_store_query(tmp_path: Path):
    persist_dir = tmp_path / "chroma_test_db"
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()

    (policies_dir / "warranty.md").write_text(
        "Meridian warrants stainless valves against manufacturing defects for 24 months.",
        encoding="utf-8",
    )
    (policies_dir / "discounts.md").write_text(
        "Tier 1 volume discounts begin at $10,000 annual spend.",
        encoding="utf-8",
    )

    store = PolicyVectorStore(persist_dir=persist_dir, collection_name="test_query")
    store.ingest(policies_dir=policies_dir)

    results = store.query(query_text="What is the warranty period for stainless valves?", top_k=2)
    assert len(results) > 0
    top = results[0]
    assert "warranty.md" in top.doc_name
    assert top.citation == "[warranty.md#0]"
    assert "24 months" in top.text
    assert top.score >= 0.0


def test_vector_store_query_empty(tmp_path: Path):
    persist_dir = tmp_path / "chroma_empty_db"
    store = PolicyVectorStore(persist_dir=persist_dir, collection_name="empty_coll")
    results = store.query(query_text="Anything here?", top_k=4)
    assert results == []


# -----------------------------------------------------------------------------
# 3. Prompt Construction & Formatting Tests
# -----------------------------------------------------------------------------

def test_build_rag_prompt_with_chunks():
    chunks = [
        RetrievedChunk(
            chunk_id="returns.md#0",
            doc_name="returns.md",
            chunk_index=0,
            text="Items must be returned within 30 days.",
            citation="[returns.md#0]",
            score=0.91,
            distance=0.18,
        )
    ]
    prompt = build_rag_prompt("What is the return window?", chunks)
    assert "CONTEXT POLICY DOCUMENTS:" in prompt
    assert "[returns.md#0]" in prompt
    assert "Items must be returned within 30 days." in prompt
    assert "CUSTOMER QUESTION:\nWhat is the return window?" in prompt
    assert "not in the documents" in prompt


def test_build_rag_prompt_empty_chunks():
    prompt = build_rag_prompt("What is the return window?", [])
    assert "NO CONTEXT AVAILABLE." in prompt


def test_format_debug_output():
    chunks = [
        RetrievedChunk(
            chunk_id="policy.md#0",
            doc_name="policy.md",
            chunk_index=0,
            text="Restocking fee is 15 percent.",
            citation="[policy.md#0]",
            score=0.88,
            distance=0.24,
        )
    ]
    debug_str = format_debug_output(chunks)
    assert "[DEBUG] Retrieved Top-4 Context Chunks" in debug_str
    assert "[policy.md#0]" in debug_str
    assert "Score:      0.8800" in debug_str


# -----------------------------------------------------------------------------
# 4. Desk Ask with RAG (Mocked LLM & Store)
# -----------------------------------------------------------------------------

def test_ask_with_rag_grounded_answer():
    mock_store = MagicMock(spec=PolicyVectorStore)
    mock_store.query.return_value = [
        RetrievedChunk(
            chunk_id="returns_policy_2025.md#0",
            doc_name="returns_policy_2025.md",
            chunk_index=0,
            text="Under the 2025 policy, standard items carry a 15% restocking fee.",
            citation="[returns_policy_2025.md#0]",
            score=0.95,
            distance=0.10,
        )
    ]

    mock_client = MagicMock()
    mock_client.generate.return_value = ModelResponse(
        content="The restocking fee is 15% [returns_policy_2025.md#0].",
        usage=TokenUsage(input_tokens=150, output_tokens=25, total_tokens=175),
        latency_seconds=0.75,
        model="gpt-6.2-sol",
        provider="gpt",
        cost_usd=0.000625,
    )

    response, retrieved = ask_with_rag(
        question="What is the restocking fee?",
        vector_store=mock_store,
        client=mock_client,
    )

    assert "[returns_policy_2025.md#0]" in response.content
    assert len(retrieved) == 1
    assert retrieved[0].chunk_id == "returns_policy_2025.md#0"

    mock_client.generate.assert_called_once()
    called_args = mock_client.generate.call_args[1]
    assert called_args["system"] == RAG_SYSTEM_PROMPT
    assert "CUSTOMER QUESTION:\nWhat is the restocking fee?" in called_args["prompt"]


def test_ask_with_rag_out_of_scope_refusal():
    mock_store = MagicMock(spec=PolicyVectorStore)
    mock_store.query.return_value = []

    mock_client = MagicMock()
    mock_client.generate.return_value = ModelResponse(
        content="not in the documents",
        usage=TokenUsage(input_tokens=80, output_tokens=5, total_tokens=85),
        latency_seconds=0.35,
        model="gpt-6.2-sol",
        provider="gpt",
        cost_usd=0.00025,
    )

    response, retrieved = ask_with_rag(
        question="What is the policy on company spaceships?",
        vector_store=mock_store,
        client=mock_client,
    )

    assert response.content.strip().lower() == "not in the documents"


# -----------------------------------------------------------------------------
# 5. CLI Execution Tests
# -----------------------------------------------------------------------------

def test_cli_ingest_command(tmp_path: Path):
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()
    (policies_dir / "dummy.md").write_text("Dummy content for testing CLI.", encoding="utf-8")

    with patch("challenges.ch04_naive_rag.desk.run_ingest") as mock_run_ingest:
        mock_run_ingest.return_value = {
            "files_ingested": 1,
            "total_chunks": 1,
            "collection_name": "test",
            "persist_dir": str(tmp_path),
        }
        exit_code = main(["ingest", "--dir", str(policies_dir)])
        assert exit_code == 0
        mock_run_ingest.assert_called_once_with(policies_dir=policies_dir)


def test_cli_ask_command():
    mock_resp = ModelResponse(
        content="Standard returns are 30 days [returns.md#0].",
        usage=TokenUsage(input_tokens=100, output_tokens=10, total_tokens=110),
        latency_seconds=0.5,
        model="gpt-6.2-sol",
        provider="gpt",
        cost_usd=0.0003,
    )
    mock_chunk = RetrievedChunk(
        chunk_id="returns.md#0",
        doc_name="returns.md",
        chunk_index=0,
        text="Standard returns are 30 days.",
        citation="[returns.md#0]",
        score=0.9,
        distance=0.2,
    )

    with patch("challenges.ch04_naive_rag.desk.ask_with_rag", return_value=(mock_resp, [mock_chunk])) as mock_ask:
        exit_code = main(["ask", "What is the return window?", "--provider", "gpt", "--debug"])
        assert exit_code == 0
        mock_ask.assert_called_once_with(
            question="What is the return window?",
            provider="gpt",
            top_k=4,
        )


def test_cli_ask_empty_question():
    exit_code = main(["ask", "   "])
    assert exit_code == 1
