"""Chunking module for Challenge 4 Naive RAG.

Splits documents into fixed-size chunks of ~500 tokens with 50-token overlap,
assigning standard citation identifiers like [document.md#chunk_id].
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class DocumentChunk:
    """Represents a chunk of a policy document with citation metadata."""
    chunk_id: str          # e.g., "returns_policy_2025.md#0"
    doc_name: str          # e.g., "returns_policy_2025.md"
    chunk_index: int       # 0, 1, 2...
    text: str              # chunk content
    token_count: int       # approximate token count
    citation: str          # formatted citation tag e.g., "[returns_policy_2025.md#0]"


def approximate_tokens(text: str) -> int:
    """Approximate token count using whitespace and punctuation tokens."""
    if not text:
        return 0
    # Words + punctuation tokens
    tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
    return max(1, len(tokens))


def chunk_text(
    text: str,
    doc_name: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> List[DocumentChunk]:
    """Split text into fixed-size chunks with overlap.

    Args:
        text: Raw document text.
        doc_name: Name of the document (e.g. returns_policy.md).
        chunk_size: Target tokens per chunk (~500).
        overlap: Overlap tokens between adjacent chunks (~50).

    Returns:
        List of DocumentChunk instances.
    """
    if not text.strip():
        return []

    # Split into words/tokens while preserving word boundary readability
    words = text.split()
    if not words:
        return []

    chunks: List[DocumentChunk] = []
    stride = max(1, chunk_size - overlap)
    chunk_idx = 0

    for i in range(0, len(words), stride):
        chunk_words = words[i : i + chunk_size]
        chunk_text_str = " ".join(chunk_words).strip()
        if not chunk_text_str:
            continue

        chunk_id = f"{doc_name}#{chunk_idx}"
        citation = f"[{chunk_id}]"
        tok_count = approximate_tokens(chunk_text_str)

        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                doc_name=doc_name,
                chunk_index=chunk_idx,
                text=chunk_text_str,
                token_count=tok_count,
                citation=citation,
            )
        )
        chunk_idx += 1

        # If this slice reached the end of the text, stop
        if i + chunk_size >= len(words):
            break

    return chunks


def chunk_document_file(
    file_path: Path,
    chunk_size: int = 500,
    overlap: int = 50,
) -> List[DocumentChunk]:
    """Load and chunk a single document file."""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    return chunk_text(content, doc_name=file_path.name, chunk_size=chunk_size, overlap=overlap)
