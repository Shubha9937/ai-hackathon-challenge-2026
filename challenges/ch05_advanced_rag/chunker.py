"""Structure-aware chunking for Challenge 5 Advanced RAG.

Key enhancements over Naive RAG:
1. Splits on Markdown headings (#, ##, ###) instead of arbitrary word counts.
2. Keeps Markdown tables intact within a single chunk (never splits tables in half).
3. Extracts document metadata (effective date, status, title, section).
4. Prepends contextual headers to each chunk so the LLM and retriever know exactly
   which document, section, and version the chunk originates from.
5. Ingests catalog.csv records so exact SKU queries (e.g. MS-VLV-0200) resolve cleanly.
"""

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class StructuredChunk:
    """Represents a structure-aware chunk with rich document context and metadata."""
    chunk_id: str                   # e.g., "returns_policy_2025.md#fee_matrix"
    doc_name: str                   # e.g., "returns_policy_2025.md"
    title: str                      # Document title
    section: str                    # Section heading
    text: str                       # Full chunk text (including prepended context header)
    raw_content: str                # Unmodified text of the section
    effective_date: str             # e.g. "2025-01-01" or "unknown"
    status: str                     # "current", "superseded", or "standard"
    citation: str                   # e.g., "[returns_policy_2025.md#fee_matrix]"
    metadata: Dict[str, Any] = field(default_factory=dict)


def clean_slug(text: str) -> str:
    """Create a URL-safe / ID-safe slug from a heading string."""
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[-\s]+", "_", text)[:40] or "sec"


def extract_policy_metadata(content: str) -> Dict[str, str]:
    """Extract title, effective date, and status from policy markdown header."""
    lines = content.split("\n")
    title = "Meridian Policy"
    effective_date = "2025-01-01"
    status = "current"

    for line in lines[:10]:
        line_strip = line.strip()
        if line_strip.startswith("# "):
            title = line_strip[2:].strip()
        elif "Effective Date:" in line_strip:
            m = re.search(r"Effective Date:\*\*?\s*([A-Za-z0-9, ]+)", line_strip)
            if m:
                effective_date = m.group(1).strip()
        elif "Status:" in line_strip:
            if "Archived" in line_strip or "Reference Only" in line_strip:
                status = "superseded"
            elif "Current" in line_strip:
                status = "current"

    if "2024" in title or "2024 Edition" in content:
        status = "superseded"
    elif "2025" in title or "2025/2026 Edition" in content:
        status = "current"

    return {
        "title": title,
        "effective_date": effective_date,
        "status": status,
    }


def chunk_policy_markdown(file_path: Path) -> List[StructuredChunk]:
    """Chunk a markdown policy document into structure-aware sections.

    Tables are kept whole within their respective sections.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    doc_name = file_path.name
    meta = extract_policy_metadata(content)
    title = meta["title"]
    effective_date = meta["effective_date"]
    status = meta["status"]

    lines = content.split("\n")
    sections: List[Dict[str, Any]] = []

    current_section_title = "Overview"
    current_lines: List[str] = []

    def clean_preamble(text: str) -> str:
        """Strip markdown title and metadata lines from overview preamble."""
        kept = []
        for l in text.split("\n"):
            ls = l.strip()
            if ls.startswith("# ") or ls.startswith("**Effective Date:") or ls.startswith("**Status:") or ls.startswith("**Superseded By:") or ls.startswith("**Applies To:"):
                continue
            kept.append(l)
        return "\n".join(kept).strip()

    for line in lines:
        # Check if line is a section heading (## or ###)
        # Note: # is the document title
        if line.strip().startswith(("## ", "### ")):
            if current_lines:
                raw_text = "\n".join(current_lines).strip()
                if current_section_title == "Overview":
                    raw_text = clean_preamble(raw_text)
                if raw_text:
                    sections.append({
                        "section": current_section_title,
                        "content": raw_text,
                    })
                current_lines = []
            current_section_title = re.sub(r"^#+\s*", "", line).strip()
        else:
            current_lines.append(line)

    if current_lines:
        raw_text = "\n".join(current_lines).strip()
        if current_section_title == "Overview":
            raw_text = clean_preamble(raw_text)
        if raw_text:
            sections.append({
                "section": current_section_title,
                "content": raw_text,
            })

    # Build StructuredChunk instances
    chunks: List[StructuredChunk] = []
    for idx, sec in enumerate(sections):
        sec_title = sec["section"]
        raw = sec["content"]
        slug = clean_slug(sec_title)
        chunk_id = f"{doc_name}#{slug}_{idx}"
        citation = f"[{chunk_id}]"

        # Context header prepended to chunk
        header = (
            f"[Document: {title} | Section: {sec_title} | "
            f"Effective: {effective_date} | Status: {status}]"
        )
        full_text = f"{header}\n\n{raw}"

        chunks.append(
            StructuredChunk(
                chunk_id=chunk_id,
                doc_name=doc_name,
                title=title,
                section=sec_title,
                text=full_text,
                raw_content=raw,
                effective_date=effective_date,
                status=status,
                citation=citation,
                metadata={
                    "doc_name": doc_name,
                    "title": title,
                    "section": sec_title,
                    "effective_date": effective_date,
                    "status": status,
                    "is_table": "|" in raw and "-|-" in raw or "| :---" in raw,
                    "type": "policy",
                },
            )
        )

    return chunks


def chunk_catalog_csv(file_path: Path, group_size: int = 5) -> List[StructuredChunk]:
    """Chunk catalog.csv products into indexed blocks with exact SKU tagging."""
    if not file_path.exists():
        return []

    doc_name = file_path.name
    chunks: List[StructuredChunk] = []

    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Chunk by individual SKU as well as grouped categories for high recall
    for idx, row in enumerate(rows):
        sku = (row.get("sku") or "").strip()
        name = (row.get("name") or "").strip()
        category = (row.get("category") or "").strip()
        price = (row.get("unit_price") or "0.0").strip()
        stock = (row.get("stock") or "0").strip()
        specs = (row.get("specifications") or "").strip()

        chunk_id = f"catalog.csv#{sku}"
        citation = f"[{chunk_id}]"
        header = f"[Catalog Item: {sku} | Category: {category} | Product: {name}]"
        body = (
            f"SKU: {sku}\n"
            f"Product Name: {name}\n"
            f"Category: {category}\n"
            f"Unit Price: ${price}\n"
            f"Stock Quantity: {stock} units\n"
            f"Specifications: {specs}\n"
        )
        full_text = f"{header}\n{body}"

        chunks.append(
            StructuredChunk(
                chunk_id=chunk_id,
                doc_name=doc_name,
                title="Meridian Product Catalog",
                section=category,
                text=full_text,
                raw_content=body,
                effective_date="2025-01-01",
                status="current",
                citation=citation,
                metadata={
                    "doc_name": doc_name,
                    "title": "Meridian Product Catalog",
                    "section": category,
                    "sku": sku,
                    "category": category,
                    "effective_date": "2025-01-01",
                    "status": "current",
                    "type": "catalog",
                },
            )
        )

    return chunks
