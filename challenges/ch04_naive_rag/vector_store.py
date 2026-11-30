"""Vector store integration using ChromaDB for Challenge 4 Naive RAG.

Provides:
- Idempotent policy ingestion (re-running never creates duplicate chunks).
- Top-4 semantic retrieval.
- Formatted citations: [document.md#chunk_id].
- Similarity score tracking for debugging.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings

from challenges.ch04_naive_rag.chunker import DocumentChunk, chunk_document_file

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
POLICIES_DIR = DATA_DIR / "policies"
CHROMA_PERSIST_DIR = DATA_DIR / "chroma_db"
COLLECTION_NAME = "meridian_policies"


@dataclass
class RetrievedChunk:
    """Represents a retrieved policy chunk with citation and similarity score."""
    chunk_id: str
    doc_name: str
    chunk_index: int
    text: str
    citation: str
    score: float       # Similarity score (1.0 - distance for cosine/L2)
    distance: float    # Raw distance from ChromaDB


class PolicyVectorStore:
    """Manages document ingestion, storage, and retrieval in ChromaDB."""

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        collection_name: str = COLLECTION_NAME,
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
            metadata={"description": "Meridian Supply Co. Policy Documents"},
        )

    def count(self) -> int:
        """Return total number of chunks currently indexed."""
        return self._collection.count()

    def ingest(
        self,
        policies_dir: Optional[Path] = None,
        chunk_size: int = 500,
        overlap: int = 50,
    ) -> Dict[str, Any]:
        """Ingest policy markdown documents into ChromaDB.

        IDEMPOTENCY GUARANTEE:
        Re-running ingest will delete any existing records in the collection
        and re-index cleanly, preventing duplicate chunks.

        Args:
            policies_dir: Directory containing .md policy files.
            chunk_size: Target tokens per chunk (~500).
            overlap: Overlap tokens between adjacent chunks (~50).

        Returns:
            Dictionary with ingestion statistics.
        """
        src_dir = policies_dir or POLICIES_DIR
        policy_files = sorted(src_dir.glob("*.md"))
        if not policy_files:
            raise FileNotFoundError(f"No policy Markdown documents found in {src_dir}")

        all_chunks: List[DocumentChunk] = []
        for file_path in policy_files:
            chunks = chunk_document_file(file_path, chunk_size=chunk_size, overlap=overlap)
            all_chunks.extend(chunks)

        # Ensure idempotency: recreate or clear collection before inserting
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass

        self._collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "Meridian Supply Co. Policy Documents"},
        )

        if not all_chunks:
            return {"files_ingested": len(policy_files), "total_chunks": 0}

        ids = [c.chunk_id for c in all_chunks]
        documents = [c.text for c in all_chunks]
        metadatas = [
            {
                "doc_name": c.doc_name,
                "chunk_index": c.chunk_index,
                "citation": c.citation,
                "token_count": c.token_count,
            }
            for c in all_chunks
        ]

        self._collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

        return {
            "files_ingested": len(policy_files),
            "total_chunks": len(all_chunks),
            "collection_name": self.collection_name,
            "persist_dir": str(self.persist_dir),
        }

    def query(self, query_text: str, top_k: int = 4) -> List[RetrievedChunk]:
        """Search the vector database for the top_k most relevant chunks.

        Args:
            query_text: User question string.
            top_k: Number of chunks to retrieve (default 4).

        Returns:
            List of RetrievedChunk objects sorted by relevance.
        """
        if self._collection.count() == 0:
            return []

        results = self._collection.query(
            query_texts=[query_text],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        retrieved: List[RetrievedChunk] = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]

        for i, text in enumerate(docs):
            chunk_id = ids[i] if i < len(ids) else f"chunk_{i}"
            meta = metas[i] if i < len(metas) else {}
            dist = float(distances[i]) if i < len(distances) else 0.0

            # Convert distance to similarity score in [0.0, 1.0]
            # Chroma default L2/cosine distance: score = 1 / (1 + dist) or max(0, 1 - dist)
            score = max(0.0, round(1.0 - (dist / 2.0), 4)) if dist >= 0 else 1.0

            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_name=meta.get("doc_name", "unknown.md"),
                    chunk_index=meta.get("chunk_index", 0),
                    text=text,
                    citation=meta.get("citation", f"[{chunk_id}]"),
                    score=score,
                    distance=round(dist, 4),
                )
            )

        return retrieved
