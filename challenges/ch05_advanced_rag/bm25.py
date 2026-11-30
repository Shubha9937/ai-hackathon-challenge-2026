"""Pure-Python BM25Okapi keyword search engine for Challenge 5 Advanced RAG.

Zero external dependencies. Optimized for exact token matches:
- SKU codes (e.g. MS-VLV-0200)
- Currency, percentages, and fractional sizes (e.g. $48.50, 15%, 3/4)
- Technical terms (e.g. Incoterms, EXW, RMA, Net 30, Hazmat)
"""

import math
import re
from collections import Counter
from typing import Dict, List, Tuple


def tokenize(text: str) -> List[str]:
    """Tokenize text preserving alphanumeric codes, hyphens, currency, and percentages."""
    if not text:
        return []
    # Match specific formats first (currency, percentages, SKUs with hyphens), then general words/numbers
    tokens = re.findall(
        r"(?:\$\d+(?:\.\d+)?)|(?:\d+%)|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+|[A-Za-z0-9]+",
        text.lower(),
    )
    return tokens


class BM25Okapi:
    """Okapi BM25 implementation for lexical keyword search."""

    def __init__(self, corpus: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_lengths: List[int] = []
        self.doc_freqs: List[Counter] = []
        self.df: Dict[str, int] = Counter()
        self.idf: Dict[str, float] = {}

        for doc in corpus:
            tokens = tokenize(doc)
            self.doc_lengths.append(len(tokens))
            freqs = Counter(tokens)
            self.doc_freqs.append(freqs)
            for token in freqs.keys():
                self.df[token] += 1

        self.avgdl = sum(self.doc_lengths) / self.corpus_size if self.corpus_size > 0 else 0.0

        # Calculate IDFs
        for token, freq in self.df.items():
            # Standard Lucene/BM25 IDF formula
            idf_val = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)
            self.idf[token] = max(0.0, idf_val)

    def get_scores(self, query: str) -> List[float]:
        """Compute BM25 relevance scores for all documents given a query string."""
        q_tokens = tokenize(query)
        scores = [0.0] * self.corpus_size
        if not q_tokens or self.corpus_size == 0 or self.avgdl == 0:
            return scores

        for token in q_tokens:
            if token not in self.idf:
                continue
            token_idf = self.idf[token]

            for doc_idx in range(self.corpus_size):
                f = self.doc_freqs[doc_idx].get(token, 0)
                if f == 0:
                    continue
                doc_len = self.doc_lengths[doc_idx]
                numerator = f * (self.k1 + 1.0)
                denominator = f + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl))
                scores[doc_idx] += token_idf * (numerator / denominator)

        return scores

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Return indices and scores of top_k documents sorted by BM25 score."""
        scores = self.get_scores(query)
        indexed_scores = [(idx, score) for idx, score in enumerate(scores)]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        return indexed_scores[:top_k]
