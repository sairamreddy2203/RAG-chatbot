"""BM25 sparse retrieval index."""

import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi

import config


class BM25Index:
    """Handles BM25 sparse retrieval."""

    def __init__(self, index_path: Path = config.BM25_INDEX_PATH):
        self.index_path = index_path
        self.bm25: Optional[BM25Okapi] = None
        self.documents: List[Dict[str, Any]] = []
        self.tokenized_corpus: List[List[str]] = []
        self._load_index()

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization by lowercase and split."""
        return text.lower().split()

    def _load_index(self):
        """Load existing index from disk if available."""
        if self.index_path.exists():
            with open(self.index_path, "rb") as f:
                data = pickle.load(f)
                self.documents = data.get("documents", [])
                self.tokenized_corpus = data.get("tokenized_corpus", [])
                if self.tokenized_corpus:
                    self.bm25 = BM25Okapi(self.tokenized_corpus)

    def _save_index(self):
        """Save index to disk."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump({
                "documents": self.documents,
                "tokenized_corpus": self.tokenized_corpus
            }, f)

    def add_documents(self, documents: List[Dict[str, Any]]):
        """Add documents to the BM25 index."""
        for doc in documents:
            text = doc.get("text", "")
            tokenized = self._tokenize(text)
            self.documents.append(doc)
            self.tokenized_corpus.append(tokenized)

        # Rebuild BM25 index
        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)

        self._save_index()

    def search(
        self,
        query: str,
        top_k: int = config.TOP_K
    ) -> List[Dict[str, Any]]:
        """Search using BM25."""
        if self.bm25 is None or not self.documents:
            return []

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include non-zero scores
                doc = self.documents[idx].copy()
                doc["bm25_score"] = float(scores[idx])
                results.append(doc)

        return results

    def delete_by_filename(self, filename: str):
        """Remove documents with a specific filename from the index."""
        indices_to_remove = [
            i for i, doc in enumerate(self.documents)
            if doc.get("metadata", {}).get("filename") == filename
        ]

        # Remove in reverse order to maintain indices
        for idx in reversed(indices_to_remove):
            del self.documents[idx]
            del self.tokenized_corpus[idx]

        # Rebuild BM25 index
        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)
        else:
            self.bm25 = None

        self._save_index()

    def clear(self):
        """Clear the entire index."""
        self.documents = []
        self.tokenized_corpus = []
        self.bm25 = None
        if self.index_path.exists():
            self.index_path.unlink()

    def get_document_count(self) -> int:
        """Return the number of documents in the index."""
        return len(self.documents)
