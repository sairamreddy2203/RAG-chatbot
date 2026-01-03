"""Hybrid search combining BM25 and vector similarity."""

from typing import List, Dict, Any
from collections import defaultdict

import config
from src.vector_store import VectorStore
from src.bm25_index import BM25Index


class HybridSearch:
    """Combines BM25 sparse retrieval with dense vector search."""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        vector_weight: float = config.HYBRID_VECTOR_WEIGHT,
        bm25_weight: float = config.HYBRID_BM25_WEIGHT
    ):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

    def search(
        self,
        query: str,
        top_k: int = config.TOP_K,
        use_hybrid: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search using Reciprocal Rank Fusion (RRF).

        Args:
            query: Search query
            top_k: Number of results to return
            use_hybrid: If False, only use vector search

        Returns:
            List of search results with combined scores
        """
        # Get vector search results
        vector_results = self.vector_store.search(query, top_k=top_k * 2)

        if not use_hybrid:
            return vector_results[:top_k]

        # Get BM25 results
        bm25_results = self.bm25_index.search(query, top_k=top_k * 2)

        # Apply Reciprocal Rank Fusion
        return self._reciprocal_rank_fusion(
            vector_results,
            bm25_results,
            top_k
        )

    def _reciprocal_rank_fusion(
        self,
        vector_results: List[Dict[str, Any]],
        bm25_results: List[Dict[str, Any]],
        top_k: int,
        k: int = 60  # RRF constant
    ) -> List[Dict[str, Any]]:
        """
        Combine results using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank)) for each ranking list
        """
        rrf_scores = defaultdict(float)
        doc_data = {}

        # Process vector results
        for rank, result in enumerate(vector_results):
            doc_id = result.get("id") or result.get("metadata", {}).get("chunk_id", str(rank))
            rrf_scores[doc_id] += self.vector_weight * (1 / (k + rank + 1))
            doc_data[doc_id] = {
                "text": result.get("text", ""),
                "metadata": result.get("metadata", {}),
                "vector_score": result.get("score", 0),
                "vector_rank": rank + 1
            }

        # Process BM25 results
        for rank, result in enumerate(bm25_results):
            doc_id = result.get("chunk_id") or result.get("metadata", {}).get("chunk_id", f"bm25_{rank}")
            rrf_scores[doc_id] += self.bm25_weight * (1 / (k + rank + 1))

            if doc_id not in doc_data:
                doc_data[doc_id] = {
                    "text": result.get("text", ""),
                    "metadata": result.get("metadata", {}),
                    "vector_score": 0,
                    "vector_rank": None
                }

            doc_data[doc_id]["bm25_score"] = result.get("bm25_score", 0)
            doc_data[doc_id]["bm25_rank"] = rank + 1

        # Sort by RRF score and take top_k
        sorted_docs = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        # Build final results
        results = []
        for doc_id, rrf_score in sorted_docs:
            data = doc_data.get(doc_id, {})
            results.append({
                "id": doc_id,
                "text": data.get("text", ""),
                "metadata": data.get("metadata", {}),
                "rrf_score": rrf_score,
                "vector_score": data.get("vector_score", 0),
                "bm25_score": data.get("bm25_score", 0),
                "vector_rank": data.get("vector_rank"),
                "bm25_rank": data.get("bm25_rank")
            })

        return results
