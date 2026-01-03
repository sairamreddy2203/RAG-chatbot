"""Vector store module using Qdrant."""

from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct

import config
from src.document_processor import DocumentChunk
from src.embeddings import EmbeddingModel


class VectorStore:
    """Handles vector storage and retrieval using Qdrant."""

    def __init__(
        self,
        host: str = config.QDRANT_HOST,
        port: int = config.QDRANT_PORT,
        collection_name: str = config.COLLECTION_NAME,
        in_memory: bool = False
    ):
        if in_memory:
            # Use in-memory storage (no Docker required)
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(host=host, port=port)
        self.collection_name = collection_name
        self.embedding_model = EmbeddingModel()
        self._ensure_collection_exists()

    def _ensure_collection_exists(self):
        """Create collection if it doesn't exist."""
        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]

        if self.collection_name not in collection_names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_model.dimension,
                    distance=Distance.COSINE
                )
            )

    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        show_progress: bool = True
    ) -> int:
        """Add document chunks to the vector store."""
        if not chunks:
            return 0

        # Generate embeddings
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_model.embed_texts(texts, show_progress=show_progress)

        # Create points
        points = []
        for chunk, embedding in zip(chunks, embeddings):
            point = PointStruct(
                id=chunk.chunk_id,
                vector=embedding.tolist(),
                payload={
                    "text": chunk.text,
                    **chunk.metadata
                }
            )
            points.append(point)

        # Upsert to Qdrant
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )

        return len(points)

    def search(
        self,
        query: str,
        top_k: int = config.TOP_K,
        score_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        query_embedding = self.embedding_model.embed_query(query)

        # Use query_points (new API) instead of search
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding.tolist(),
            limit=top_k,
            with_payload=True,
            score_threshold=score_threshold
        )

        return [
            {
                "id": hit.id,
                "score": hit.score,
                "text": hit.payload.get("text", ""),
                "metadata": {k: v for k, v in hit.payload.items() if k != "text"}
            }
            for hit in results.points
        ]

    def delete_by_filename(self, filename: str) -> bool:
        """Delete all chunks from a specific file."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="filename",
                            match=models.MatchValue(value=filename)
                        )
                    ]
                )
            )
        )
        return True

    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection."""
        info = self.client.get_collection(self.collection_name)
        return {
            "name": self.collection_name,
            "vectors_count": info.vectors_count,
            "points_count": info.points_count,
            "status": info.status
        }

    def list_documents(self) -> List[str]:
        """List all unique document filenames in the collection."""
        # Scroll through all points to get unique filenames
        filenames = set()
        offset = None

        while True:
            results, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=100,
                offset=offset,
                with_payload=["filename"]
            )

            for point in results:
                if point.payload and "filename" in point.payload:
                    filenames.add(point.payload["filename"])

            if offset is None:
                break

        return sorted(list(filenames))

    def clear_collection(self):
        """Delete all points in the collection."""
        self.client.delete_collection(self.collection_name)
        self._ensure_collection_exists()
