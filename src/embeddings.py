"""Embedding generation module using SentenceTransformers."""

from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer

import config


class EmbeddingModel:
    """Handles embedding generation using SentenceTransformers."""

    _instance = None
    _model = None

    def __new__(cls):
        """Singleton pattern to avoid loading model multiple times."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if EmbeddingModel._model is None:
            EmbeddingModel._model = SentenceTransformer(config.EMBEDDING_MODEL)

    @property
    def model(self) -> SentenceTransformer:
        return EmbeddingModel._model

    @property
    def dimension(self) -> int:
        return config.EMBEDDING_DIMENSION

    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        return self.model.encode(text, convert_to_numpy=True)

    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> np.ndarray:
        """Generate embeddings for multiple texts."""
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a search query."""
        return self.embed_text(query)


# Convenience function for quick embedding
def get_embeddings(texts: Union[str, List[str]]) -> np.ndarray:
    """Get embeddings for text(s) using the singleton model."""
    model = EmbeddingModel()
    if isinstance(texts, str):
        return model.embed_text(texts)
    return model.embed_texts(texts)
