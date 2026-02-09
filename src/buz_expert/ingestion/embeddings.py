"""Embedding function wrapper for ChromaDB.

Provides a ChromaDB-compatible embedding function using sentence-transformers.
The model is lazily loaded on first call to avoid slow imports at startup.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


class SentenceTransformerEmbeddingFunction(EmbeddingFunction[Documents]):
    """ChromaDB-compatible embedding function backed by sentence-transformers.

    The underlying SentenceTransformer model is lazily loaded on the first
    call to ``__call__``, so importing this module is cheap.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self._model_name = model_name
        self._model: SentenceTransformer | None = None

    def _load_model(self) -> SentenceTransformer:
        """Load the sentence-transformers model (once)."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for embeddings. "
                    "Install it with: pip install sentence-transformers"
                ) from exc

            logger.info("Loading embedding model: %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)
            logger.info("Embedding model loaded successfully")
        return self._model

    def __call__(self, input: Documents) -> Embeddings:
        """Embed a list of text documents.

        Args:
            input: List of text strings to embed.

        Returns:
            List of embedding vectors (list of floats).
        """
        model = self._load_model()
        embeddings = model.encode(input, convert_to_numpy=True)
        # sentence-transformers returns numpy arrays; ChromaDB expects list[list[float]].
        return [embedding.tolist() for embedding in embeddings]


def create_embedding_function(
    model_name: str = DEFAULT_MODEL_NAME,
) -> SentenceTransformerEmbeddingFunction:
    """Factory function to create a ChromaDB-compatible embedding function.

    Args:
        model_name: Name of the sentence-transformers model to use.

    Returns:
        A ChromaDB EmbeddingFunction instance.
    """
    return SentenceTransformerEmbeddingFunction(model_name=model_name)
