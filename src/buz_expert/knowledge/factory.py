"""Factory for creating KnowledgeStore implementations.

Reads the backend type from configuration and returns the appropriate
implementation. MVP supports only ChromaDB.
"""

from __future__ import annotations

from pathlib import Path

from buz_expert.config import KnowledgeStoreConfig
from buz_expert.ingestion.embeddings import create_embedding_function
from buz_expert.knowledge.chromadb_store import ChromaDBKnowledgeStore
from buz_expert.knowledge.protocol import KnowledgeStore


def create_knowledge_store(config: KnowledgeStoreConfig) -> KnowledgeStore:
    """Create a KnowledgeStore from the given configuration.

    Args:
        config: Knowledge store configuration specifying the backend and
            backend-specific settings.

    Returns:
        A concrete KnowledgeStore implementation.

    Raises:
        ValueError: If the configured backend is not supported.
    """
    backend = config.backend.lower()

    if backend == "chromadb":
        persist_dir = Path(config.chromadb_persist_dir)
        embedding_fn = create_embedding_function()
        return ChromaDBKnowledgeStore(
            persist_dir=persist_dir,
            embedding_function=embedding_fn,
        )

    raise ValueError(
        f"Unsupported knowledge store backend: '{config.backend}'. "
        f"Supported backends: chromadb"
    )
