"""ChromaDB implementation of the KnowledgeStore protocol.

Each business domain gets its own ChromaDB collection (``domain_{domain_id}``).
Collections use the sentence-transformers embedding function and persist to a
configurable directory on disk.
"""

from __future__ import annotations

import logging
from pathlib import Path

import chromadb
import chromadb.errors
from chromadb.api.types import EmbeddingFunction

from buz_expert.models import Chunk, DocType, DomainInfo, QueryResult, UpsertResult

logger = logging.getLogger(__name__)

_COLLECTION_PREFIX = "domain_"


def _collection_name(domain_id: str) -> str:
    """Build a ChromaDB collection name from a domain id."""
    return f"{_COLLECTION_PREFIX}{domain_id}"


class ChromaDBKnowledgeStore:
    """KnowledgeStore backed by a persistent ChromaDB instance.

    Satisfies the ``buz_expert.knowledge.protocol.KnowledgeStore`` protocol.
    """

    def __init__(
        self,
        persist_dir: Path | str,
        embedding_function: EmbeddingFunction,
    ) -> None:
        self._persist_dir = Path(persist_dir)
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._embedding_fn = embedding_function
        self._client = chromadb.PersistentClient(path=str(self._persist_dir))

    # ── helpers ───────────────────────────────────────────────────

    def _get_or_create_collection(self, domain_id: str) -> chromadb.Collection:
        """Return the collection for *domain_id*, creating it if necessary."""
        name = _collection_name(domain_id)
        return self._client.get_or_create_collection(
            name=name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    # ── protocol methods ─────────────────────────────────────────

    def upsert_chunks(self, domain_id: str, chunks: list[Chunk]) -> UpsertResult:
        """Upsert chunks into the domain's collection.

        Existing chunks with the same IDs are replaced. Returns an
        ``UpsertResult`` with the count of upserted chunks.
        """
        if not chunks:
            return UpsertResult(domain_id=domain_id, chunks_upserted=0)

        collection = self._get_or_create_collection(domain_id)

        ids = [c.chunk_id for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [c.to_metadata() for c in chunks]

        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

        logger.info(
            "Upserted %d chunks into domain '%s'", len(chunks), domain_id
        )
        return UpsertResult(domain_id=domain_id, chunks_upserted=len(chunks))

    def query(
        self,
        domain_id: str,
        query_texts: list[str],
        top_k: int = 5,
        score_threshold: float = 0.3,
    ) -> QueryResult:
        """Semantic search within a domain's collection.

        Args:
            domain_id: The domain to search in.
            query_texts: One or more query strings.
            top_k: Maximum number of results to return.
            score_threshold: Minimum similarity score (cosine). Results below
                this threshold are filtered out.

        Returns:
            A ``QueryResult`` containing matching chunks and their scores.
        """
        name = _collection_name(domain_id)
        try:
            collection = self._client.get_collection(
                name=name,
                embedding_function=self._embedding_fn,
            )
        except (ValueError, chromadb.errors.NotFoundError):
            logger.warning("Collection for domain '%s' not found", domain_id)
            return QueryResult()

        results = collection.query(
            query_texts=query_texts,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        chunks: list[Chunk] = []
        scores: list[float] = []

        # ChromaDB returns nested lists (one per query text). Flatten them.
        all_ids = results.get("ids", [[]])
        all_documents = results.get("documents", [[]])
        all_metadatas = results.get("metadatas", [[]])
        all_distances = results.get("distances", [[]])

        for q_idx in range(len(all_ids)):
            q_ids = all_ids[q_idx]
            q_docs = all_documents[q_idx] if all_documents else []
            q_metas = all_metadatas[q_idx] if all_metadatas else []
            q_dists = all_distances[q_idx] if all_distances else []

            for i, chunk_id in enumerate(q_ids):
                # ChromaDB cosine distance: 0 = identical, 2 = opposite.
                # Convert to similarity: similarity = 1 - distance.
                distance = q_dists[i] if i < len(q_dists) else 1.0
                similarity = 1.0 - distance

                if similarity < score_threshold:
                    continue

                meta = q_metas[i] if i < len(q_metas) else {}
                doc_text = q_docs[i] if i < len(q_docs) else ""

                chunk = Chunk(
                    chunk_id=chunk_id,
                    content=doc_text,
                    raw_content=meta.get("raw_content", doc_text),
                    domain=meta.get("domain", domain_id),
                    source_file=meta.get("source_file", ""),
                    section_title=meta.get("section_title", ""),
                    doc_type=DocType(meta.get("doc_type", "unknown")),
                    version=int(meta.get("version", "1")),
                    ingested_at=meta.get("ingested_at", ""),
                )
                chunks.append(chunk)
                scores.append(round(similarity, 4))

        return QueryResult(chunks=chunks, scores=scores)

    def delete_chunks(self, domain_id: str, source_file: str) -> int:
        """Delete all chunks from a specific source file within a domain.

        Returns the number of chunks deleted.
        """
        name = _collection_name(domain_id)
        try:
            collection = self._client.get_collection(
                name=name,
                embedding_function=self._embedding_fn,
            )
        except (ValueError, chromadb.errors.NotFoundError):
            return 0

        # Find chunks matching the source file.
        existing = collection.get(
            where={"source_file": source_file},
            include=[],
        )
        ids_to_delete = existing.get("ids", [])

        if ids_to_delete:
            collection.delete(ids=ids_to_delete)
            logger.info(
                "Deleted %d chunks for source_file='%s' from domain '%s'",
                len(ids_to_delete),
                source_file,
                domain_id,
            )

        return len(ids_to_delete)

    def delete_domain(self, domain_id: str) -> None:
        """Delete an entire domain collection."""
        name = _collection_name(domain_id)
        try:
            self._client.delete_collection(name=name)
            logger.info("Deleted domain collection: %s", name)
        except (ValueError, chromadb.errors.NotFoundError):
            logger.warning(
                "Cannot delete domain '%s': collection does not exist", domain_id
            )

    def list_domains(self) -> list[DomainInfo]:
        """List all domain collections with their chunk counts."""
        collections = self._client.list_collections()
        domains: list[DomainInfo] = []

        for col in collections:
            name = col.name if hasattr(col, "name") else str(col)
            if not name.startswith(_COLLECTION_PREFIX):
                continue

            domain_id = name[len(_COLLECTION_PREFIX):]
            try:
                collection = self._client.get_collection(
                    name=name,
                    embedding_function=self._embedding_fn,
                )
                count = collection.count()
            except Exception:
                count = 0

            domains.append(
                DomainInfo(
                    domain_id=domain_id,
                    chunk_count=count,
                )
            )

        return domains

    def get_source_files(self, domain_id: str) -> list[str]:
        """Return all unique source_file values stored in a domain."""
        name = _collection_name(domain_id)
        try:
            collection = self._client.get_collection(
                name=name,
                embedding_function=self._embedding_fn,
            )
        except (ValueError, chromadb.errors.NotFoundError):
            return []

        # Retrieve all metadatas to extract unique source files.
        all_data = collection.get(include=["metadatas"])
        metadatas = all_data.get("metadatas", [])

        source_files: set[str] = set()
        for meta in metadatas:
            if meta and "source_file" in meta:
                source_files.add(meta["source_file"])

        return sorted(source_files)

    def health_check(self) -> dict[str, str]:
        """Return health status of the ChromaDB backend."""
        try:
            heartbeat = self._client.heartbeat()
            collection_count = len(self._client.list_collections())
            return {
                "status": "healthy",
                "backend": "chromadb",
                "persist_dir": str(self._persist_dir),
                "heartbeat": str(heartbeat),
                "collections": str(collection_count),
            }
        except Exception as exc:
            return {
                "status": "unhealthy",
                "backend": "chromadb",
                "error": str(exc),
            }
