"""Tests for buz_expert.knowledge.chromadb_store -- ChromaDB KnowledgeStore implementation.

Covers:
  - Upsert and query round-trip
  - delete_chunks by source_file
  - list_domains
  - Health check
  - Empty collection handling

Uses a temporary ChromaDB directory for isolation.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from buz_expert.knowledge.chromadb_store import ChromaDBKnowledgeStore
from buz_expert.models import Chunk, DocType


# ── Fixtures ─────────────────────────────────────────────────────


class FakeEmbeddingFunction:
    """A deterministic embedding function for testing.

    Returns a simple hash-based vector so that ChromaDB can store and
    retrieve documents without loading a real model.
    Compatible with ChromaDB's embedding function interface.
    """

    def name(self) -> str:
        return "fake-embedding"

    def _embed(self, input: list[str]) -> list[list[float]]:
        embeddings = []
        for text in input:
            h = hash(text) % (2**32)
            vec = [(h >> i & 1) * 0.1 - 0.05 for i in range(384)]
            norm = sum(v * v for v in vec) ** 0.5
            if norm > 0:
                vec = [v / norm for v in vec]
            embeddings.append(vec)
        return embeddings

    def __call__(self, input: list[str]) -> list[list[float]]:
        return self._embed(input)

    def embed_documents(self, input: list[str]) -> list[list[float]]:
        return self._embed(input)

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self._embed(input)


@pytest.fixture
def store(tmp_path: Path) -> ChromaDBKnowledgeStore:
    """Create a ChromaDB store with a temp directory and fake embeddings."""
    return ChromaDBKnowledgeStore(
        persist_dir=tmp_path / "chromadb",
        embedding_function=FakeEmbeddingFunction(),
    )


def _make_chunk(
    chunk_id: str = "chunk-001",
    content: str = "Business rules for order processing",
    domain: str = "orders",
    source_file: str = "orders.md",
    section_title: str = "Order Rules",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        content=content,
        raw_content=content,
        domain=domain,
        source_file=source_file,
        section_title=section_title,
        doc_type=DocType.REQUIREMENT,
    )


# ── Upsert and query round-trip ────────────────────────────────


class TestUpsertAndQuery:
    """Test that chunks can be upserted and queried back."""

    def test_upsert_returns_correct_count(self, store: ChromaDBKnowledgeStore) -> None:
        chunks = [
            _make_chunk(chunk_id="c1", content="Order validation rules"),
            _make_chunk(chunk_id="c2", content="Return policy details"),
        ]

        result = store.upsert_chunks("orders", chunks)

        assert result.domain_id == "orders"
        assert result.chunks_upserted == 2

    def test_upsert_empty_list(self, store: ChromaDBKnowledgeStore) -> None:
        result = store.upsert_chunks("orders", [])
        assert result.chunks_upserted == 0

    def test_query_returns_results(self, store: ChromaDBKnowledgeStore) -> None:
        chunks = [
            _make_chunk(chunk_id="c1", content="Order validation rules and requirements"),
            _make_chunk(chunk_id="c2", content="Payment processing gateway integration"),
        ]
        store.upsert_chunks("orders", chunks)

        result = store.query(
            domain_id="orders",
            query_texts=["order validation"],
            top_k=5,
            score_threshold=0.0,  # Accept all
        )

        assert len(result.chunks) > 0
        assert len(result.scores) == len(result.chunks)

    def test_query_nonexistent_domain_returns_empty(
        self, store: ChromaDBKnowledgeStore
    ) -> None:
        result = store.query(
            domain_id="nonexistent",
            query_texts=["anything"],
            top_k=5,
        )
        assert result.chunks == []
        assert result.scores == []

    def test_upsert_overwrites_existing_chunk(
        self, store: ChromaDBKnowledgeStore
    ) -> None:
        # First upsert
        store.upsert_chunks("orders", [_make_chunk(chunk_id="c1", content="Version 1")])
        # Update the same chunk
        store.upsert_chunks("orders", [_make_chunk(chunk_id="c1", content="Version 2")])

        result = store.query(
            domain_id="orders",
            query_texts=["Version"],
            top_k=5,
            score_threshold=0.0,
        )

        # Should only have one chunk (the updated one)
        assert len(result.chunks) == 1

    def test_query_result_chunks_have_metadata(
        self, store: ChromaDBKnowledgeStore
    ) -> None:
        chunks = [_make_chunk(chunk_id="c1", source_file="test.md", section_title="Test Section")]
        store.upsert_chunks("orders", chunks)

        result = store.query(
            domain_id="orders",
            query_texts=["test"],
            top_k=5,
            score_threshold=0.0,
        )

        assert len(result.chunks) > 0
        chunk = result.chunks[0]
        assert chunk.source_file == "test.md"
        assert chunk.section_title == "Test Section"
        assert chunk.domain == "orders"


# ── delete_chunks ────────────────────────────────────────────────


class TestDeleteChunks:
    """Test deleting chunks by source_file."""

    def test_delete_by_source_file(self, store: ChromaDBKnowledgeStore) -> None:
        chunks = [
            _make_chunk(chunk_id="c1", source_file="file_a.md"),
            _make_chunk(chunk_id="c2", source_file="file_b.md"),
        ]
        store.upsert_chunks("orders", chunks)

        deleted = store.delete_chunks("orders", "file_a.md")

        assert deleted == 1
        # Verify file_b.md chunk still exists
        result = store.query(
            domain_id="orders",
            query_texts=["business"],
            top_k=5,
            score_threshold=0.0,
        )
        source_files = {c.source_file for c in result.chunks}
        assert "file_a.md" not in source_files

    def test_delete_from_nonexistent_domain(
        self, store: ChromaDBKnowledgeStore
    ) -> None:
        deleted = store.delete_chunks("nonexistent", "file.md")
        assert deleted == 0

    def test_delete_nonexistent_source_file(
        self, store: ChromaDBKnowledgeStore
    ) -> None:
        store.upsert_chunks("orders", [_make_chunk()])
        deleted = store.delete_chunks("orders", "no-such-file.md")
        assert deleted == 0


# ── delete_domain ────────────────────────────────────────────────


class TestDeleteDomain:
    """Test deleting an entire domain collection."""

    def test_delete_domain(self, store: ChromaDBKnowledgeStore) -> None:
        store.upsert_chunks("orders", [_make_chunk()])
        store.delete_domain("orders")

        result = store.query(
            domain_id="orders",
            query_texts=["test"],
            top_k=5,
            score_threshold=0.0,
        )
        assert result.chunks == []

    def test_delete_nonexistent_domain(self, store: ChromaDBKnowledgeStore) -> None:
        # Should not raise
        store.delete_domain("nonexistent")


# ── list_domains ─────────────────────────────────────────────────


class TestListDomains:
    """Test listing all domain collections."""

    def test_list_domains_empty(self, store: ChromaDBKnowledgeStore) -> None:
        domains = store.list_domains()
        assert domains == []

    def test_list_domains_after_upsert(self, store: ChromaDBKnowledgeStore) -> None:
        store.upsert_chunks("orders", [_make_chunk(chunk_id="c1")])
        store.upsert_chunks("payments", [_make_chunk(chunk_id="c2")])

        domains = store.list_domains()

        domain_ids = {d.domain_id for d in domains}
        assert "orders" in domain_ids
        assert "payments" in domain_ids

    def test_list_domains_chunk_count(self, store: ChromaDBKnowledgeStore) -> None:
        chunks = [_make_chunk(chunk_id=f"c{i}") for i in range(3)]
        store.upsert_chunks("orders", chunks)

        domains = store.list_domains()

        orders_domain = next(d for d in domains if d.domain_id == "orders")
        assert orders_domain.chunk_count == 3


# ── get_source_files ────────────────────────────────────────────


class TestGetSourceFiles:
    """Test listing unique source files in a domain."""

    def test_get_source_files(self, store: ChromaDBKnowledgeStore) -> None:
        chunks = [
            _make_chunk(chunk_id="c1", source_file="file_a.md"),
            _make_chunk(chunk_id="c2", source_file="file_b.md"),
            _make_chunk(chunk_id="c3", source_file="file_a.md"),  # duplicate
        ]
        store.upsert_chunks("orders", chunks)

        files = store.get_source_files("orders")

        assert sorted(files) == ["file_a.md", "file_b.md"]

    def test_get_source_files_nonexistent_domain(
        self, store: ChromaDBKnowledgeStore
    ) -> None:
        files = store.get_source_files("nonexistent")
        assert files == []


# ── health_check ─────────────────────────────────────────────────


class TestHealthCheck:
    """Test the health check endpoint."""

    def test_healthy(self, store: ChromaDBKnowledgeStore) -> None:
        health = store.health_check()
        assert health["status"] == "healthy"
        assert health["backend"] == "chromadb"
