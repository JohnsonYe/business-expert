"""Knowledge store protocol — all code depends on this, not on ChromaDB."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from buz_expert.models import Chunk, DomainInfo, QueryResult, UpsertResult


@runtime_checkable
class KnowledgeStore(Protocol):
    def upsert_chunks(self, domain_id: str, chunks: list[Chunk]) -> UpsertResult: ...

    def query(
        self,
        domain_id: str,
        query_texts: list[str],
        top_k: int = 5,
        score_threshold: float = 0.3,
    ) -> QueryResult: ...

    def delete_chunks(self, domain_id: str, source_file: str) -> int: ...

    def delete_domain(self, domain_id: str) -> None: ...

    def list_domains(self) -> list[DomainInfo]: ...

    def get_source_files(self, domain_id: str) -> list[str]: ...

    def health_check(self) -> dict[str, str]: ...
