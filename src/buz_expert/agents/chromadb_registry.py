"""ChromaDB-backed implementation of the AgentRegistry protocol.

Stores AgentRegistration objects as JSON documents in a special
``__agent_registry`` ChromaDB collection. Each registration is keyed
by ``domain_id``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import chromadb

from buz_expert.models import AgentRegistration, AgentStatus

logger = logging.getLogger(__name__)

_REGISTRY_COLLECTION = "buz-agent-registry"


class ChromaDBAgentRegistry:
    """AgentRegistry backed by a persistent ChromaDB collection.

    Satisfies the ``buz_expert.agents.registry.AgentRegistry`` protocol.
    """

    def __init__(self, persist_dir: Path | str) -> None:
        self._persist_dir = Path(persist_dir)
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self._persist_dir))

    def _get_collection(self) -> chromadb.Collection:
        """Get or create the agent registry collection."""
        return self._client.get_or_create_collection(
            name=_REGISTRY_COLLECTION,
        )

    # ── protocol methods ─────────────────────────────────────────

    def register(self, registration: AgentRegistration) -> None:
        """Register or update an agent for a domain.

        The entire AgentRegistration is serialized to JSON and stored
        as the document. The domain_id serves as the unique identifier.
        """
        collection = self._get_collection()
        doc_json = registration.model_dump_json()

        # Store key metadata fields for ChromaDB filtering.
        metadata = {
            "domain_id": registration.domain_id,
            "display_name": registration.display_name,
            "status": registration.status.value,
            "doc_count": registration.doc_count,
            "chunk_count": registration.chunk_count,
            "version": registration.version,
        }

        collection.upsert(
            ids=[registration.domain_id],
            documents=[doc_json],
            metadatas=[metadata],
        )
        logger.info(
            "Registered agent: domain_id='%s', status=%s",
            registration.domain_id,
            registration.status.value,
        )

    def get(self, domain_id: str) -> AgentRegistration | None:
        """Retrieve a single agent registration by domain_id.

        Returns None if the domain is not registered.
        """
        collection = self._get_collection()
        try:
            result = collection.get(
                ids=[domain_id],
                include=["documents"],
            )
        except Exception:
            return None

        docs = result.get("documents", [])
        if not docs or not docs[0]:
            return None

        try:
            return AgentRegistration.model_validate_json(docs[0])
        except Exception as exc:
            logger.warning(
                "Failed to deserialize agent registration for '%s': %s",
                domain_id,
                exc,
            )
            return None

    def list_active(self) -> list[AgentRegistration]:
        """Return all registrations with status ACTIVE."""
        collection = self._get_collection()

        if collection.count() == 0:
            return []

        results = collection.get(
            where={"status": AgentStatus.ACTIVE.value},
            include=["documents"],
        )
        return self._deserialize_results(results)

    def list_all(self) -> list[AgentRegistration]:
        """Return all agent registrations regardless of status."""
        collection = self._get_collection()

        if collection.count() == 0:
            return []

        results = collection.get(include=["documents"])
        return self._deserialize_results(results)

    def update_status(self, domain_id: str, status: AgentStatus) -> None:
        """Update the status of an existing agent registration.

        Raises a warning if the domain is not registered.
        """
        existing = self.get(domain_id)
        if existing is None:
            logger.warning(
                "Cannot update status: domain '%s' not registered", domain_id
            )
            return

        existing.status = status
        self.register(existing)
        logger.info(
            "Updated domain '%s' status to %s", domain_id, status.value
        )

    def remove(self, domain_id: str) -> None:
        """Remove an agent registration entirely."""
        collection = self._get_collection()
        try:
            collection.delete(ids=[domain_id])
            logger.info("Removed agent registration: domain_id='%s'", domain_id)
        except Exception as exc:
            logger.warning(
                "Failed to remove agent '%s': %s", domain_id, exc
            )

    # ── internal helpers ─────────────────────────────────────────

    @staticmethod
    def _deserialize_results(results: dict) -> list[AgentRegistration]:
        """Deserialize ChromaDB results into AgentRegistration objects."""
        registrations: list[AgentRegistration] = []
        docs = results.get("documents", [])

        for doc in docs:
            if not doc:
                continue
            try:
                reg = AgentRegistration.model_validate_json(doc)
                registrations.append(reg)
            except Exception as exc:
                logger.warning("Skipping invalid registration: %s", exc)

        return registrations
