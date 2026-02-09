"""Orchestrates the complete 8-step ingestion pipeline.

Steps (per design doc Section 2.1):
    1. DISCOVER  -- scan knowledge_base/ for .md files
    2. PARSE     -- extract frontmatter + body
    3. CLASSIFY  -- AI-assign domain (skip unchanged via content hash)
    4. CHUNK     -- split into sections
    5. AI PREPROCESS -- distill chunks into structured format
    6. EMBED + STORE -- upsert into vector store
    7. REGISTER  -- update agent registry
    8. VALIDATE  -- basic retrieval quality check
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from buz_expert.agents.llm_provider import LLMProvider
from buz_expert.agents.registry import AgentRegistry
from buz_expert.config import AppSettings
from buz_expert.ingestion.classifier import DocumentClassifier
from buz_expert.ingestion.preprocessor import KnowledgePreprocessor
from buz_expert.knowledge.protocol import KnowledgeStore
from buz_expert.models import (
    AgentRegistration,
    AgentStatus,
    Chunk,
    ClassificationResult,
    ParsedDocument,
)

logger = logging.getLogger(__name__)


# ── Pipeline result summary ──────────────────────────────────────


@dataclass
class IngestionSummary:
    """Summary returned by a pipeline run."""

    files_discovered: int = 0
    files_processed: int = 0
    files_skipped: int = 0
    files_deleted: int = 0
    chunks_upserted: int = 0
    chunks_deleted: int = 0
    domains_created: int = 0
    domains_updated: int = 0
    domains_retired: int = 0
    errors: list[str] = field(default_factory=list)
    version: int = 0

    def __str__(self) -> str:
        parts = [
            f"{self.files_discovered} files discovered",
            f"{self.files_processed} processed",
            f"{self.files_skipped} skipped (unchanged)",
            f"{self.files_deleted} deleted",
            f"{self.chunks_upserted} chunks upserted",
        ]
        if self.chunks_deleted:
            parts.append(f"{self.chunks_deleted} chunks deleted")
        if self.domains_created:
            parts.append(f"{self.domains_created} new domains")
        if self.domains_retired:
            parts.append(f"{self.domains_retired} domains retired")
        if self.errors:
            parts.append(f"{len(self.errors)} errors")
        return ", ".join(parts)


# ── Per-file intermediate state ──────────────────────────────────


@dataclass
class _FileState:
    """Intermediate state tracked for a single file during ingestion."""

    path: Path
    content_hash: str = ""
    parsed: ParsedDocument | None = None
    classification: ClassificationResult | None = None
    chunks: list[Chunk] = field(default_factory=list)


# ── Pipeline ─────────────────────────────────────────────────────


class IngestionPipeline:
    """Full ingestion orchestrator.

    Parameters
    ----------
    knowledge_store:
        Vector store implementation (e.g. ChromaDB).
    registry:
        Agent registry for domain metadata.
    llm:
        LLM provider for classification and preprocessing.
    settings:
        Application configuration.
    """

    def __init__(
        self,
        knowledge_store: KnowledgeStore,
        registry: AgentRegistry,
        llm: LLMProvider,
        settings: AppSettings,
    ) -> None:
        self._store = knowledge_store
        self._registry = registry
        self._llm = llm
        self._settings = settings
        self._classifier = DocumentClassifier(llm=llm, registry=registry)
        self._preprocessor = KnowledgePreprocessor(llm=llm)

    # ── Public entry point ───────────────────────────────────────

    def run(
        self,
        kb_dir: Path,
        *,
        force: bool = False,
        domain_filter: str | None = None,
    ) -> IngestionSummary:
        """Execute the full ingestion pipeline.

        Parameters
        ----------
        kb_dir:
            Path to the ``knowledge_base/`` directory.
        force:
            If True, delete all existing data and rebuild from scratch.
        domain_filter:
            If set, only process files classified into this domain.

        Returns
        -------
        IngestionSummary
        """
        summary = IngestionSummary()
        summary.version = self._next_version()

        if force:
            self._force_reset()

        # Step 1: DISCOVER
        md_files = self._discover(kb_dir)
        summary.files_discovered = len(md_files)
        if not md_files:
            logger.info("No .md files found in %s", kb_dir)
            return summary

        # Track which source files we see so we can detect deletions
        seen_source_files: dict[str, str] = {}  # source_file -> domain_id

        for md_path in md_files:
            try:
                state = self._process_file(
                    md_path, kb_dir, summary.version, domain_filter
                )
            except Exception:
                logger.exception("Failed to process %s", md_path)
                summary.errors.append(str(md_path))
                continue

            if state is None:
                # Skipped (unchanged or filtered out)
                summary.files_skipped += 1
                # Still track it as seen so we don't delete it
                rel = str(md_path.relative_to(kb_dir))
                seen_source_files[rel] = ""
                continue

            assert state.classification is not None
            domain_id = state.classification.domain_id
            rel = str(md_path.relative_to(kb_dir))
            seen_source_files[rel] = domain_id

            # Step 6: EMBED + STORE
            if state.chunks:
                # Delete old chunks for this file first, then upsert new ones
                deleted = self._store.delete_chunks(domain_id, rel)
                summary.chunks_deleted += deleted

                result = self._store.upsert_chunks(domain_id, state.chunks)
                summary.chunks_upserted += result.chunks_upserted

            # Step 7: REGISTER
            is_new = self._update_registry(
                state.classification,
                state.chunks,
                rel,
                summary.version,
            )
            if is_new:
                summary.domains_created += 1
            else:
                summary.domains_updated += 1

            summary.files_processed += 1

        # Handle deletions: files that were previously ingested but no longer exist
        retired = self._handle_deletions(kb_dir, seen_source_files, summary)
        summary.domains_retired += retired

        # Step 8: VALIDATE (lightweight -- just log, full validation via CLI)
        self._quick_validate(summary)

        return summary

    # ── Step 1: DISCOVER ─────────────────────────────────────────

    def _discover(self, kb_dir: Path) -> list[Path]:
        """Recursively find all .md files in the knowledge base."""
        md_files = sorted(kb_dir.rglob("*.md"))
        logger.info("Discovered %d .md files in %s", len(md_files), kb_dir)
        return md_files

    # ── Steps 2-5 per file ───────────────────────────────────────

    def _process_file(
        self,
        md_path: Path,
        kb_dir: Path,
        version: int,
        domain_filter: str | None,
    ) -> _FileState | None:
        """Run steps 2 through 5 for a single file.

        Returns None if the file should be skipped.
        """
        # Lazy imports: these modules are built in parallel by another agent.
        # We import at call time so the module can load even if they
        # are not yet on disk.
        from buz_expert.ingestion.parser import parse_document
        from buz_expert.ingestion.chunker import chunk_document

        rel_path = str(md_path.relative_to(kb_dir))
        state = _FileState(path=md_path)

        # Read raw text
        try:
            raw_text = md_path.read_text(encoding="utf-8")
        except Exception:
            logger.warning("Cannot read %s (binary or encoding error); skipping", md_path)
            return None

        if not raw_text.strip():
            logger.warning("Empty file: %s; skipping", md_path)
            return None

        # Step 2: PARSE
        state.parsed = parse_document(raw_text, source_file=rel_path)

        # Content hash for incremental updates
        state.content_hash = _content_hash(raw_text)

        # Check if unchanged (skip)
        if self._is_unchanged(rel_path, state.content_hash):
            logger.debug("Unchanged: %s; skipping", rel_path)
            return None

        # Step 3: CLASSIFY
        state.classification = self._classifier.classify(
            metadata=state.parsed.metadata,
            body=state.parsed.body,
        )
        logger.info(
            "Classified %s -> %s (%s)",
            rel_path,
            state.classification.domain_id,
            "existing" if not state.classification.is_new_domain else "new",
        )

        # Apply domain filter
        if domain_filter and state.classification.domain_id != domain_filter:
            logger.debug("Filtered out %s (domain %s)", rel_path, state.classification.domain_id)
            return None

        # Step 4: CHUNK
        raw_chunks: list[Chunk] = chunk_document(
            parsed=state.parsed,
            domain=state.classification.domain_id,
        )

        # Step 5: AI PREPROCESS
        processed_chunks: list[Chunk] = []
        for chunk in raw_chunks:
            updated = chunk.model_copy(
                update={"version": version}
            )
            preprocessed = self._preprocessor.preprocess(updated)
            processed_chunks.append(preprocessed)

        state.chunks = processed_chunks
        return state

    # ── Incremental-change detection ─────────────────────────────

    def _is_unchanged(self, source_file: str, content_hash: str) -> bool:
        """Check if a file's content hash matches what is already registered."""
        # Look across all domains for a registration that references this hash
        for agent in self._registry.list_all():
            if agent.content_hash == content_hash:
                # This is a simple heuristic: if any agent's content_hash
                # matches, we consider the file unchanged. A more precise
                # approach would store per-file hashes, but for MVP this
                # is sufficient.
                return True
        return False

    # ── Step 7: REGISTER ─────────────────────────────────────────

    def _update_registry(
        self,
        classification: ClassificationResult,
        chunks: list[Chunk],
        source_file: str,
        version: int,
    ) -> bool:
        """Create or update the domain's agent registration.

        Returns True if a new domain was created, False if updated.
        """
        domain_id = classification.domain_id
        existing = self._registry.get(domain_id)

        # Collect topics from chunk section titles
        new_topics = list({c.section_title for c in chunks if c.section_title})

        # Estimate tokens (rough: word count * 1.3)
        new_tokens = sum(
            int(len(c.content.split()) * 1.3) for c in chunks
        )

        # Compute a combined content hash from all chunks
        combined = hashlib.sha256(
            "".join(c.content for c in chunks).encode()
        ).hexdigest()[:16]

        if existing:
            # Merge topics, increment counts
            merged_topics = list(set(existing.key_topics) | set(new_topics))
            updated = existing.model_copy(
                update={
                    "display_name": existing.display_name or classification.display_name,
                    "description": existing.description or f"Business domain: {classification.display_name}",
                    "key_topics": merged_topics,
                    "status": AgentStatus.ACTIVE,
                    "doc_count": existing.doc_count + 1,
                    "chunk_count": existing.chunk_count + len(chunks),
                    "total_tokens": existing.total_tokens + new_tokens,
                    "version": version,
                    "content_hash": combined,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            self._registry.register(updated)
            return False
        else:
            registration = AgentRegistration(
                domain_id=domain_id,
                display_name=classification.display_name,
                description=f"Business domain: {classification.display_name}",
                key_topics=new_topics,
                status=AgentStatus.ACTIVE,
                doc_count=1,
                chunk_count=len(chunks),
                total_tokens=new_tokens,
                version=version,
                content_hash=combined,
                updated_at=datetime.now(timezone.utc).isoformat(),
            )
            self._registry.register(registration)
            return True

    # ── Deletion handling ────────────────────────────────────────

    def _handle_deletions(
        self,
        kb_dir: Path,
        seen_source_files: dict[str, str],
        summary: IngestionSummary,
    ) -> int:
        """Detect and remove chunks for deleted files.

        Returns the number of domains that were retired.
        """
        retired_count = 0

        for agent in self._registry.list_all():
            if agent.status == AgentStatus.RETIRED:
                continue

            domain_id = agent.domain_id
            try:
                stored_files = self._store.get_source_files(domain_id)
            except Exception:
                logger.debug("Could not get source files for domain %s", domain_id)
                continue

            for stored_file in stored_files:
                if stored_file not in seen_source_files:
                    # File was deleted from disk
                    logger.info("Deleted file detected: %s (domain: %s)", stored_file, domain_id)
                    deleted = self._store.delete_chunks(domain_id, stored_file)
                    summary.chunks_deleted += deleted
                    summary.files_deleted += 1

            # Check if domain is now empty
            try:
                domain_info = [d for d in self._store.list_domains() if d.domain_id == domain_id]
                if domain_info and domain_info[0].chunk_count == 0:
                    self._registry.update_status(domain_id, AgentStatus.RETIRED)
                    logger.info("Domain %s retired (no remaining chunks)", domain_id)
                    retired_count += 1
            except Exception:
                logger.debug("Could not check domain emptiness for %s", domain_id)

        return retired_count

    # ── Force reset ──────────────────────────────────────────────

    def _force_reset(self) -> None:
        """Delete all collections and registry entries for a fresh rebuild."""
        logger.info("Force reset: deleting all domains and registry entries")
        for agent in self._registry.list_all():
            try:
                self._store.delete_domain(agent.domain_id)
            except Exception:
                logger.debug("Could not delete domain %s", agent.domain_id)
            self._registry.remove(agent.domain_id)

    # ── Versioning ───────────────────────────────────────────────

    def _next_version(self) -> int:
        """Compute the next version number based on existing registrations."""
        all_agents = self._registry.list_all()
        if not all_agents:
            return 1
        return max(a.version for a in all_agents) + 1

    # ── Step 8: Quick validate ───────────────────────────────────

    def _quick_validate(self, summary: IngestionSummary) -> None:
        """Lightweight post-ingestion sanity check.

        Full validation is done via ``buz-expert validate``.  Here we
        just log a brief summary so the user knows the run completed.
        """
        if summary.errors:
            logger.warning(
                "Ingestion completed with %d errors: %s",
                len(summary.errors),
                ", ".join(summary.errors),
            )
        else:
            logger.info("Ingestion completed successfully: %s", summary)


# ── Utility ──────────────────────────────────────────────────────


def _content_hash(text: str) -> str:
    """Compute a stable SHA-256 hash of text content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
