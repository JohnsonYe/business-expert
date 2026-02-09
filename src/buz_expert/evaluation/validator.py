"""Ingestion quality validator (``buz-expert validate``).

Implements Layer 1 validation from design doc Section 7.1:
  - Retrieval hit rate: synthetic query from H2 heading -> verify expected
    chunk in top-3 results.
  - Coverage: are all H2 sections from source docs indexed?
  - Chunk integrity: non-empty content, correct metadata fields.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from buz_expert.agents.registry import AgentRegistry
from buz_expert.knowledge.protocol import KnowledgeStore
from buz_expert.models import AgentStatus

logger = logging.getLogger(__name__)


# ── Result data structures ───────────────────────────────────────


@dataclass
class DomainValidationResult:
    """Validation results for a single domain."""

    domain_id: str
    chunk_count: int = 0
    retrieval_hits: int = 0
    retrieval_tests: int = 0
    coverage_indexed: int = 0
    coverage_total: int = 0
    integrity_pass: int = 0
    integrity_fail: int = 0
    issues: list[str] = field(default_factory=list)

    @property
    def retrieval_hit_rate(self) -> float:
        if self.retrieval_tests == 0:
            return 0.0
        return self.retrieval_hits / self.retrieval_tests

    @property
    def coverage_rate(self) -> float:
        if self.coverage_total == 0:
            return 0.0
        return self.coverage_indexed / self.coverage_total

    @property
    def integrity_rate(self) -> float:
        total = self.integrity_pass + self.integrity_fail
        if total == 0:
            return 0.0
        return self.integrity_pass / total


@dataclass
class ValidationReport:
    """Aggregate validation report across all domains."""

    domain_results: list[DomainValidationResult] = field(default_factory=list)
    overall_retrieval_hit_rate: float = 0.0
    overall_coverage_rate: float = 0.0
    overall_integrity_rate: float = 0.0

    def __str__(self) -> str:
        return format_report(self)


# ── Validator ────────────────────────────────────────────────────


class IngestionValidator:
    """Validates ingestion quality across all active domains.

    Parameters
    ----------
    store:
        Knowledge store to query for chunks.
    registry:
        Agent registry to enumerate domains and their metadata.
    knowledge_base_dir:
        Path to source documents, used for coverage checks.
        Defaults to ``knowledge_base/`` in the current directory.
    """

    def __init__(
        self,
        store: KnowledgeStore,
        registry: AgentRegistry,
        knowledge_base_dir: Path | None = None,
    ) -> None:
        self._store = store
        self._registry = registry
        self._kb_dir = knowledge_base_dir or Path("knowledge_base")

    # ── Public API ───────────────────────────────────────────────

    def validate(self) -> str:
        """Run all validation checks and return a formatted report string."""
        report = self._build_report()
        return str(report)

    def validate_report(self) -> ValidationReport:
        """Run all validation checks and return the structured report."""
        return self._build_report()

    # ── Report builder ───────────────────────────────────────────

    def _build_report(self) -> ValidationReport:
        agents = self._registry.list_all()
        active_agents = [a for a in agents if a.status == AgentStatus.ACTIVE]

        if not active_agents:
            return ValidationReport()

        report = ValidationReport()
        for agent in active_agents:
            result = self._validate_domain(agent.domain_id, agent.key_topics)
            report.domain_results.append(result)

        # Compute overall rates
        total_hits = sum(r.retrieval_hits for r in report.domain_results)
        total_tests = sum(r.retrieval_tests for r in report.domain_results)
        total_cov_indexed = sum(r.coverage_indexed for r in report.domain_results)
        total_cov_total = sum(r.coverage_total for r in report.domain_results)
        total_int_pass = sum(r.integrity_pass for r in report.domain_results)
        total_int_fail = sum(r.integrity_fail for r in report.domain_results)

        report.overall_retrieval_hit_rate = (
            total_hits / total_tests if total_tests > 0 else 0.0
        )
        report.overall_coverage_rate = (
            total_cov_indexed / total_cov_total if total_cov_total > 0 else 0.0
        )
        total_int = total_int_pass + total_int_fail
        report.overall_integrity_rate = (
            total_int_pass / total_int if total_int > 0 else 0.0
        )

        return report

    # ── Per-domain validation ────────────────────────────────────

    def _validate_domain(
        self,
        domain_id: str,
        key_topics: list[str],
    ) -> DomainValidationResult:
        result = DomainValidationResult(domain_id=domain_id)

        # Get all chunks for this domain via a broad query
        try:
            # Use a generic query to retrieve chunks for integrity + coverage
            query_result = self._store.query(
                domain_id=domain_id,
                query_texts=["business requirements"],
                top_k=1000,
                score_threshold=0.0,
            )
            chunks = query_result.chunks
        except Exception:
            logger.exception("Failed to query domain %s", domain_id)
            result.issues.append(f"Failed to query domain {domain_id}")
            return result

        result.chunk_count = len(chunks)

        # ── Chunk integrity ──────────────────────────────────────
        for chunk in chunks:
            issues = self._check_chunk_integrity(chunk, domain_id)
            if issues:
                result.integrity_fail += 1
                result.issues.extend(issues)
            else:
                result.integrity_pass += 1

        # ── Coverage check ───────────────────────────────────────
        # Compare indexed section titles against H2 headings in source docs
        indexed_sections = {c.section_title for c in chunks if c.section_title}
        source_sections = self._extract_h2_headings_for_domain(domain_id, chunks)

        result.coverage_total = len(source_sections)
        result.coverage_indexed = len(source_sections & indexed_sections)

        missing = source_sections - indexed_sections
        if missing:
            result.issues.append(
                f"Missing sections in {domain_id}: {', '.join(sorted(missing))}"
            )

        # ── Retrieval hit rate ───────────────────────────────────
        # For each key topic (or section title), issue a synthetic query
        # and verify the expected chunk appears in top-3
        test_queries = self._build_test_queries(key_topics, indexed_sections)
        for query_text, expected_section in test_queries:
            result.retrieval_tests += 1
            try:
                qr = self._store.query(
                    domain_id=domain_id,
                    query_texts=[query_text],
                    top_k=3,
                    score_threshold=0.0,
                )
                returned_sections = {c.section_title for c in qr.chunks}
                if expected_section in returned_sections:
                    result.retrieval_hits += 1
                else:
                    result.issues.append(
                        f"Retrieval miss: query '{query_text}' did not return "
                        f"section '{expected_section}' in top-3"
                    )
            except Exception:
                result.issues.append(
                    f"Retrieval query failed for '{query_text}'"
                )

        return result

    # ── Integrity check ──────────────────────────────────────────

    @staticmethod
    def _check_chunk_integrity(chunk, domain_id: str) -> list[str]:
        """Validate a single chunk has required fields and content."""
        issues: list[str] = []

        if not chunk.content or not chunk.content.strip():
            issues.append(
                f"Empty content in chunk {chunk.chunk_id} ({domain_id})"
            )
        if not chunk.source_file:
            issues.append(
                f"Missing source_file in chunk {chunk.chunk_id} ({domain_id})"
            )
        if chunk.domain != domain_id:
            issues.append(
                f"Domain mismatch in chunk {chunk.chunk_id}: "
                f"expected '{domain_id}', got '{chunk.domain}'"
            )

        return issues

    # ── Coverage: extract H2 headings from source files ──────────

    def _extract_h2_headings_for_domain(
        self,
        domain_id: str,
        chunks: list,
    ) -> set[str]:
        """Extract H2 headings from source documents belonging to this domain.

        We look at the source_file paths stored in chunk metadata and
        read those files from the knowledge base directory.
        """
        source_files = {c.source_file for c in chunks if c.source_file}
        all_headings: set[str] = set()

        for rel_path in source_files:
            full_path = self._kb_dir / rel_path
            if not full_path.exists():
                continue
            try:
                text = full_path.read_text(encoding="utf-8")
            except Exception:
                continue
            headings = _extract_h2_headings(text)
            all_headings.update(headings)

        return all_headings

    # ── Test query generation ────────────────────────────────────

    @staticmethod
    def _build_test_queries(
        key_topics: list[str],
        indexed_sections: set[str],
    ) -> list[tuple[str, str]]:
        """Build (query_text, expected_section) pairs for retrieval testing.

        Strategy:
        - Use section titles as synthetic queries (the design doc says
          "synthetic query from H2 heading").
        - For each section, the query is a natural-language version of the
          heading, and the expected result is that same section title.
        """
        queries: list[tuple[str, str]] = []
        seen: set[str] = set()

        # Prefer indexed sections (these have chunks we can verify against)
        for section in sorted(indexed_sections):
            if section in seen:
                continue
            seen.add(section)
            # Convert heading to a query-like phrase
            query = f"What are the requirements for {section}?"
            queries.append((query, section))

        # Also test key topics that may not exactly match section titles
        for topic in key_topics:
            if topic in seen:
                continue
            seen.add(topic)
            # For topics, we look for any section that might match
            # but since we can't know the exact section, we pair with the topic itself
            query = f"Tell me about {topic}"
            queries.append((query, topic))

        return queries


# ── Helpers ──────────────────────────────────────────────────────

_H2_PATTERN = re.compile(r"^##\s+(.+)$", re.MULTILINE)


def _extract_h2_headings(markdown_text: str) -> set[str]:
    """Extract all H2 (##) headings from markdown text."""
    return {m.group(1).strip() for m in _H2_PATTERN.finditer(markdown_text)}


# ── Report formatting ────────────────────────────────────────────


def format_report(report: ValidationReport) -> str:
    """Format a ValidationReport as a human-readable string."""
    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("  Buz-Expert Ingestion Validation Report")
    lines.append("=" * 60)
    lines.append("")

    if not report.domain_results:
        lines.append("  No active domains found. Run 'buz-expert ingest' first.")
        lines.append("")
        return "\n".join(lines)

    for dr in report.domain_results:
        lines.append(f"  Domain: {dr.domain_id}")
        lines.append(f"    Chunks: {dr.chunk_count}")
        lines.append(
            f"    Retrieval hit rate: {dr.retrieval_hit_rate:.0%} "
            f"({dr.retrieval_hits}/{dr.retrieval_tests})"
        )
        lines.append(
            f"    Coverage: {dr.coverage_rate:.0%} "
            f"({dr.coverage_indexed}/{dr.coverage_total})"
        )
        lines.append(
            f"    Chunk integrity: {dr.integrity_rate:.0%} "
            f"({dr.integrity_pass} pass, {dr.integrity_fail} fail)"
        )
        if dr.issues:
            lines.append(f"    Issues ({len(dr.issues)}):")
            for issue in dr.issues[:10]:  # Cap display at 10
                lines.append(f"      - {issue}")
            if len(dr.issues) > 10:
                lines.append(f"      ... and {len(dr.issues) - 10} more")
        lines.append("")

    lines.append("-" * 60)
    lines.append("  Overall:")
    lines.append(f"    Retrieval hit rate: {report.overall_retrieval_hit_rate:.0%}")
    lines.append(f"    Coverage: {report.overall_coverage_rate:.0%}")
    lines.append(f"    Chunk integrity: {report.overall_integrity_rate:.0%}")

    # Pass / Fail summary
    hit_ok = report.overall_retrieval_hit_rate >= 0.90
    cov_ok = report.overall_coverage_rate >= 1.0
    int_ok = report.overall_integrity_rate >= 1.0

    lines.append("")
    lines.append(
        f"    Retrieval:  {'PASS' if hit_ok else 'FAIL'} (target >= 90%)"
    )
    lines.append(
        f"    Coverage:   {'PASS' if cov_ok else 'FAIL'} (target 100%)"
    )
    lines.append(
        f"    Integrity:  {'PASS' if int_ok else 'FAIL'} (target 100%)"
    )
    lines.append("=" * 60)
    lines.append("")
    return "\n".join(lines)
