"""Tests for buz_expert.evaluation.citation_verifier -- Anti-hallucination check.

Covers:
  - Grounded findings (citation exists in retrieved chunks)
  - Ungrounded findings (citation doesn't match)
  - Faithfulness score thresholds
  - Mixed grounded/ungrounded findings
  - Partial matching on source_file
"""

from __future__ import annotations

import pytest

from buz_expert.config import ReviewConfig
from buz_expert.evaluation.citation_verifier import (
    _build_citation_index,
    _is_cited_finding,
    _normalize,
    verify_citations,
)
from buz_expert.models import (
    Chunk,
    Dimension,
    DomainReviewResult,
    Finding,
    Severity,
)


# ── Helpers ──────────────────────────────────────────────────────


def _make_chunk(source_file: str, section_title: str, domain: str = "test") -> Chunk:
    return Chunk(
        chunk_id="chunk-test",
        content="Content",
        raw_content="Raw content",
        domain=domain,
        source_file=source_file,
        section_title=section_title,
    )


def _make_finding(
    dimension: Dimension = Dimension.BUSINESS_REQUIREMENTS,
    severity: Severity = Severity.MEDIUM,
    source_file: str | None = "doc.md",
    section_title: str | None = "Section",
) -> Finding:
    return Finding(
        dimension=dimension,
        severity=severity,
        description="Test finding",
        evidence="Test evidence",
        source_file=source_file,
        section_title=section_title,
    )


def _make_review(findings: list[Finding]) -> DomainReviewResult:
    return DomainReviewResult(
        domain="test-domain",
        model_used="mock",
        alignment_score=0.8,
        findings=findings,
    )


def _default_config() -> ReviewConfig:
    return ReviewConfig(
        faithfulness_threshold=0.90,
        faithfulness_warning_threshold=0.70,
    )


# ── Grounded findings (citation exists) ─────────────────────────


class TestGroundedFindings:
    """Test verification of findings whose citations match retrieved chunks."""

    def test_all_findings_grounded(self) -> None:
        chunks = [_make_chunk("doc.md", "Section A"), _make_chunk("doc.md", "Section B")]
        findings = [
            _make_finding(source_file="doc.md", section_title="Section A"),
            _make_finding(source_file="doc.md", section_title="Section B"),
        ]
        review = _make_review(findings)

        result = verify_citations(review, chunks, _default_config())

        assert result.faithfulness_score == 1.0
        assert result.total_cited == 2
        assert result.grounded_count == 2
        assert result.warning is None
        # All findings should be marked grounded
        for f in result.verified_review.findings:
            if f.dimension == Dimension.BUSINESS_REQUIREMENTS:
                assert f.is_grounded is True

    def test_case_insensitive_matching(self) -> None:
        chunks = [_make_chunk("Doc.MD", "SECTION A")]
        findings = [_make_finding(source_file="doc.md", section_title="section a")]
        review = _make_review(findings)

        result = verify_citations(review, chunks, _default_config())
        assert result.faithfulness_score == 1.0

    def test_partial_match_on_source_file(self) -> None:
        """When section_title doesn't match but source_file does, still grounded."""
        chunks = [_make_chunk("doc.md", "Original Section")]
        findings = [_make_finding(source_file="doc.md", section_title="Different Section")]
        review = _make_review(findings)

        result = verify_citations(review, chunks, _default_config())
        # Should match on source_file alone (partial matching)
        assert result.grounded_count == 1


# ── Ungrounded findings (citation doesn't match) ────────────────


class TestUngroundedFindings:
    """Test verification of findings whose citations don't match any chunk."""

    def test_all_findings_ungrounded(self) -> None:
        chunks = [_make_chunk("real-doc.md", "Real Section")]
        findings = [
            _make_finding(source_file="hallucinated-doc.md", section_title="Fake Section"),
            _make_finding(source_file="another-fake.md", section_title="Another Fake"),
        ]
        review = _make_review(findings)

        result = verify_citations(review, chunks, _default_config())

        assert result.faithfulness_score == 0.0
        assert result.total_cited == 2
        assert result.grounded_count == 0
        # Below warning threshold, so warning should mention critically low
        assert result.warning is not None
        assert "critically low" in result.warning.lower()

    def test_ungrounded_findings_marked(self) -> None:
        chunks = [_make_chunk("real-doc.md", "Real Section")]
        findings = [_make_finding(source_file="fake-doc.md", section_title="Fake")]
        review = _make_review(findings)

        result = verify_citations(review, chunks, _default_config())

        cited_findings = [
            f for f in result.verified_review.findings
            if f.dimension in (Dimension.BUSINESS_REQUIREMENTS, Dimension.CODING_STANDARDS)
        ]
        for f in cited_findings:
            assert f.is_grounded is False


# ── Faithfulness score thresholds ───────────────────────────────


class TestFaithfulnessThresholds:
    """Test the three faithfulness threshold bands."""

    def test_score_above_90_no_warning(self) -> None:
        """Score >= 0.90: show as-is, no warning."""
        chunks = [
            _make_chunk("doc.md", "Section A"),
            _make_chunk("doc.md", "Section B"),
        ]
        # 10 findings, 9 grounded, 1 not -> 90%
        findings = [_make_finding(source_file="doc.md", section_title="Section A")] * 9
        findings.append(_make_finding(source_file="fake.md", section_title="Fake"))
        review = _make_review(findings)

        result = verify_citations(review, chunks, _default_config())

        assert result.faithfulness_score >= 0.90
        assert result.warning is None

    def test_score_between_70_and_90_warning(self) -> None:
        """Score 0.70-0.89: show with warning."""
        chunks = [_make_chunk("doc.md", "Section A")]
        # 4 findings: 3 grounded, 1 not -> 75%
        findings = [_make_finding(source_file="doc.md", section_title="Section A")] * 3
        findings.append(_make_finding(source_file="fake.md", section_title="Fake"))
        review = _make_review(findings)

        result = verify_citations(review, chunks, _default_config())

        assert 0.70 <= result.faithfulness_score < 0.90
        assert result.warning is not None
        assert "below threshold" in result.warning.lower()

    def test_score_below_70_critical_warning(self) -> None:
        """Score < 0.70: strip unverified claims with critical warning."""
        chunks = [_make_chunk("doc.md", "Section A")]
        # 3 findings: 1 grounded, 2 not -> ~33%
        findings = [
            _make_finding(source_file="doc.md", section_title="Section A"),
            _make_finding(source_file="fake1.md", section_title="Fake 1"),
            _make_finding(source_file="fake2.md", section_title="Fake 2"),
        ]
        review = _make_review(findings)

        result = verify_citations(review, chunks, _default_config())

        assert result.faithfulness_score < 0.70
        assert result.warning is not None
        assert "critically low" in result.warning.lower()


# ── Non-cited findings (dims 3-4) ──────────────────────────────


class TestNonCitedFindings:
    """Test that bug_detection and security findings are not citation-checked."""

    def test_bug_detection_not_checked(self) -> None:
        chunks: list[Chunk] = []  # No chunks needed
        findings = [
            _make_finding(
                dimension=Dimension.BUG_DETECTION,
                source_file=None,
                section_title=None,
            )
        ]
        review = _make_review(findings)

        result = verify_citations(review, chunks, _default_config())

        assert result.faithfulness_score == 1.0  # No cited findings to check
        assert result.total_cited == 0

    def test_security_not_checked(self) -> None:
        findings = [
            _make_finding(
                dimension=Dimension.SECURITY,
                source_file=None,
                section_title=None,
            )
        ]
        review = _make_review(findings)

        result = verify_citations(review, [], _default_config())

        assert result.faithfulness_score == 1.0
        assert result.total_cited == 0

    def test_mixed_cited_and_uncited(self) -> None:
        chunks = [_make_chunk("doc.md", "Section A")]
        findings = [
            _make_finding(
                dimension=Dimension.BUSINESS_REQUIREMENTS,
                source_file="doc.md",
                section_title="Section A",
            ),
            _make_finding(
                dimension=Dimension.BUG_DETECTION,
                source_file=None,
                section_title=None,
            ),
        ]
        review = _make_review(findings)

        result = verify_citations(review, chunks, _default_config())

        assert result.total_cited == 1  # Only the business_requirements finding
        assert result.grounded_count == 1
        assert result.faithfulness_score == 1.0


# ── Helper function tests ────────────────────────────────────────


class TestHelperFunctions:
    """Test internal helper functions."""

    def test_normalize(self) -> None:
        assert _normalize("Hello World") == "hello world"
        assert _normalize("  SPACES  ") == "spaces"
        assert _normalize(None) == ""
        assert _normalize("") == ""

    def test_build_citation_index(self) -> None:
        chunks = [
            _make_chunk("doc.md", "Section A"),
            _make_chunk("other.md", "Section B"),
        ]
        index = _build_citation_index(chunks)
        assert ("doc.md", "section a") in index
        assert ("other.md", "section b") in index
        assert len(index) == 2

    def test_is_cited_finding_business_requirements(self) -> None:
        finding = _make_finding(
            dimension=Dimension.BUSINESS_REQUIREMENTS,
            source_file="doc.md",
        )
        assert _is_cited_finding(finding) is True

    def test_is_cited_finding_coding_standards(self) -> None:
        finding = _make_finding(
            dimension=Dimension.CODING_STANDARDS,
            source_file="doc.md",
        )
        assert _is_cited_finding(finding) is True

    def test_is_cited_finding_bug_detection(self) -> None:
        finding = _make_finding(
            dimension=Dimension.BUG_DETECTION,
            source_file=None,
        )
        assert _is_cited_finding(finding) is False

    def test_is_cited_finding_no_source_file(self) -> None:
        finding = _make_finding(
            dimension=Dimension.BUSINESS_REQUIREMENTS,
            source_file=None,
        )
        assert _is_cited_finding(finding) is False

    def test_is_cited_finding_empty_source_file(self) -> None:
        finding = _make_finding(
            dimension=Dimension.BUSINESS_REQUIREMENTS,
            source_file="   ",
        )
        assert _is_cited_finding(finding) is False
