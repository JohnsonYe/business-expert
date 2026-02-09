"""Tests for buz_expert.review.synthesizer -- Merge, score, and rank.

Covers:
  - Deduplication of similar findings
  - Weighted score computation
  - Severity ranking
  - Summary generation
"""

from __future__ import annotations

import pytest

from buz_expert.models import (
    CodeSegment,
    Dimension,
    DomainAssignment,
    DomainReviewResult,
    Finding,
    ReviewSummary,
    SegmentReview,
    SegmentType,
    Severity,
)
from buz_expert.review.synthesizer import (
    _findings_are_duplicates,
    _severity_rank,
    compute_weighted_score,
    deduplicate_findings,
    generate_summary,
    rank_findings,
    synthesize_segment,
)


# ── Helpers ──────────────────────────────────────────────────────


def _make_finding(
    description: str = "Some finding",
    dimension: Dimension = Dimension.BUG_DETECTION,
    severity: Severity = Severity.MEDIUM,
    source_file: str | None = None,
    section_title: str | None = None,
) -> Finding:
    return Finding(
        dimension=dimension,
        severity=severity,
        description=description,
        evidence="test evidence",
        source_file=source_file,
        section_title=section_title,
    )


def _make_review(
    domain: str,
    findings: list[Finding],
    alignment_score: float = 0.8,
) -> DomainReviewResult:
    return DomainReviewResult(
        domain=domain,
        model_used="mock",
        alignment_score=alignment_score,
        findings=findings,
    )


# ── Deduplication ────────────────────────────────────────────────


class TestDeduplication:
    """Test deduplication of similar findings across domain reviews."""

    def test_identical_findings_deduplicated(self) -> None:
        finding_a = _make_finding("Missing validation for item quantity", severity=Severity.HIGH)
        finding_b = _make_finding("Missing validation for item quantity", severity=Severity.MEDIUM)

        review_a = _make_review("orders", [finding_a])
        review_b = _make_review("inventory", [finding_b])

        result = deduplicate_findings([review_a, review_b])

        total_findings = sum(len(r.findings) for r in result)
        assert total_findings == 1  # Duplicate removed
        # The one with higher severity (HIGH) should be kept
        remaining = [f for r in result for f in r.findings]
        assert remaining[0].severity == Severity.HIGH

    def test_different_findings_not_deduplicated(self) -> None:
        finding_a = _make_finding("Missing validation")
        finding_b = _make_finding("SQL injection risk")

        review_a = _make_review("orders", [finding_a])
        review_b = _make_review("security", [finding_b])

        result = deduplicate_findings([review_a, review_b])

        total_findings = sum(len(r.findings) for r in result)
        assert total_findings == 2

    def test_same_domain_not_deduplicated(self) -> None:
        finding_a = _make_finding("Missing validation")
        finding_b = _make_finding("Missing validation")

        review = _make_review("orders", [finding_a, finding_b])

        result = deduplicate_findings([review])
        assert len(result[0].findings) == 2  # Both kept (same domain)

    def test_different_dimensions_not_duplicates(self) -> None:
        finding_a = _make_finding("Issue X", dimension=Dimension.BUG_DETECTION)
        finding_b = _make_finding("Issue X", dimension=Dimension.SECURITY)

        review_a = _make_review("orders", [finding_a])
        review_b = _make_review("security", [finding_b])

        result = deduplicate_findings([review_a, review_b])
        total_findings = sum(len(r.findings) for r in result)
        assert total_findings == 2  # Different dimensions, not duplicates

    def test_substring_match_detected_as_duplicate(self) -> None:
        # When one description is a substring of the other (both > 20 chars)
        finding_a = _make_finding(
            "Missing validation for item quantity in order processing",
            severity=Severity.HIGH,
        )
        finding_b = _make_finding(
            "Missing validation for item quantity in order processing and fulfillment",
            severity=Severity.MEDIUM,
        )

        review_a = _make_review("orders", [finding_a])
        review_b = _make_review("inventory", [finding_b])

        result = deduplicate_findings([review_a, review_b])
        total_findings = sum(len(r.findings) for r in result)
        assert total_findings == 1

    def test_single_review_returns_unchanged(self) -> None:
        finding = _make_finding("Solo finding")
        review = _make_review("orders", [finding])

        result = deduplicate_findings([review])
        assert len(result) == 1
        assert len(result[0].findings) == 1

    def test_empty_reviews_handled(self) -> None:
        result = deduplicate_findings([])
        assert result == []


# ── _findings_are_duplicates helper ──────────────────────────────


class TestFindingsAreDuplicates:
    """Test the duplicate detection heuristic."""

    def test_identical_descriptions(self) -> None:
        a = _make_finding("Exact same description here")
        b = _make_finding("Exact same description here")
        assert _findings_are_duplicates(a, b) is True

    def test_different_descriptions(self) -> None:
        a = _make_finding("Description A is quite different")
        b = _make_finding("Description B is entirely another thing")
        assert _findings_are_duplicates(a, b) is False

    def test_case_insensitive_comparison(self) -> None:
        a = _make_finding("Missing Input Validation")
        b = _make_finding("missing input validation")
        assert _findings_are_duplicates(a, b) is True

    def test_short_descriptions_not_substring_matched(self) -> None:
        a = _make_finding("Short desc", dimension=Dimension.BUG_DETECTION)
        b = _make_finding("Short desc extended", dimension=Dimension.BUG_DETECTION)
        # Both descriptions are <= 20 chars when truncated to 80
        # "short desc" (10 chars) is <= 20, so substring check is skipped
        # But first 80 chars comparison: "short desc" != "short desc extended"
        assert _findings_are_duplicates(a, b) is False


# ── Weighted score computation ──────────────────────────────────


class TestWeightedScore:
    """Test the weighted score computation formula."""

    def test_basic_weighted_score(self) -> None:
        reviews = [
            _make_review("orders", [], alignment_score=0.9),
            _make_review("security", [], alignment_score=0.6),
        ]
        assignments = [
            DomainAssignment(domain_id="orders", confidence=0.9, review_types=[]),
            DomainAssignment(domain_id="security", confidence=0.7, review_types=[]),
        ]

        score = compute_weighted_score(reviews, assignments)
        # (0.9*0.9 + 0.6*0.7) / (0.9 + 0.7) = (0.81 + 0.42) / 1.6 = 0.76875
        assert abs(score - 0.76875) < 0.001

    def test_empty_reviews_returns_zero(self) -> None:
        score = compute_weighted_score([], [])
        assert score == 0.0

    def test_missing_assignment_defaults_to_confidence_1(self) -> None:
        reviews = [_make_review("orders", [], alignment_score=0.8)]
        # No matching assignment -- confidence defaults to 1.0
        assignments: list[DomainAssignment] = []

        score = compute_weighted_score(reviews, assignments)
        assert abs(score - 0.8) < 0.001

    def test_equal_confidence_is_simple_average(self) -> None:
        reviews = [
            _make_review("a", [], alignment_score=0.8),
            _make_review("b", [], alignment_score=0.6),
        ]
        assignments = [
            DomainAssignment(domain_id="a", confidence=1.0, review_types=[]),
            DomainAssignment(domain_id="b", confidence=1.0, review_types=[]),
        ]

        score = compute_weighted_score(reviews, assignments)
        assert abs(score - 0.7) < 0.001


# ── Severity ranking ────────────────────────────────────────────


class TestSeverityRanking:
    """Test that findings are ranked by severity: critical > high > medium > low."""

    def test_ranking_order(self) -> None:
        findings = [
            _make_finding("Low", severity=Severity.LOW),
            _make_finding("Critical", severity=Severity.CRITICAL),
            _make_finding("Medium", severity=Severity.MEDIUM),
            _make_finding("High", severity=Severity.HIGH),
        ]

        ranked = rank_findings(findings)
        assert ranked[0].severity == Severity.CRITICAL
        assert ranked[1].severity == Severity.HIGH
        assert ranked[2].severity == Severity.MEDIUM
        assert ranked[3].severity == Severity.LOW

    def test_empty_list(self) -> None:
        assert rank_findings([]) == []

    def test_severity_rank_values(self) -> None:
        assert _severity_rank(Severity.CRITICAL) > _severity_rank(Severity.HIGH)
        assert _severity_rank(Severity.HIGH) > _severity_rank(Severity.MEDIUM)
        assert _severity_rank(Severity.MEDIUM) > _severity_rank(Severity.LOW)


# ── Summary generation ──────────────────────────────────────────


class TestSummaryGeneration:
    """Test generation of ReviewSummary from segment reviews."""

    def test_generates_summary(
        self,
        sample_code_segment: CodeSegment,
        sample_domain_reviews: list[DomainReviewResult],
    ) -> None:
        segment_review = SegmentReview(
            segment=sample_code_segment,
            domain_reviews=sample_domain_reviews,
            overall_score=0.8,
        )

        summary = generate_summary([segment_review])

        assert summary.overall_alignment_score == 0.8
        assert "critical" in summary.risks_by_severity
        assert "high" in summary.risks_by_severity
        assert "medium" in summary.risks_by_severity
        assert "low" in summary.risks_by_severity
        assert len(summary.top_concerns) > 0

    def test_empty_reviews_returns_default_summary(self) -> None:
        summary = generate_summary([])
        assert summary.overall_alignment_score == 0.0
        assert summary.risks_by_severity == {}
        assert summary.top_concerns == []

    def test_top_concerns_limited_to_5(self, sample_code_segment: CodeSegment) -> None:
        # Create 10 findings
        findings = [
            _make_finding(f"Finding {i}", severity=Severity.HIGH) for i in range(10)
        ]
        review = _make_review("test", findings)
        segment_review = SegmentReview(
            segment=sample_code_segment,
            domain_reviews=[review],
            overall_score=0.5,
        )

        summary = generate_summary([segment_review])
        assert len(summary.top_concerns) <= 5

    def test_top_concerns_include_severity_label(
        self,
        sample_code_segment: CodeSegment,
        sample_domain_reviews: list[DomainReviewResult],
    ) -> None:
        segment_review = SegmentReview(
            segment=sample_code_segment,
            domain_reviews=sample_domain_reviews,
            overall_score=0.8,
        )

        summary = generate_summary([segment_review])
        # Each concern should include severity in parens
        for concern in summary.top_concerns:
            assert "(" in concern and ")" in concern

    def test_risks_by_severity_counts(self, sample_code_segment: CodeSegment) -> None:
        findings = [
            _make_finding("A", severity=Severity.CRITICAL),
            _make_finding("B", severity=Severity.CRITICAL),
            _make_finding("C", severity=Severity.HIGH),
        ]
        review = _make_review("test", findings)
        segment_review = SegmentReview(
            segment=sample_code_segment,
            domain_reviews=[review],
            overall_score=0.5,
        )

        summary = generate_summary([segment_review])
        assert summary.risks_by_severity["critical"] == 2
        assert summary.risks_by_severity["high"] == 1
        assert summary.risks_by_severity["medium"] == 0
        assert summary.risks_by_severity["low"] == 0


# ── synthesize_segment ──────────────────────────────────────────


class TestSynthesizeSegment:
    """Test the full synthesize_segment function."""

    def test_returns_deduplicated_reviews_and_score(self) -> None:
        finding = _make_finding("Issue", severity=Severity.HIGH)
        reviews = [
            _make_review("orders", [finding], alignment_score=0.8),
            _make_review("inventory", [finding], alignment_score=0.7),
        ]
        assignments = [
            DomainAssignment(domain_id="orders", confidence=0.9, review_types=[]),
            DomainAssignment(domain_id="inventory", confidence=0.8, review_types=[]),
        ]

        deduped_reviews, score = synthesize_segment(reviews, assignments)

        # Findings should be deduplicated
        total = sum(len(r.findings) for r in deduped_reviews)
        assert total == 1  # Duplicate removed
        assert score > 0.0
