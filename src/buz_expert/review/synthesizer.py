"""Synthesizer -- merge, score, and rank review results from multiple domains.

For each CodeSegment reviewed across multiple domains:
  1. Deduplicate: same risk from two domains -> keep highest severity
  2. Weighted score: overall = sum(score * confidence) / sum(confidence)
  3. Rank all risks: critical > high > medium > low
  4. Generate summary: top concerns, overall alignment score, risks_by_severity
"""

from __future__ import annotations

import logging
from collections import defaultdict

from buz_expert.models import (
    DomainAssignment,
    DomainReviewResult,
    Finding,
    ReviewSummary,
    SegmentReview,
    Severity,
)

logger = logging.getLogger(__name__)

# Severity ordering for ranking (higher index = more severe)
_SEVERITY_ORDER: dict[Severity, int] = {
    Severity.LOW: 0,
    Severity.MEDIUM: 1,
    Severity.HIGH: 2,
    Severity.CRITICAL: 3,
}


def _severity_rank(severity: Severity) -> int:
    """Return numeric rank for a severity level (higher = more severe)."""
    return _SEVERITY_ORDER.get(severity, 1)


def _findings_are_duplicates(a: Finding, b: Finding) -> bool:
    """Determine whether two findings describe the same risk.

    Two findings are considered duplicates if they share the same
    dimension and have substantially similar descriptions. We use
    a simple heuristic: normalize and compare the first 80 characters
    of the description. This avoids expensive NLP but catches obvious
    duplicates from multi-domain reviews.
    """
    if a.dimension != b.dimension:
        return False

    # Normalize descriptions for comparison
    desc_a = a.description.strip().lower()[:80]
    desc_b = b.description.strip().lower()[:80]

    if desc_a == desc_b:
        return True

    # Check if one is a substring of the other (common with rephrased findings)
    if len(desc_a) > 20 and len(desc_b) > 20:
        shorter = desc_a if len(desc_a) <= len(desc_b) else desc_b
        longer = desc_b if len(desc_a) <= len(desc_b) else desc_a
        if shorter in longer:
            return True

    return False


def deduplicate_findings(
    domain_reviews: list[DomainReviewResult],
) -> list[DomainReviewResult]:
    """Deduplicate findings across domain reviews, keeping highest severity.

    When the same risk appears in reviews from two domains, the finding
    with the higher severity is kept and the duplicate is removed from
    the other domain's review.
    """
    if len(domain_reviews) <= 1:
        return domain_reviews

    # Collect all findings with their source domain index
    all_findings: list[tuple[int, int, Finding]] = []
    for domain_idx, review in enumerate(domain_reviews):
        for finding_idx, finding in enumerate(review.findings):
            all_findings.append((domain_idx, finding_idx, finding))

    # Track which findings to remove (domain_idx, finding_idx)
    to_remove: set[tuple[int, int]] = set()

    for i, (d_i, f_i, finding_a) in enumerate(all_findings):
        if (d_i, f_i) in to_remove:
            continue
        for j in range(i + 1, len(all_findings)):
            d_j, f_j, finding_b = all_findings[j]
            if (d_j, f_j) in to_remove:
                continue
            if d_i == d_j:
                # Same domain -- don't deduplicate within a single review
                continue
            if _findings_are_duplicates(finding_a, finding_b):
                # Keep the one with higher severity; remove the other
                if _severity_rank(finding_a.severity) >= _severity_rank(
                    finding_b.severity
                ):
                    to_remove.add((d_j, f_j))
                else:
                    to_remove.add((d_i, f_i))
                    break  # finding_a was removed, stop comparing it

    # Rebuild reviews without removed findings
    deduplicated: list[DomainReviewResult] = []
    for domain_idx, review in enumerate(domain_reviews):
        kept_findings = [
            f
            for finding_idx, f in enumerate(review.findings)
            if (domain_idx, finding_idx) not in to_remove
        ]
        deduplicated.append(review.model_copy(update={"findings": kept_findings}))

    removed_count = len(to_remove)
    if removed_count > 0:
        logger.info("Deduplicated %d duplicate finding(s) across domains", removed_count)

    return deduplicated


def compute_weighted_score(
    domain_reviews: list[DomainReviewResult],
    assignments: list[DomainAssignment],
) -> float:
    """Compute weighted overall score from domain alignment scores and confidences.

    Formula: overall = sum(score * confidence) / sum(confidence)

    If no assignments are provided or sum of confidences is zero,
    falls back to a simple average of alignment scores.
    """
    if not domain_reviews:
        return 0.0

    # Build a confidence map from assignments
    confidence_map: dict[str, float] = {
        a.domain_id: a.confidence for a in assignments
    }

    weighted_sum = 0.0
    confidence_sum = 0.0

    for review in domain_reviews:
        confidence = confidence_map.get(review.domain, 1.0)
        weighted_sum += review.alignment_score * confidence
        confidence_sum += confidence

    if confidence_sum == 0.0:
        return 0.0

    return weighted_sum / confidence_sum


def rank_findings(findings: list[Finding]) -> list[Finding]:
    """Sort findings by severity: critical > high > medium > low."""
    return sorted(findings, key=lambda f: _severity_rank(f.severity), reverse=True)


def synthesize_segment(
    domain_reviews: list[DomainReviewResult],
    assignments: list[DomainAssignment],
) -> tuple[list[DomainReviewResult], float]:
    """Synthesize reviews for a single segment: deduplicate, score, rank.

    Args:
        domain_reviews: Reviews from each domain for this segment.
        assignments: Domain assignments with confidence scores.

    Returns:
        Tuple of (deduplicated and ranked reviews, overall weighted score).
    """
    # Step 1: Deduplicate across domains
    deduped_reviews = deduplicate_findings(domain_reviews)

    # Step 2: Rank findings within each review
    ranked_reviews: list[DomainReviewResult] = []
    for review in deduped_reviews:
        ranked = rank_findings(review.findings)
        ranked_reviews.append(review.model_copy(update={"findings": ranked}))

    # Step 3: Compute weighted overall score
    overall_score = compute_weighted_score(ranked_reviews, assignments)

    return ranked_reviews, overall_score


def generate_summary(segment_reviews: list[SegmentReview]) -> ReviewSummary:
    """Generate a ReviewSummary across all segment reviews.

    Produces:
      - overall_alignment_score: average of all segment overall_scores
      - risks_by_severity: count of findings per severity level
      - top_concerns: the most severe findings (up to 5), described concisely
    """
    if not segment_reviews:
        return ReviewSummary()

    # Compute overall alignment as average of segment scores
    scores = [sr.overall_score for sr in segment_reviews]
    overall_alignment = sum(scores) / len(scores) if scores else 0.0

    # Count risks by severity across all segments and domains
    severity_counts: dict[str, int] = defaultdict(int)
    all_findings: list[Finding] = []

    for sr in segment_reviews:
        for dr in sr.domain_reviews:
            for finding in dr.findings:
                severity_counts[finding.severity.value] += 1
                all_findings.append(finding)

    # Ensure all severity levels are present in the output
    risks_by_severity: dict[str, int] = {
        Severity.CRITICAL.value: severity_counts.get(Severity.CRITICAL.value, 0),
        Severity.HIGH.value: severity_counts.get(Severity.HIGH.value, 0),
        Severity.MEDIUM.value: severity_counts.get(Severity.MEDIUM.value, 0),
        Severity.LOW.value: severity_counts.get(Severity.LOW.value, 0),
    }

    # Top concerns: rank all findings, take up to 5 most severe
    ranked = rank_findings(all_findings)
    top_concerns: list[str] = []
    for finding in ranked[:5]:
        concern = (
            f"{finding.description} ({finding.severity.value.upper()})"
        )
        top_concerns.append(concern)

    return ReviewSummary(
        overall_alignment_score=round(overall_alignment, 4),
        risks_by_severity=risks_by_severity,
        top_concerns=top_concerns,
    )
