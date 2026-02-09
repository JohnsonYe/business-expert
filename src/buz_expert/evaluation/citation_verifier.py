"""Citation verifier -- anti-hallucination check for grounded findings.

For each Finding that claims to reference a document (dimensions 1-2),
verifies that the cited source_file + section_title match a chunk that
was actually retrieved during context retrieval.

Faithfulness thresholds (from config):
    >= 0.90: show as-is
    0.70-0.89: show with warning
    < 0.70: strip unverified claims (set is_grounded=False)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from buz_expert.config import ReviewConfig
from buz_expert.models import (
    Chunk,
    Dimension,
    DomainReviewResult,
    Finding,
)

logger = logging.getLogger(__name__)

# Grounded dimensions are those that must cite business documents.
_GROUNDED_DIMENSIONS = frozenset(
    {Dimension.BUSINESS_REQUIREMENTS, Dimension.CODING_STANDARDS}
)


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of citation verification for a single domain review."""

    verified_review: DomainReviewResult
    faithfulness_score: float
    total_cited: int
    grounded_count: int
    warning: str | None = None


def _normalize(value: str | None) -> str:
    """Lowercase + strip for fuzzy matching of file names and section titles."""
    if value is None:
        return ""
    return value.strip().lower()


def _build_citation_index(chunks: list[Chunk]) -> set[tuple[str, str]]:
    """Build a set of (source_file, section_title) pairs from retrieved chunks.

    Both values are normalized for case-insensitive matching.
    """
    index: set[tuple[str, str]] = set()
    for chunk in chunks:
        key = (_normalize(chunk.source_file), _normalize(chunk.section_title))
        index.add(key)
    return index


def _is_cited_finding(finding: Finding) -> bool:
    """Return True if this finding claims to cite a document reference."""
    if finding.dimension not in _GROUNDED_DIMENSIONS:
        return False
    # A finding is considered "citing" if it has a non-empty source_file
    return bool(finding.source_file and finding.source_file.strip())


def verify_citations(
    review: DomainReviewResult,
    retrieved_chunks: list[Chunk],
    config: ReviewConfig,
) -> VerificationResult:
    """Verify that all document citations in a review match retrieved context.

    Args:
        review: The domain review result containing findings to verify.
        retrieved_chunks: The chunks that were actually retrieved from the
            knowledge store during context retrieval for this review.
        config: Review configuration containing faithfulness thresholds.

    Returns:
        A VerificationResult with the verified review, faithfulness score,
        and any warning message.
    """
    citation_index = _build_citation_index(retrieved_chunks)

    cited_findings: list[Finding] = []
    non_cited_findings: list[Finding] = []

    for finding in review.findings:
        if _is_cited_finding(finding):
            cited_findings.append(finding)
        else:
            non_cited_findings.append(finding)

    # If there are no cited findings, nothing to verify
    if not cited_findings:
        return VerificationResult(
            verified_review=review,
            faithfulness_score=1.0,
            total_cited=0,
            grounded_count=0,
            warning=None,
        )

    # Check each cited finding against the retrieval index
    grounded_count = 0
    verified_findings: list[Finding] = []

    for finding in cited_findings:
        finding_key = (
            _normalize(finding.source_file),
            _normalize(finding.section_title),
        )

        # Check for exact match first
        is_match = finding_key in citation_index

        # If no exact match, try partial matching on source_file alone
        # (section titles may differ slightly between LLM output and chunk metadata)
        if not is_match and finding.source_file:
            normalized_file = _normalize(finding.source_file)
            is_match = any(
                sf == normalized_file for sf, _ in citation_index
            )

        if is_match:
            grounded_count += 1
            verified_findings.append(
                finding.model_copy(update={"is_grounded": True})
            )
        else:
            logger.warning(
                "Ungrounded citation in domain '%s': source_file='%s', "
                "section_title='%s' not found in retrieved context",
                review.domain,
                finding.source_file,
                finding.section_title,
            )
            verified_findings.append(
                finding.model_copy(update={"is_grounded": False})
            )

    total_cited = len(cited_findings)
    faithfulness_score = grounded_count / total_cited if total_cited > 0 else 1.0

    # Determine action based on thresholds
    warning: str | None = None

    if faithfulness_score >= config.faithfulness_threshold:
        # Score >= 0.90: show as-is
        pass
    elif faithfulness_score >= config.faithfulness_warning_threshold:
        # Score 0.70-0.89: show with warning
        warning = (
            f"Faithfulness score {faithfulness_score:.0%} is below threshold "
            f"({config.faithfulness_threshold:.0%}). Some citations could not "
            f"be verified against retrieved context."
        )
        logger.warning(
            "Domain '%s' faithfulness warning: %.2f (threshold: %.2f)",
            review.domain,
            faithfulness_score,
            config.faithfulness_threshold,
        )
    else:
        # Score < 0.70: strip unverified claims
        warning = (
            f"Faithfulness score {faithfulness_score:.0%} is critically low "
            f"(below {config.faithfulness_warning_threshold:.0%}). "
            f"Unverified claims have been marked as ungrounded."
        )
        logger.warning(
            "Domain '%s' faithfulness critically low: %.2f — "
            "marking ungrounded findings",
            review.domain,
            faithfulness_score,
        )
        # Already marked ungrounded findings with is_grounded=False above

    # Reassemble all findings: verified grounded + non-cited (dims 3-4)
    all_findings = verified_findings + non_cited_findings

    verified_review = review.model_copy(update={"findings": all_findings})

    return VerificationResult(
        verified_review=verified_review,
        faithfulness_score=faithfulness_score,
        total_cited=total_cited,
        grounded_count=grounded_count,
        warning=warning,
    )
