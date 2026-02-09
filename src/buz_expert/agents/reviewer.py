"""4-Dimension Review Agent — performs comprehensive code review using LLM."""

from __future__ import annotations

import json
import logging
from typing import Any

from buz_expert.agents.llm_provider import LLMProvider, LLMResponse
from buz_expert.models import (
    Chunk,
    CodeSegment,
    Dimension,
    DocumentReference,
    DomainReviewResult,
    Finding,
    Severity,
)

logger = logging.getLogger(__name__)

# ── Prompt Template ──────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a senior code reviewer performing a comprehensive 4-dimension review.

BUSINESS CONTEXT (from company documents):
{business_context}

REVIEW THIS CODE across four dimensions:

1. BUSINESS REQUIREMENTS (GROUNDED — cite documents only)
   - Does the code meet requirements from the business context above?
   - Does it correctly integrate with systems mentioned in the context?
   - ONLY reference requirements that appear in the BUSINESS CONTEXT.
     Do NOT invent or assume requirements.

2. CODING STANDARDS (GROUNDED — cite documents only)
   - Does the code follow coding standards from the context?
   - If no coding standards in context, skip this section.

3. BUG DETECTION (YOUR EXPERTISE — no context needed)
   - Logic errors, edge cases, race conditions
   - Could this code fail in production?

4. SECURITY (YOUR EXPERTISE — no context needed)
   - Injection risks, auth bypasses, data exposure
   - Security best practices violations

RULES:
- Every finding must include: severity (critical/high/medium/low), \
description, and evidence (code line OR document reference).
- For dimensions 1-2: EVERY claim MUST cite a specific document \
(source_file and section_title).
- For dimensions 3-4: Use your general expertise. No citation needed.
- If no business context was provided, skip dimensions 1-2 entirely.

Respond ONLY with valid JSON matching this exact structure:
{{
  "alignment_score": <float 0.0-1.0>,
  "findings": [
    {{
      "dimension": "<business_requirements|coding_standards|bug_detection|security>",
      "severity": "<critical|high|medium|low>",
      "description": "<what the issue or observation is>",
      "evidence": "<code line or document reference>",
      "suggestion": "<how to fix or improve>",
      "source_file": "<filename.md or null for dims 3-4>",
      "section_title": "<section heading or null for dims 3-4>"
    }}
  ],
  "referenced_documents": [
    {{
      "source_file": "<filename.md>",
      "section_title": "<section heading>",
      "domain": "<domain_id>"
    }}
  ]
}}
"""

SYSTEM_PROMPT_NO_CONTEXT = """\
You are a senior code reviewer. No business documentation was provided, \
so you will only review for bugs and security issues.

REVIEW THIS CODE across two dimensions:

1. BUG DETECTION (YOUR EXPERTISE)
   - Logic errors, edge cases, race conditions
   - Could this code fail in production?

2. SECURITY (YOUR EXPERTISE)
   - Injection risks, auth bypasses, data exposure
   - Security best practices violations

RULES:
- Every finding must include: severity (critical/high/medium/low), \
description, and evidence (code line reference).
- Do NOT reference any business documents.

Respond ONLY with valid JSON matching this exact structure:
{{
  "alignment_score": 0.0,
  "findings": [
    {{
      "dimension": "<bug_detection|security>",
      "severity": "<critical|high|medium|low>",
      "description": "<what the issue is>",
      "evidence": "<code line reference>",
      "suggestion": "<how to fix>",
      "source_file": null,
      "section_title": null
    }}
  ],
  "referenced_documents": []
}}
"""


def _format_business_context(chunks: list[Chunk], domain: str) -> str:
    """Format retrieved chunks into the business context block for the prompt."""
    if not chunks:
        return "(No business context provided)"

    sections: list[str] = []
    for chunk in chunks:
        sections.append(
            f"---\n"
            f"Source: {chunk.source_file} > {chunk.section_title}\n"
            f"Domain: {chunk.domain}\n"
            f"{chunk.content}\n"
            f"---"
        )
    return "\n".join(sections)


def _format_code_block(segment: CodeSegment) -> str:
    """Format the code segment into the user message for the prompt."""
    lines: list[str] = [
        f"File: {segment.file_path}",
        f"{segment.segment_type.value}: {segment.name} "
        f"[lines {segment.start_line}-{segment.end_line}]",
    ]
    if segment.is_new:
        lines.append("(NEW CODE)")
    if segment.is_modified:
        lines.append("(MODIFIED CODE)")
    lines.append("")
    lines.append(f"```python\n{segment.source_code}\n```")
    return "\n".join(lines)


def _parse_severity(raw: str) -> Severity:
    """Parse a severity string, defaulting to MEDIUM on unrecognized values."""
    try:
        return Severity(raw.lower().strip())
    except ValueError:
        logger.warning("Unrecognized severity '%s', defaulting to medium", raw)
        return Severity.MEDIUM


def _parse_dimension(raw: str) -> Dimension:
    """Parse a dimension string, defaulting to BUG_DETECTION on unrecognized values."""
    try:
        return Dimension(raw.lower().strip())
    except ValueError:
        logger.warning("Unrecognized dimension '%s', defaulting to bug_detection", raw)
        return Dimension.BUG_DETECTION


def _parse_review_response(
    raw_json: dict[str, Any], domain: str, model: str
) -> DomainReviewResult:
    """Parse the JSON response from the LLM into a DomainReviewResult."""
    findings: list[Finding] = []
    for item in raw_json.get("findings", []):
        dimension = _parse_dimension(item.get("dimension", "bug_detection"))
        is_grounded = dimension in (
            Dimension.BUSINESS_REQUIREMENTS,
            Dimension.CODING_STANDARDS,
        )
        findings.append(
            Finding(
                dimension=dimension,
                severity=_parse_severity(item.get("severity", "medium")),
                description=item.get("description", ""),
                evidence=item.get("evidence", ""),
                suggestion=item.get("suggestion", ""),
                source_file=item.get("source_file"),
                section_title=item.get("section_title"),
                is_grounded=is_grounded,
            )
        )

    referenced_docs: list[DocumentReference] = []
    for ref in raw_json.get("referenced_documents", []):
        referenced_docs.append(
            DocumentReference(
                source_file=ref.get("source_file", ""),
                section_title=ref.get("section_title", ""),
                domain=ref.get("domain", domain),
            )
        )

    alignment_score = float(raw_json.get("alignment_score", 0.0))
    # Clamp to [0.0, 1.0]
    alignment_score = max(0.0, min(1.0, alignment_score))

    return DomainReviewResult(
        domain=domain,
        model_used=model,
        alignment_score=alignment_score,
        findings=findings,
        referenced_documents=referenced_docs,
    )


class ReviewAgent:
    """Performs 4-dimension code review using an LLM provider.

    Dimensions:
        1. Business Requirements (grounded -- cites documents only)
        2. Coding Standards (grounded -- cites documents only)
        3. Bug Detection (LLM expertise -- no context needed)
        4. Security (LLM expertise -- no context needed)

    If no business context is provided, dimensions 1-2 are skipped.
    """

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    def review(
        self,
        segment: CodeSegment,
        context_chunks: list[Chunk],
        domain: str,
    ) -> DomainReviewResult:
        """Run a synchronous 4-dimension review for a code segment."""
        has_context = len(context_chunks) > 0
        system = self._build_system_prompt(context_chunks, domain, has_context)
        user_message = _format_code_block(segment)

        logger.info(
            "Reviewing %s::%s for domain '%s' (context chunks: %d)",
            segment.file_path,
            segment.name,
            domain,
            len(context_chunks),
        )

        response: LLMResponse = self._llm.chat(
            messages=[{"role": "user", "content": user_message}],
            system=system,
            response_format="json",
        )

        return self._handle_response(response, domain)

    async def areview(
        self,
        segment: CodeSegment,
        context_chunks: list[Chunk],
        domain: str,
    ) -> DomainReviewResult:
        """Run an async 4-dimension review for a code segment."""
        has_context = len(context_chunks) > 0
        system = self._build_system_prompt(context_chunks, domain, has_context)
        user_message = _format_code_block(segment)

        logger.info(
            "Reviewing (async) %s::%s for domain '%s' (context chunks: %d)",
            segment.file_path,
            segment.name,
            domain,
            len(context_chunks),
        )

        response: LLMResponse = await self._llm.achat(
            messages=[{"role": "user", "content": user_message}],
            system=system,
            response_format="json",
        )

        return self._handle_response(response, domain)

    @property
    def llm(self) -> LLMProvider:
        """Expose the underlying LLM provider for cost tracking."""
        return self._llm

    # ── Private Helpers ──────────────────────────────────────────

    def _build_system_prompt(
        self, context_chunks: list[Chunk], domain: str, has_context: bool
    ) -> str:
        """Build the system prompt with or without business context."""
        if not has_context:
            return SYSTEM_PROMPT_NO_CONTEXT

        business_context = _format_business_context(context_chunks, domain)
        return SYSTEM_PROMPT.format(business_context=business_context)

    def _handle_response(
        self, response: LLMResponse, domain: str
    ) -> DomainReviewResult:
        """Parse LLM response JSON into a DomainReviewResult."""
        try:
            raw_json = response.parse_json()
        except (json.JSONDecodeError, ValueError) as exc:
            logger.error(
                "Failed to parse review JSON from LLM (domain=%s): %s\nRaw: %s",
                domain,
                exc,
                response.content[:500],
            )
            # Return empty result rather than crashing the pipeline
            return DomainReviewResult(
                domain=domain,
                model_used=response.model or self._llm.model_id,
                alignment_score=0.0,
                findings=[],
                referenced_documents=[],
            )

        result = _parse_review_response(
            raw_json, domain, response.model or self._llm.model_id
        )

        logger.info(
            "Review complete for domain '%s': score=%.2f, findings=%d",
            domain,
            result.alignment_score,
            len(result.findings),
        )
        return result
