"""Tests for buz_expert.agents.reviewer -- 4-dimension review agent.

Covers:
  - Review with business context (all 4 dimensions)
  - Review without context (only bugs + security)
  - JSON parsing of findings
  - Error handling for malformed LLM responses
"""

from __future__ import annotations

import json

import pytest

from buz_expert.agents.reviewer import (
    ReviewAgent,
    _format_business_context,
    _format_code_block,
    _parse_dimension,
    _parse_review_response,
    _parse_severity,
)
from buz_expert.models import (
    Chunk,
    CodeSegment,
    Dimension,
    DocType,
    Severity,
)

from conftest import MockLLMProvider


# ── Review with business context ────────────────────────────────


class TestReviewWithContext:
    """Test reviews that include business context (all 4 dimensions)."""

    def test_review_with_context_returns_findings(
        self,
        mock_llm: MockLLMProvider,
        sample_code_segment: CodeSegment,
        sample_chunks: list[Chunk],
    ) -> None:
        mock_llm.set_response(
            json.dumps({
                "alignment_score": 0.85,
                "findings": [
                    {
                        "dimension": "business_requirements",
                        "severity": "high",
                        "description": "Missing quantity validation",
                        "evidence": "No check for quantity > 0",
                        "suggestion": "Add validation",
                        "source_file": "knowledge_base/order-processing.md",
                        "section_title": "Order Processing",
                    },
                    {
                        "dimension": "bug_detection",
                        "severity": "medium",
                        "description": "Possible KeyError",
                        "evidence": "item['price']",
                        "suggestion": "Use .get()",
                        "source_file": None,
                        "section_title": None,
                    },
                ],
                "referenced_documents": [
                    {
                        "source_file": "knowledge_base/order-processing.md",
                        "section_title": "Order Processing",
                        "domain": "order-management",
                    }
                ],
            })
        )

        agent = ReviewAgent(llm=mock_llm)
        result = agent.review(
            segment=sample_code_segment,
            context_chunks=sample_chunks,
            domain="order-management",
        )

        assert result.domain == "order-management"
        assert result.alignment_score == 0.85
        assert len(result.findings) == 2
        assert result.findings[0].dimension == Dimension.BUSINESS_REQUIREMENTS
        assert result.findings[1].dimension == Dimension.BUG_DETECTION
        assert len(result.referenced_documents) == 1

    def test_system_prompt_includes_business_context(
        self,
        mock_llm: MockLLMProvider,
        sample_code_segment: CodeSegment,
        sample_chunks: list[Chunk],
    ) -> None:
        mock_llm.set_response(
            json.dumps({
                "alignment_score": 0.5,
                "findings": [],
                "referenced_documents": [],
            })
        )

        agent = ReviewAgent(llm=mock_llm)
        agent.review(
            segment=sample_code_segment,
            context_chunks=sample_chunks,
            domain="order-management",
        )

        assert len(mock_llm.calls) == 1
        system = mock_llm.calls[0]["system"]
        assert "BUSINESS CONTEXT" in system
        assert "order-processing.md" in system


# ── Review without context ──────────────────────────────────────


class TestReviewWithoutContext:
    """Test reviews without business context (only bugs + security)."""

    def test_review_without_context(
        self,
        mock_llm: MockLLMProvider,
        sample_code_segment: CodeSegment,
    ) -> None:
        mock_llm.set_response(
            json.dumps({
                "alignment_score": 0.0,
                "findings": [
                    {
                        "dimension": "bug_detection",
                        "severity": "medium",
                        "description": "Possible KeyError",
                        "evidence": "item['price']",
                        "suggestion": "Use .get()",
                        "source_file": None,
                        "section_title": None,
                    },
                    {
                        "dimension": "security",
                        "severity": "low",
                        "description": "No input sanitization",
                        "evidence": "order_id used directly",
                        "suggestion": "Validate format",
                        "source_file": None,
                        "section_title": None,
                    },
                ],
                "referenced_documents": [],
            })
        )

        agent = ReviewAgent(llm=mock_llm)
        result = agent.review(
            segment=sample_code_segment,
            context_chunks=[],  # No context
            domain="general",
        )

        assert result.alignment_score == 0.0
        assert len(result.findings) == 2
        dims = {f.dimension for f in result.findings}
        assert Dimension.BUG_DETECTION in dims
        assert Dimension.SECURITY in dims

    def test_no_context_uses_simplified_system_prompt(
        self,
        mock_llm: MockLLMProvider,
        sample_code_segment: CodeSegment,
    ) -> None:
        mock_llm.set_response(
            json.dumps({
                "alignment_score": 0.0,
                "findings": [],
                "referenced_documents": [],
            })
        )

        agent = ReviewAgent(llm=mock_llm)
        agent.review(
            segment=sample_code_segment,
            context_chunks=[],
            domain="general",
        )

        system = mock_llm.calls[0]["system"]
        assert "No business documentation was provided" in system
        assert "BUSINESS CONTEXT" not in system


# ── JSON parsing ─────────────────────────────────────────────────


class TestJSONParsing:
    """Test parsing of LLM JSON responses into domain review results."""

    def test_parse_review_response_all_fields(self) -> None:
        raw = {
            "alignment_score": 0.75,
            "findings": [
                {
                    "dimension": "business_requirements",
                    "severity": "critical",
                    "description": "Missing validation",
                    "evidence": "line 5",
                    "suggestion": "Add check",
                    "source_file": "doc.md",
                    "section_title": "Rules",
                }
            ],
            "referenced_documents": [
                {
                    "source_file": "doc.md",
                    "section_title": "Rules",
                    "domain": "orders",
                }
            ],
        }

        result = _parse_review_response(raw, domain="orders", model="mock")

        assert result.alignment_score == 0.75
        assert len(result.findings) == 1
        assert result.findings[0].dimension == Dimension.BUSINESS_REQUIREMENTS
        assert result.findings[0].severity == Severity.CRITICAL
        assert result.findings[0].is_grounded is True
        assert len(result.referenced_documents) == 1

    def test_parse_review_response_bug_detection_not_grounded(self) -> None:
        raw = {
            "alignment_score": 0.5,
            "findings": [
                {
                    "dimension": "bug_detection",
                    "severity": "medium",
                    "description": "Bug",
                    "evidence": "code",
                }
            ],
            "referenced_documents": [],
        }

        result = _parse_review_response(raw, domain="general", model="mock")
        assert result.findings[0].is_grounded is False

    def test_alignment_score_clamped(self) -> None:
        raw = {"alignment_score": 1.5, "findings": [], "referenced_documents": []}
        result = _parse_review_response(raw, domain="test", model="mock")
        assert result.alignment_score == 1.0

        raw2 = {"alignment_score": -0.5, "findings": [], "referenced_documents": []}
        result2 = _parse_review_response(raw2, domain="test", model="mock")
        assert result2.alignment_score == 0.0

    def test_malformed_json_returns_empty_result(
        self,
        mock_llm: MockLLMProvider,
        sample_code_segment: CodeSegment,
    ) -> None:
        mock_llm.set_response("This is not valid JSON at all!")

        agent = ReviewAgent(llm=mock_llm)
        result = agent.review(
            segment=sample_code_segment,
            context_chunks=[],
            domain="test",
        )

        assert result.alignment_score == 0.0
        assert result.findings == []
        assert result.domain == "test"


# ── Severity and dimension parsing helpers ───────────────────────


class TestEnumParsing:
    """Test severity and dimension parsing with fallbacks."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("critical", Severity.CRITICAL),
            ("HIGH", Severity.HIGH),
            ("  medium  ", Severity.MEDIUM),
            ("low", Severity.LOW),
            ("unknown-severity", Severity.MEDIUM),  # default
        ],
    )
    def test_parse_severity(self, raw: str, expected: Severity) -> None:
        assert _parse_severity(raw) == expected

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("business_requirements", Dimension.BUSINESS_REQUIREMENTS),
            ("coding_standards", Dimension.CODING_STANDARDS),
            ("bug_detection", Dimension.BUG_DETECTION),
            ("security", Dimension.SECURITY),
            ("unknown-dimension", Dimension.BUG_DETECTION),  # default
        ],
    )
    def test_parse_dimension(self, raw: str, expected: Dimension) -> None:
        assert _parse_dimension(raw) == expected


# ── Formatting helpers ───────────────────────────────────────────


class TestFormattingHelpers:
    """Test prompt formatting helper functions."""

    def test_format_business_context_with_chunks(self, sample_chunks: list[Chunk]) -> None:
        context = _format_business_context(sample_chunks, "order-management")
        assert "order-processing.md" in context
        assert "Order Processing" in context
        assert "returns-policy.md" in context

    def test_format_business_context_empty(self) -> None:
        context = _format_business_context([], "any-domain")
        assert "No business context" in context

    def test_format_code_block(self, sample_code_segment: CodeSegment) -> None:
        block = _format_code_block(sample_code_segment)
        assert "processor.py" in block
        assert "process_order" in block
        assert "MODIFIED" in block
