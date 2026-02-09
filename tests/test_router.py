"""Tests for buz_expert.agents.router -- Domain router (uses LLM).

Covers:
  - Routing with mocked LLM returning domain assignments
  - Confidence thresholds (>= 0.7 accepted, < 0.7 fallback)
  - review_type assignment logic
  - Signal extraction
  - Empty registry handling
"""

from __future__ import annotations

import json

import pytest

from buz_expert.agents.router import (
    DomainRouter,
    _build_assignment,
    _extract_json_array,
    _extract_signals,
    _has_coding_standards_domain,
    _parse_classification_response,
)
from buz_expert.agents.llm_provider import LLMResponse
from buz_expert.models import (
    AgentRegistration,
    AgentStatus,
    CodeSegment,
    SegmentType,
)

from conftest import MockAgentRegistry, MockLLMProvider


# ── Helpers ──────────────────────────────────────────────────────


def _setup_router_with_domains(
    mock_llm: MockLLMProvider,
    mock_registry: MockAgentRegistry,
    domains: list[dict],
) -> DomainRouter:
    """Register domains and create a router."""
    for d in domains:
        mock_registry.register(
            AgentRegistration(
                domain_id=d["domain_id"],
                display_name=d.get("display_name", d["domain_id"]),
                description=d.get("description", ""),
                key_topics=d.get("key_topics", []),
                status=AgentStatus.ACTIVE,
            )
        )
    return DomainRouter(llm=mock_llm, registry=mock_registry)


# ── Routing with mocked LLM ────────────────────────────────────


class TestRouting:
    """Test routing code segments to domains using mocked LLM responses."""

    def test_high_confidence_assignment_accepted(
        self,
        mock_llm: MockLLMProvider,
        mock_registry: MockAgentRegistry,
        sample_code_segment: CodeSegment,
    ) -> None:
        router = _setup_router_with_domains(
            mock_llm,
            mock_registry,
            [{"domain_id": "order-management", "display_name": "Order Management"}],
        )
        mock_llm.set_response(
            json.dumps([
                {"domain_id": "order-management", "confidence": 0.9, "reasoning": "Matches orders"}
            ])
        )

        result = router.route(sample_code_segment)

        assert len(result.assignments) == 1
        assert result.assignments[0].domain_id == "order-management"
        assert result.assignments[0].confidence == 0.9

    def test_multiple_domains_accepted(
        self,
        mock_llm: MockLLMProvider,
        mock_registry: MockAgentRegistry,
        sample_code_segment: CodeSegment,
    ) -> None:
        router = _setup_router_with_domains(
            mock_llm,
            mock_registry,
            [
                {"domain_id": "order-management"},
                {"domain_id": "payment-processing"},
            ],
        )
        mock_llm.set_response(
            json.dumps([
                {"domain_id": "order-management", "confidence": 0.85, "reasoning": "Orders"},
                {"domain_id": "payment-processing", "confidence": 0.75, "reasoning": "Payments"},
            ])
        )

        result = router.route(sample_code_segment)
        domain_ids = {a.domain_id for a in result.assignments}
        assert "order-management" in domain_ids
        assert "payment-processing" in domain_ids

    def test_empty_registry_returns_no_assignments(
        self,
        mock_llm: MockLLMProvider,
        mock_registry: MockAgentRegistry,
        sample_code_segment: CodeSegment,
    ) -> None:
        router = DomainRouter(llm=mock_llm, registry=mock_registry)
        result = router.route(sample_code_segment)
        assert result.assignments == []
        # LLM should not be called when registry is empty
        assert len(mock_llm.calls) == 0


# ── Confidence thresholds ────────────────────────────────────────


class TestConfidenceThresholds:
    """Test that the 0.7 confidence threshold drives accept/fallback behavior."""

    def test_below_threshold_triggers_fallback(
        self,
        mock_llm: MockLLMProvider,
        mock_registry: MockAgentRegistry,
        sample_code_segment: CodeSegment,
    ) -> None:
        router = _setup_router_with_domains(
            mock_llm,
            mock_registry,
            [{"domain_id": "order-management"}],
        )

        # First call returns low confidence; second call (fallback) returns high confidence
        responses = [
            json.dumps([{"domain_id": "order-management", "confidence": 0.5, "reasoning": "Maybe"}]),
            json.dumps([{"domain_id": "order-management", "confidence": 0.8, "reasoning": "Yes"}]),
        ]
        call_count = [0]
        original_chat = mock_llm.chat

        def side_effect_chat(messages, system="", response_format=None):
            idx = min(call_count[0], len(responses) - 1)
            mock_llm.set_response(responses[idx])
            call_count[0] += 1
            return original_chat(messages, system, response_format)

        mock_llm.chat = side_effect_chat

        result = router.route(sample_code_segment)

        # Should have made 2 LLM calls (initial + fallback)
        assert call_count[0] == 2

    def test_exactly_0_7_accepted(
        self,
        mock_llm: MockLLMProvider,
        mock_registry: MockAgentRegistry,
        sample_code_segment: CodeSegment,
    ) -> None:
        router = _setup_router_with_domains(
            mock_llm,
            mock_registry,
            [{"domain_id": "order-management"}],
        )
        mock_llm.set_response(
            json.dumps([{"domain_id": "order-management", "confidence": 0.7, "reasoning": "Borderline"}])
        )

        result = router.route(sample_code_segment)
        assert len(result.assignments) == 1
        assert result.assignments[0].confidence == 0.7


# ── Review type assignment ──────────────────────────────────────


class TestReviewTypeAssignment:
    """Test that review_types are correctly assigned based on domain type."""

    def test_business_domain_gets_all_review_types(self) -> None:
        raw = {"domain_id": "order-management", "confidence": 0.9}
        assignment = _build_assignment(raw, has_coding_standards=True)

        assert "business_requirements" in assignment.review_types
        assert "coding_standards" in assignment.review_types
        assert "bug_detection" in assignment.review_types
        assert "security" in assignment.review_types

    def test_coding_standards_domain_skips_business_requirements(self) -> None:
        raw = {"domain_id": "coding-standards", "confidence": 0.9}
        assignment = _build_assignment(raw, has_coding_standards=True)

        assert "business_requirements" not in assignment.review_types
        assert "coding_standards" in assignment.review_types
        assert "bug_detection" in assignment.review_types
        assert "security" in assignment.review_types

    def test_no_coding_standards_domain(self) -> None:
        raw = {"domain_id": "order-management", "confidence": 0.9}
        assignment = _build_assignment(raw, has_coding_standards=False)

        assert "business_requirements" in assignment.review_types
        assert "coding_standards" not in assignment.review_types
        assert "bug_detection" in assignment.review_types
        assert "security" in assignment.review_types

    def test_has_coding_standards_domain_detection(self) -> None:
        agents = [
            AgentRegistration(domain_id="order-management", display_name="Orders"),
        ]
        assert _has_coding_standards_domain(agents) is False

        agents_with_standards = agents + [
            AgentRegistration(domain_id="coding-standards", display_name="Standards"),
        ]
        assert _has_coding_standards_domain(agents_with_standards) is True

    def test_style_guide_counts_as_coding_standards(self) -> None:
        agents = [
            AgentRegistration(domain_id="style-guide", display_name="Style Guide"),
        ]
        assert _has_coding_standards_domain(agents) is True


# ── Signal extraction ────────────────────────────────────────────


class TestSignalExtraction:
    """Test code signal extraction from CodeSegments."""

    def test_extracts_name_and_type(self, sample_code_segment: CodeSegment) -> None:
        signals = _extract_signals(sample_code_segment)
        assert signals["name"] == "process_order"
        assert signals["segment_type"] == "function"

    def test_extracts_file_path(self, sample_code_segment: CodeSegment) -> None:
        signals = _extract_signals(sample_code_segment)
        assert signals["file_path"] == "src/orders/processor.py"

    def test_extracts_path_parts(self, sample_code_segment: CodeSegment) -> None:
        signals = _extract_signals(sample_code_segment)
        assert "src" in signals["path_parts"]
        assert "orders" in signals["path_parts"]

    def test_extracts_docstring(self) -> None:
        segment = CodeSegment(
            file_path="test.py",
            segment_type=SegmentType.FUNCTION,
            name="func_with_doc",
            source_code='def func_with_doc():\n    """This is the docstring."""\n    pass\n    pass\n',
            start_line=1,
            end_line=4,
        )
        signals = _extract_signals(segment)
        assert "This is the docstring" in signals["docstring"]


# ── Response parsing ─────────────────────────────────────────────


class TestResponseParsing:
    """Test parsing LLM classification responses."""

    def test_valid_json_array_parsed(self) -> None:
        agents = [AgentRegistration(domain_id="orders", display_name="Orders")]
        response = LLMResponse(
            content=json.dumps([
                {"domain_id": "orders", "confidence": 0.85, "reasoning": "Matches"}
            ])
        )
        result = _parse_classification_response(response, agents)
        assert len(result) == 1
        assert result[0]["domain_id"] == "orders"
        assert result[0]["confidence"] == 0.85

    def test_unknown_domain_id_filtered(self) -> None:
        agents = [AgentRegistration(domain_id="orders", display_name="Orders")]
        response = LLMResponse(
            content=json.dumps([
                {"domain_id": "unknown-domain", "confidence": 0.9, "reasoning": "?"}
            ])
        )
        result = _parse_classification_response(response, agents)
        assert len(result) == 0

    def test_confidence_clamped_to_0_1(self) -> None:
        agents = [AgentRegistration(domain_id="orders", display_name="Orders")]
        response = LLMResponse(
            content=json.dumps([
                {"domain_id": "orders", "confidence": 1.5, "reasoning": "Over"},
            ])
        )
        result = _parse_classification_response(response, agents)
        assert result[0]["confidence"] == 1.0

    def test_negative_confidence_clamped(self) -> None:
        agents = [AgentRegistration(domain_id="orders", display_name="Orders")]
        response = LLMResponse(
            content=json.dumps([
                {"domain_id": "orders", "confidence": -0.5, "reasoning": "Under"},
            ])
        )
        result = _parse_classification_response(response, agents)
        assert result[0]["confidence"] == 0.0

    def test_extract_json_array_from_messy_output(self) -> None:
        messy = 'Some text before\n[{"domain_id": "test", "confidence": 0.8}]\nSome text after'
        result = _extract_json_array(messy)
        assert len(result) == 1
        assert result[0]["domain_id"] == "test"

    def test_extract_json_array_with_code_fences(self) -> None:
        fenced = '```json\n[{"domain_id": "test", "confidence": 0.8}]\n```'
        result = _extract_json_array(fenced)
        assert len(result) == 1

    def test_invalid_response_returns_empty(self) -> None:
        agents = [AgentRegistration(domain_id="orders", display_name="Orders")]
        response = LLMResponse(content="Not JSON at all")
        result = _parse_classification_response(response, agents)
        assert result == []
