"""Tests for buz_expert.ingestion.classifier -- AI domain classifier.

Covers:
  - Frontmatter domain override (no LLM call)
  - AI classification with mocked LLM response
  - Fallback to "uncategorized" on LLM failure
  - Domain ID sanitization (kebab-case)
"""

from __future__ import annotations

import json

import pytest

from buz_expert.ingestion.classifier import (
    DocumentClassifier,
    _sanitize_domain_id,
    _truncate_to_tokens,
)
from buz_expert.models import AgentRegistration, AgentStatus, DocumentMetadata

from conftest import FailingLLMProvider, MockAgentRegistry, MockLLMProvider


# ── Frontmatter domain override ─────────────────────────────────


class TestFrontmatterOverride:
    """When metadata.domain is set, the classifier uses it directly without calling the LLM."""

    def test_existing_domain_override(
        self, mock_llm: MockLLMProvider, mock_registry: MockAgentRegistry
    ) -> None:
        # Register an existing domain
        mock_registry.register(
            AgentRegistration(
                domain_id="order-management",
                display_name="Order Management",
                status=AgentStatus.ACTIVE,
            )
        )

        classifier = DocumentClassifier(llm=mock_llm, registry=mock_registry)
        metadata = DocumentMetadata(
            title="Test", domain="order-management", source_file="test.md"
        )

        result = classifier.classify(metadata, body="some content")

        assert result.domain_id == "order-management"
        assert result.display_name == "Order Management"
        assert result.is_new_domain is False
        assert "frontmatter" in result.reasoning.lower()
        # LLM should NOT have been called
        assert len(mock_llm.calls) == 0

    def test_new_domain_override(
        self, mock_llm: MockLLMProvider, mock_registry: MockAgentRegistry
    ) -> None:
        classifier = DocumentClassifier(llm=mock_llm, registry=mock_registry)
        metadata = DocumentMetadata(
            title="Test", domain="new-domain", source_file="test.md"
        )

        result = classifier.classify(metadata, body="some content")

        assert result.domain_id == "new-domain"
        assert result.is_new_domain is True
        assert len(mock_llm.calls) == 0

    def test_override_sanitizes_domain_id(
        self, mock_llm: MockLLMProvider, mock_registry: MockAgentRegistry
    ) -> None:
        classifier = DocumentClassifier(llm=mock_llm, registry=mock_registry)
        metadata = DocumentMetadata(
            title="Test", domain="My Weird  Domain!", source_file="test.md"
        )

        result = classifier.classify(metadata, body="some content")
        assert result.domain_id == "my-weird-domain"


# ── AI classification with mocked LLM ───────────────────────────


class TestAIClassification:
    """Test classification when no frontmatter domain is set (LLM is called)."""

    def test_successful_classification(
        self, mock_llm: MockLLMProvider, mock_registry: MockAgentRegistry
    ) -> None:
        mock_llm.set_response(
            json.dumps({
                "domain_id": "payment-processing",
                "display_name": "Payment Processing",
                "is_new_domain": True,
                "reasoning": "Document discusses payment flows",
            })
        )

        classifier = DocumentClassifier(llm=mock_llm, registry=mock_registry)
        metadata = DocumentMetadata(title="Payment Docs", source_file="test.md")

        result = classifier.classify(metadata, body="Payment processing details...")

        assert result.domain_id == "payment-processing"
        assert result.display_name == "Payment Processing"
        assert result.is_new_domain is True
        assert len(mock_llm.calls) == 1

    def test_classification_with_existing_domains(
        self, mock_llm: MockLLMProvider, mock_registry: MockAgentRegistry
    ) -> None:
        mock_registry.register(
            AgentRegistration(
                domain_id="order-management",
                display_name="Order Management",
                description="Order processing",
                status=AgentStatus.ACTIVE,
            )
        )
        mock_llm.set_response(
            json.dumps({
                "domain_id": "order-management",
                "display_name": "Order Management",
                "is_new_domain": False,
                "reasoning": "Fits existing domain",
            })
        )

        classifier = DocumentClassifier(llm=mock_llm, registry=mock_registry)
        metadata = DocumentMetadata(title="Order Docs", source_file="test.md")

        result = classifier.classify(metadata, body="Order details...")

        assert result.domain_id == "order-management"
        assert result.is_new_domain is False

    def test_classification_sanitizes_llm_domain_id(
        self, mock_llm: MockLLMProvider, mock_registry: MockAgentRegistry
    ) -> None:
        mock_llm.set_response(
            json.dumps({
                "domain_id": "Order Management!!!",
                "display_name": "Order Management",
                "is_new_domain": True,
                "reasoning": "test",
            })
        )

        classifier = DocumentClassifier(llm=mock_llm, registry=mock_registry)
        metadata = DocumentMetadata(title="Test", source_file="test.md")

        result = classifier.classify(metadata, body="content")
        assert result.domain_id == "order-management"

    def test_classification_with_empty_domain_id_falls_back(
        self, mock_llm: MockLLMProvider, mock_registry: MockAgentRegistry
    ) -> None:
        mock_llm.set_response(
            json.dumps({
                "domain_id": "",
                "display_name": "Something",
                "is_new_domain": True,
                "reasoning": "test",
            })
        )

        classifier = DocumentClassifier(llm=mock_llm, registry=mock_registry)
        metadata = DocumentMetadata(title="Test", source_file="test.md")

        result = classifier.classify(metadata, body="content")
        assert result.domain_id == "uncategorized"


# ── Fallback on LLM failure ────────────────────────────────────


class TestClassificationFallback:
    """Test graceful degradation when the LLM call fails."""

    def test_llm_exception_returns_uncategorized(
        self, failing_llm: FailingLLMProvider, mock_registry: MockAgentRegistry
    ) -> None:
        classifier = DocumentClassifier(llm=failing_llm, registry=mock_registry)
        metadata = DocumentMetadata(title="Test", source_file="test.md")

        result = classifier.classify(metadata, body="content")

        assert result.domain_id == "uncategorized"
        assert result.display_name == "Uncategorized"
        assert result.is_new_domain is True
        assert "fallback" in result.reasoning.lower()

    def test_invalid_json_response_returns_uncategorized(
        self, mock_llm: MockLLMProvider, mock_registry: MockAgentRegistry
    ) -> None:
        mock_llm.set_response("This is not JSON at all!")

        classifier = DocumentClassifier(llm=mock_llm, registry=mock_registry)
        metadata = DocumentMetadata(title="Test", source_file="test.md")

        result = classifier.classify(metadata, body="content")
        assert result.domain_id == "uncategorized"


# ── Domain ID sanitization ──────────────────────────────────────


class TestDomainIdSanitization:
    """Test the _sanitize_domain_id helper function."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("order-management", "order-management"),
            ("Order Management", "order-management"),
            ("order_management", "order-management"),
            ("  order-management  ", "order-management"),
            ("Order Management!!!", "order-management"),
            ("---leading-hyphens---", "leading-hyphens"),
            ("UPPER_CASE", "upper-case"),
            ("multi   space", "multi-space"),
            ("", "uncategorized"),
            ("---", "uncategorized"),
            ("a-b-c", "a-b-c"),
        ],
    )
    def test_sanitize_domain_id(self, raw: str, expected: str) -> None:
        assert _sanitize_domain_id(raw) == expected


# ── Token truncation ─────────────────────────────────────────────


class TestTruncateToTokens:
    """Test the approximate token truncation helper."""

    def test_short_text_unchanged(self) -> None:
        text = "Hello world"
        assert _truncate_to_tokens(text, max_tokens=500) == text

    def test_long_text_truncated(self) -> None:
        words = ["word"] * 1000
        text = " ".join(words)
        result = _truncate_to_tokens(text, max_tokens=100)
        # max_tokens=100, max_words = int(100 * 0.75) = 75
        result_words = result.split()
        assert len(result_words) == 75
