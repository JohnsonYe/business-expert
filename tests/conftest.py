"""Shared fixtures for buz-expert test suite.

Provides reusable mocks, sample data, and temporary file structures
used across all test modules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from buz_expert.agents.llm_provider import LLMResponse
from buz_expert.models import (
    AgentRegistration,
    AgentStatus,
    Chunk,
    CodeSegment,
    Dimension,
    DocType,
    DomainAssignment,
    DomainReviewResult,
    Finding,
    SegmentType,
    Severity,
)


# ── Mock LLM Provider ────────────────────────────────────────────


class MockLLMProvider:
    """A mock LLM provider that returns configurable responses.

    Satisfies the LLMProvider protocol without making any API calls.
    Tracks calls for assertion purposes.
    """

    def __init__(self, response_content: str = "{}") -> None:
        self._response_content = response_content
        self.calls: list[dict[str, Any]] = []
        self._model = "mock-model"

    def set_response(self, content: str) -> None:
        """Configure the response content for subsequent calls."""
        self._response_content = content

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def cost_per_input_token(self) -> float:
        return 0.0

    @property
    def cost_per_output_token(self) -> float:
        return 0.0

    def chat(
        self,
        messages: list[dict[str, str]],
        system: str = "",
        response_format: str | None = None,
    ) -> LLMResponse:
        self.calls.append({
            "messages": messages,
            "system": system,
            "response_format": response_format,
        })
        return LLMResponse(
            content=self._response_content,
            input_tokens=100,
            output_tokens=50,
            model=self._model,
            latency_ms=10.0,
        )

    async def achat(
        self,
        messages: list[dict[str, str]],
        system: str = "",
        response_format: str | None = None,
    ) -> LLMResponse:
        self.calls.append({
            "messages": messages,
            "system": system,
            "response_format": response_format,
        })
        return LLMResponse(
            content=self._response_content,
            input_tokens=100,
            output_tokens=50,
            model=self._model,
            latency_ms=10.0,
        )


class FailingLLMProvider(MockLLMProvider):
    """An LLM provider that always raises an exception."""

    def chat(self, messages, system="", response_format=None) -> LLMResponse:
        self.calls.append({"messages": messages, "system": system})
        raise RuntimeError("LLM call failed (simulated)")

    async def achat(self, messages, system="", response_format=None) -> LLMResponse:
        self.calls.append({"messages": messages, "system": system})
        raise RuntimeError("LLM call failed (simulated)")


# ── Mock Agent Registry ──────────────────────────────────────────


class MockAgentRegistry:
    """In-memory agent registry for testing.

    Satisfies the AgentRegistry protocol.
    """

    def __init__(self) -> None:
        self._store: dict[str, AgentRegistration] = {}

    def register(self, registration: AgentRegistration) -> None:
        self._store[registration.domain_id] = registration

    def get(self, domain_id: str) -> AgentRegistration | None:
        return self._store.get(domain_id)

    def list_active(self) -> list[AgentRegistration]:
        return [
            r for r in self._store.values() if r.status == AgentStatus.ACTIVE
        ]

    def list_all(self) -> list[AgentRegistration]:
        return list(self._store.values())

    def update_status(self, domain_id: str, status: AgentStatus) -> None:
        if domain_id in self._store:
            self._store[domain_id].status = status

    def remove(self, domain_id: str) -> None:
        self._store.pop(domain_id, None)


# ── Fixtures ─────────────────────────────────────────────────────


@pytest.fixture
def mock_llm() -> MockLLMProvider:
    """Return a mock LLM provider that returns empty JSON by default."""
    return MockLLMProvider("{}")


@pytest.fixture
def failing_llm() -> FailingLLMProvider:
    """Return an LLM provider that always raises an exception."""
    return FailingLLMProvider()


@pytest.fixture
def mock_registry() -> MockAgentRegistry:
    """Return an in-memory agent registry."""
    return MockAgentRegistry()


@pytest.fixture
def sample_agent_registration() -> AgentRegistration:
    """Return a sample agent registration for the order-management domain."""
    return AgentRegistration(
        domain_id="order-management",
        display_name="Order Management",
        description="Handles order processing, returns, and fulfillment",
        key_topics=["orders", "returns", "fulfillment"],
        status=AgentStatus.ACTIVE,
        doc_count=2,
        chunk_count=5,
    )


@pytest.fixture
def sample_code_segment() -> CodeSegment:
    """Return a sample Python code segment for review tests."""
    return CodeSegment(
        file_path="src/orders/processor.py",
        segment_type=SegmentType.FUNCTION,
        name="process_order",
        source_code="""\
def process_order(order_id: str, items: list[dict]) -> dict:
    \"\"\"Process a new customer order.\"\"\"
    if not items:
        raise ValueError("Order must contain at least one item")

    total = sum(item["price"] * item["quantity"] for item in items)
    discount = calculate_discount(total)
    final_total = total - discount

    return {
        "order_id": order_id,
        "total": final_total,
        "status": "confirmed",
    }
""",
        start_line=10,
        end_line=24,
        is_new=False,
        is_modified=True,
    )


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    """Return sample Chunk objects representing business knowledge."""
    return [
        Chunk(
            chunk_id="chunk-001",
            content="DOMAIN: order-management\nTOPIC: Order Processing\nREQUIREMENTS:\n- All orders must validate item quantities > 0\n- Discounts applied for orders over $100\nINTEGRATIONS: payment-service, inventory-service\nSYSTEMS: ERP, CRM",
            raw_content="Orders must validate quantities and apply discounts for orders over $100.",
            domain="order-management",
            source_file="knowledge_base/order-processing.md",
            section_title="Order Processing",
            doc_type=DocType.REQUIREMENT,
        ),
        Chunk(
            chunk_id="chunk-002",
            content="DOMAIN: order-management\nTOPIC: Returns Policy\nREQUIREMENTS:\n- Returns accepted within 30 days\n- Refund processed within 5 business days\nINTEGRATIONS: payment-service\nSYSTEMS: ERP",
            raw_content="Returns accepted within 30 days. Refund in 5 business days.",
            domain="order-management",
            source_file="knowledge_base/returns-policy.md",
            section_title="Returns Policy",
            doc_type=DocType.REQUIREMENT,
        ),
    ]


@pytest.fixture
def sample_findings() -> list[Finding]:
    """Return sample findings across all dimensions and severities."""
    return [
        Finding(
            dimension=Dimension.BUSINESS_REQUIREMENTS,
            severity=Severity.HIGH,
            description="Missing quantity validation for order items",
            evidence="No check for item['quantity'] > 0",
            suggestion="Add validation: if item['quantity'] <= 0: raise ValueError",
            source_file="knowledge_base/order-processing.md",
            section_title="Order Processing",
            is_grounded=True,
        ),
        Finding(
            dimension=Dimension.BUG_DETECTION,
            severity=Severity.MEDIUM,
            description="KeyError if item dict missing 'price' key",
            evidence="total = sum(item['price'] * item['quantity'] ...)",
            suggestion="Use .get() with default or validate required keys",
            is_grounded=False,
        ),
        Finding(
            dimension=Dimension.SECURITY,
            severity=Severity.LOW,
            description="No input sanitization on order_id",
            evidence="order_id parameter used directly",
            suggestion="Validate order_id format before processing",
            is_grounded=False,
        ),
        Finding(
            dimension=Dimension.CODING_STANDARDS,
            severity=Severity.CRITICAL,
            description="Function exceeds complexity threshold",
            evidence="Multiple responsibilities in single function",
            suggestion="Split into validate_order() and calculate_total()",
            source_file="knowledge_base/coding-standards.md",
            section_title="Complexity Rules",
            is_grounded=True,
        ),
    ]


@pytest.fixture
def tmp_knowledge_base(tmp_path: Path) -> Path:
    """Create a temp directory with sample .md files (with and without frontmatter)."""
    kb_dir = tmp_path / "knowledge_base"
    kb_dir.mkdir()

    # File with full frontmatter
    (kb_dir / "order-processing.md").write_text(
        """\
---
title: Order Processing Guide
domain: order-management
doc_type: requirement
status: active
---

## Order Validation

All orders must validate item quantities are greater than zero.
Orders with invalid quantities must be rejected.

## Discount Rules

Discounts are applied for orders exceeding $100:
- 5% for orders $100-$499
- 10% for orders $500+

## Payment Integration

Payment processing is handled via the payment-service API.
All transactions must be idempotent.
""",
        encoding="utf-8",
    )

    # File without frontmatter
    (kb_dir / "returns-policy.md").write_text(
        """\
## Returns Policy

Returns are accepted within 30 days of purchase.
Items must be in original condition.

## Refund Process

Refunds are processed within 5 business days.
Original payment method is used for refund.
""",
        encoding="utf-8",
    )

    # File with invalid YAML frontmatter
    (kb_dir / "bad-frontmatter.md").write_text(
        """\
---
title: [invalid yaml
  missing: colon value
---

## Some Content

This file has invalid frontmatter but valid content.
""",
        encoding="utf-8",
    )

    # Empty file
    (kb_dir / "empty.md").write_text("", encoding="utf-8")

    # File with only whitespace
    (kb_dir / "whitespace-only.md").write_text("   \n\n  \n", encoding="utf-8")

    return kb_dir


@pytest.fixture
def sample_domain_reviews(sample_findings: list[Finding]) -> list[DomainReviewResult]:
    """Return sample domain review results for synthesizer tests."""
    return [
        DomainReviewResult(
            domain="order-management",
            model_used="mock-model",
            alignment_score=0.85,
            findings=[sample_findings[0], sample_findings[1]],
        ),
        DomainReviewResult(
            domain="coding-standards",
            model_used="mock-model",
            alignment_score=0.70,
            findings=[sample_findings[2], sample_findings[3]],
        ),
    ]


@pytest.fixture
def sample_domain_assignments() -> list[DomainAssignment]:
    """Return sample domain assignments for synthesizer tests."""
    return [
        DomainAssignment(
            domain_id="order-management",
            confidence=0.9,
            review_types=["business_requirements", "bug_detection", "security"],
        ),
        DomainAssignment(
            domain_id="coding-standards",
            confidence=0.75,
            review_types=["coding_standards", "bug_detection", "security"],
        ),
    ]
