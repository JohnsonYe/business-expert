"""Tests for buz_expert.ingestion.preprocessor -- AI knowledge distiller.

Covers:
  - Successful preprocessing with mocked LLM
  - Graceful degradation on LLM failure (raw text preserved)
  - Batch preprocessing
  - Response cleaning (markdown fences removal)
"""

from __future__ import annotations

import pytest

from buz_expert.ingestion.preprocessor import KnowledgePreprocessor
from buz_expert.models import Chunk, DocType

from conftest import FailingLLMProvider, MockLLMProvider


# ── Helpers ──────────────────────────────────────────────────────


def _make_chunk(
    content: str = "Raw business content about orders.",
    chunk_id: str = "test-chunk-001",
    domain: str = "order-management",
    section_title: str = "Order Processing",
) -> Chunk:
    """Create a minimal Chunk for testing."""
    return Chunk(
        chunk_id=chunk_id,
        content=content,
        raw_content=content,
        domain=domain,
        source_file="test.md",
        section_title=section_title,
        doc_type=DocType.REQUIREMENT,
    )


# ── Successful preprocessing ────────────────────────────────────


class TestSuccessfulPreprocessing:
    """Test that preprocessing correctly replaces content with structured output."""

    def test_content_replaced_with_structured_output(
        self, mock_llm: MockLLMProvider
    ) -> None:
        structured_output = (
            "DOMAIN: order-management\n"
            "TOPIC: Order Processing\n"
            "REQUIREMENTS:\n"
            "- All orders must validate quantities\n"
            "INTEGRATIONS: payment-service\n"
            "SYSTEMS: ERP"
        )
        mock_llm.set_response(structured_output)

        preprocessor = KnowledgePreprocessor(llm=mock_llm)
        chunk = _make_chunk()

        result = preprocessor.preprocess(chunk)

        assert result.content == structured_output
        assert "REQUIREMENTS" in result.content
        assert "INTEGRATIONS" in result.content

    def test_raw_content_preserved(self, mock_llm: MockLLMProvider) -> None:
        mock_llm.set_response("Structured output")

        preprocessor = KnowledgePreprocessor(llm=mock_llm)
        original_content = "Original raw text"
        chunk = _make_chunk(content=original_content)

        result = preprocessor.preprocess(chunk)

        assert result.raw_content == original_content

    def test_llm_called_with_correct_prompt(self, mock_llm: MockLLMProvider) -> None:
        mock_llm.set_response("Structured output")

        preprocessor = KnowledgePreprocessor(llm=mock_llm)
        chunk = _make_chunk(domain="test-domain", section_title="Test Section")

        preprocessor.preprocess(chunk)

        assert len(mock_llm.calls) == 1
        user_content = mock_llm.calls[0]["messages"][0]["content"]
        assert "test-domain" in user_content
        assert "Test Section" in user_content

    def test_original_chunk_not_mutated(self, mock_llm: MockLLMProvider) -> None:
        mock_llm.set_response("New content")

        preprocessor = KnowledgePreprocessor(llm=mock_llm)
        original = _make_chunk(content="Original content")
        original_content = original.content

        preprocessor.preprocess(original)

        # The original Chunk should not be modified (model_copy returns a new instance)
        assert original.content == original_content

    def test_markdown_fences_stripped(self, mock_llm: MockLLMProvider) -> None:
        mock_llm.set_response(
            "```\n"
            "DOMAIN: test\n"
            "TOPIC: test\n"
            "REQUIREMENTS:\n"
            "- item\n"
            "```"
        )

        preprocessor = KnowledgePreprocessor(llm=mock_llm)
        result = preprocessor.preprocess(_make_chunk())

        assert "```" not in result.content
        assert "DOMAIN: test" in result.content


# ── Graceful degradation on LLM failure ─────────────────────────


class TestGracefulDegradation:
    """Test that preprocessing falls back to raw text when the LLM fails."""

    def test_llm_failure_preserves_raw_text(
        self, failing_llm: FailingLLMProvider
    ) -> None:
        preprocessor = KnowledgePreprocessor(llm=failing_llm)
        original_text = "Original raw text that must be preserved"
        chunk = _make_chunk(content=original_text)

        result = preprocessor.preprocess(chunk)

        # On failure, content should fall back to the raw text
        assert result.content == original_text
        assert result.raw_content == original_text

    def test_llm_failure_does_not_raise(
        self, failing_llm: FailingLLMProvider
    ) -> None:
        preprocessor = KnowledgePreprocessor(llm=failing_llm)
        chunk = _make_chunk()

        # Should not raise -- graceful degradation
        result = preprocessor.preprocess(chunk)
        assert result is not None


# ── Batch preprocessing ──────────────────────────────────────────


class TestBatchPreprocessing:
    """Test batch preprocessing of multiple chunks."""

    def test_batch_processes_all_chunks(self, mock_llm: MockLLMProvider) -> None:
        mock_llm.set_response("Structured output")

        preprocessor = KnowledgePreprocessor(llm=mock_llm)
        chunks = [_make_chunk(chunk_id=f"chunk-{i}") for i in range(3)]

        results = preprocessor.preprocess_batch(chunks)

        assert len(results) == 3
        assert len(mock_llm.calls) == 3

    def test_batch_preserves_order(self, mock_llm: MockLLMProvider) -> None:
        mock_llm.set_response("Structured output")

        preprocessor = KnowledgePreprocessor(llm=mock_llm)
        chunks = [
            _make_chunk(chunk_id="a", section_title="A"),
            _make_chunk(chunk_id="b", section_title="B"),
            _make_chunk(chunk_id="c", section_title="C"),
        ]

        results = preprocessor.preprocess_batch(chunks)

        assert results[0].section_title == "A"
        assert results[1].section_title == "B"
        assert results[2].section_title == "C"

    def test_empty_batch(self, mock_llm: MockLLMProvider) -> None:
        preprocessor = KnowledgePreprocessor(llm=mock_llm)
        results = preprocessor.preprocess_batch([])
        assert results == []
        assert len(mock_llm.calls) == 0
