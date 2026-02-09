"""Tests for buz_expert.ingestion.chunker -- Section-level chunking with guards.

Covers:
  - Splitting on H2/H3 headings
  - Oversized chunk splitting (>1000 tokens)
  - Undersized chunk merging (<50 chars)
  - No-headings document (whole body as one chunk)
  - chunk_id determinism
"""

from __future__ import annotations

import pytest

from buz_expert.ingestion.chunker import (
    _chunk_id,
    _estimate_tokens,
    _split_on_headings,
    chunk_document,
)
from buz_expert.models import DocType, DocumentMetadata, ParsedDocument


# ── Helpers ──────────────────────────────────────────────────────


def _make_doc(body: str, source_file: str = "test.md") -> ParsedDocument:
    """Create a minimal ParsedDocument for testing."""
    return ParsedDocument(
        metadata=DocumentMetadata(
            title="Test Doc",
            source_file=source_file,
            doc_type=DocType.REQUIREMENT,
        ),
        body=body,
    )


# ── Splitting on H2/H3 headings ─────────────────────────────────


class TestSplitOnHeadings:
    """Test that documents are correctly split at H2/H3 boundaries."""

    def test_splits_on_h2_headings(self) -> None:
        body = "## Section A\n\nContent A.\n\n## Section B\n\nContent B."
        sections = _split_on_headings(body)
        titles = [s.title for s in sections]
        assert "Section A" in titles
        assert "Section B" in titles

    def test_splits_on_h3_headings(self) -> None:
        body = "### Sub A\n\nContent A.\n\n### Sub B\n\nContent B."
        sections = _split_on_headings(body)
        titles = [s.title for s in sections]
        assert "Sub A" in titles
        assert "Sub B" in titles

    def test_preamble_becomes_introduction(self) -> None:
        body = "Some intro text.\n\n## Section A\n\nContent A."
        sections = _split_on_headings(body)
        assert sections[0].title == "Introduction"
        assert "Some intro text" in sections[0].content

    def test_empty_section_skipped(self) -> None:
        body = "## Section A\n\n## Section B\n\nContent B."
        sections = _split_on_headings(body)
        # Section A has no content between it and Section B
        titles = [s.title for s in sections]
        assert "Section A" not in titles
        assert "Section B" in titles

    def test_h1_heading_not_split(self) -> None:
        """H1 headings should not trigger splitting (only H2/H3)."""
        body = "# Title\n\nContent under title."
        sections = _split_on_headings(body)
        # No H2/H3 found, so full document as one chunk
        assert len(sections) == 1
        assert sections[0].title == "Full Document"

    def test_mixed_h2_h3_headings(self) -> None:
        body = "## Main\n\nMain content.\n\n### Detail\n\nDetail content."
        sections = _split_on_headings(body)
        titles = [s.title for s in sections]
        assert "Main" in titles
        assert "Detail" in titles


class TestChunkDocument:
    """Test the full chunk_document function."""

    def test_basic_chunking(self) -> None:
        body = "## Section A\n\nContent A is a longer section with enough chars to pass the min guard.\n\n## Section B\n\nContent B is also a longer section with enough chars to pass the min guard."
        doc = _make_doc(body)
        chunks = chunk_document(doc, domain="test-domain")
        assert len(chunks) == 2
        assert all(c.domain == "test-domain" for c in chunks)

    def test_chunk_metadata(self) -> None:
        body = "## Section A\n\nContent A."
        doc = _make_doc(body, source_file="doc.md")
        chunks = chunk_document(doc, domain="test-domain")
        assert len(chunks) == 1
        assert chunks[0].source_file == "doc.md"
        assert chunks[0].section_title == "Section A"
        assert chunks[0].doc_type == DocType.REQUIREMENT

    def test_empty_body_returns_no_chunks(self) -> None:
        doc = _make_doc("")
        chunks = chunk_document(doc, domain="test-domain")
        assert chunks == []

    def test_whitespace_only_body_returns_no_chunks(self) -> None:
        doc = _make_doc("   \n\n  ")
        chunks = chunk_document(doc, domain="test-domain")
        assert chunks == []


# ── No-headings document ────────────────────────────────────────


class TestNoHeadingsDocument:
    """Test that documents without H2/H3 headings are handled as a single chunk."""

    def test_no_headings_single_chunk(self) -> None:
        body = "This is a document with no headings.\n\nJust plain text."
        doc = _make_doc(body)
        chunks = chunk_document(doc, domain="test-domain")
        assert len(chunks) == 1
        assert chunks[0].section_title == "Full Document"

    def test_no_headings_preserves_content(self) -> None:
        body = "Line one.\n\nLine two.\n\nLine three."
        doc = _make_doc(body)
        chunks = chunk_document(doc, domain="test-domain")
        assert "Line one" in chunks[0].content
        assert "Line three" in chunks[0].content


# ── Oversized chunk splitting ────────────────────────────────────


class TestOversizedChunkSplitting:
    """Test that chunks exceeding max_chunk_tokens are split on paragraphs."""

    def test_large_section_split_into_parts(self) -> None:
        # Create a large section (~5000 chars = ~1250 tokens at 4 chars/token)
        paragraphs = [f"Paragraph {i}. " + "x " * 200 for i in range(10)]
        body = "## Big Section\n\n" + "\n\n".join(paragraphs)
        doc = _make_doc(body)
        chunks = chunk_document(doc, domain="test-domain", max_chunk_tokens=300)
        # Should be split into multiple chunks
        assert len(chunks) > 1

    def test_split_chunks_have_part_suffix(self) -> None:
        # Create content large enough to be split
        big_content = "\n\n".join([f"Paragraph {i}. " + "word " * 300 for i in range(5)])
        body = "## Big\n\n" + big_content
        doc = _make_doc(body)
        chunks = chunk_document(doc, domain="test-domain", max_chunk_tokens=200)
        # At least some chunks should have "(part N)" in section_title
        part_chunks = [c for c in chunks if "part" in c.section_title.lower()]
        assert len(part_chunks) > 0


# ── Undersized chunk merging ────────────────────────────────────


class TestUndersizedChunkMerging:
    """Test that chunks smaller than min_chunk_chars are merged with neighbors."""

    def test_tiny_section_merged_with_next(self) -> None:
        body = "## Tiny\n\nHi.\n\n## Normal\n\nThis is a normal-sized section with enough content to stand on its own."
        doc = _make_doc(body)
        # Set min_chunk_chars high to force merging
        chunks = chunk_document(doc, domain="test-domain", min_chunk_chars=100)
        # The tiny section should be merged with "Normal"
        assert len(chunks) == 1
        assert "Hi." in chunks[0].content
        assert "normal-sized" in chunks[0].content

    def test_normal_sections_not_merged(self) -> None:
        body = "## Section A\n\nThis is a reasonably long section with enough content.\n\n## Section B\n\nAnother reasonably long section with enough content."
        doc = _make_doc(body)
        chunks = chunk_document(doc, domain="test-domain", min_chunk_chars=10)
        assert len(chunks) == 2


# ── chunk_id determinism ────────────────────────────────────────


class TestChunkIdDeterminism:
    """Test that chunk IDs are deterministic and reproducible."""

    def test_same_inputs_produce_same_id(self) -> None:
        id1 = _chunk_id("file.md", 0)
        id2 = _chunk_id("file.md", 0)
        assert id1 == id2

    def test_different_index_produces_different_id(self) -> None:
        id1 = _chunk_id("file.md", 0)
        id2 = _chunk_id("file.md", 1)
        assert id1 != id2

    def test_different_file_produces_different_id(self) -> None:
        id1 = _chunk_id("file_a.md", 0)
        id2 = _chunk_id("file_b.md", 0)
        assert id1 != id2

    def test_chunk_id_is_sha256_hex(self) -> None:
        cid = _chunk_id("test.md", 0)
        assert len(cid) == 64
        assert all(c in "0123456789abcdef" for c in cid)

    def test_chunk_document_produces_deterministic_ids(self) -> None:
        body = "## A\n\nContent A.\n\n## B\n\nContent B."
        doc = _make_doc(body, source_file="doc.md")
        chunks1 = chunk_document(doc, domain="test")
        chunks2 = chunk_document(doc, domain="test")
        assert [c.chunk_id for c in chunks1] == [c.chunk_id for c in chunks2]


# ── Token estimation ─────────────────────────────────────────────


class TestTokenEstimation:
    """Test the rough token estimation function."""

    def test_empty_string(self) -> None:
        assert _estimate_tokens("") == 0

    def test_four_chars_equals_one_token(self) -> None:
        assert _estimate_tokens("abcd") == 1

    def test_approximate_estimation(self) -> None:
        # 400 characters ~= 100 tokens
        text = "x" * 400
        assert _estimate_tokens(text) == 100
