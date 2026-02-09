"""Tests for buz_expert.ingestion.parser -- Markdown parser + frontmatter extraction.

Covers:
  - Parsing valid markdown with frontmatter
  - Parsing markdown without frontmatter
  - Empty file handling (should skip)
  - Binary file detection (should skip)
  - Invalid YAML frontmatter (should ignore frontmatter, use body)
  - Content hash computation (deterministic)
  - scan_directory with multiple files
"""

from __future__ import annotations

from pathlib import Path

import pytest

from buz_expert.ingestion.parser import (
    _content_hash,
    _is_binary,
    _parse_doc_type,
    _parse_status,
    parse_file,
    scan_directory,
)
from buz_expert.models import DocStatus, DocType


# ── parse_file: valid markdown with frontmatter ──────────────────


class TestParseFileWithFrontmatter:
    """Test parsing markdown files that include YAML frontmatter."""

    def test_extracts_title_from_frontmatter(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "order-processing.md")
        assert doc is not None
        assert doc.metadata.title == "Order Processing Guide"

    def test_extracts_domain_from_frontmatter(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "order-processing.md")
        assert doc is not None
        assert doc.metadata.domain == "order-management"

    def test_extracts_doc_type_from_frontmatter(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "order-processing.md")
        assert doc is not None
        assert doc.metadata.doc_type == DocType.REQUIREMENT

    def test_extracts_status_from_frontmatter(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "order-processing.md")
        assert doc is not None
        assert doc.metadata.status == DocStatus.ACTIVE

    def test_body_does_not_include_frontmatter(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "order-processing.md")
        assert doc is not None
        assert "---" not in doc.body
        assert "title:" not in doc.body
        assert "## Order Validation" in doc.body

    def test_raw_frontmatter_preserved(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "order-processing.md")
        assert doc is not None
        assert doc.raw_frontmatter["title"] == "Order Processing Guide"
        assert doc.raw_frontmatter["domain"] == "order-management"

    def test_source_file_set_to_path(self, tmp_knowledge_base: Path) -> None:
        path = tmp_knowledge_base / "order-processing.md"
        doc = parse_file(path)
        assert doc is not None
        assert doc.metadata.source_file == str(path)

    def test_content_hash_is_non_empty(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "order-processing.md")
        assert doc is not None
        assert len(doc.metadata.content_hash) == 64  # SHA-256 hex digest


# ── parse_file: markdown without frontmatter ─────────────────────


class TestParseFileWithoutFrontmatter:
    """Test parsing markdown files that lack YAML frontmatter."""

    def test_returns_parsed_document(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "returns-policy.md")
        assert doc is not None

    def test_title_derived_from_filename(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "returns-policy.md")
        assert doc is not None
        # filename "returns-policy" -> "Returns Policy"
        assert doc.metadata.title == "Returns Policy"

    def test_domain_is_none(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "returns-policy.md")
        assert doc is not None
        assert doc.metadata.domain is None

    def test_doc_type_defaults_to_unknown(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "returns-policy.md")
        assert doc is not None
        assert doc.metadata.doc_type == DocType.UNKNOWN

    def test_body_contains_full_content(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "returns-policy.md")
        assert doc is not None
        assert "## Returns Policy" in doc.body
        assert "## Refund Process" in doc.body


# ── parse_file: empty and whitespace-only files ─────────────────


class TestParseFileEmpty:
    """Test that empty and whitespace-only files are skipped."""

    def test_empty_file_returns_none(self, tmp_knowledge_base: Path) -> None:
        result = parse_file(tmp_knowledge_base / "empty.md")
        assert result is None

    def test_whitespace_only_file_returns_none(self, tmp_knowledge_base: Path) -> None:
        result = parse_file(tmp_knowledge_base / "whitespace-only.md")
        assert result is None


# ── parse_file: binary file detection ────────────────────────────


class TestBinaryFileDetection:
    """Test that binary files are correctly detected and skipped."""

    def test_png_file_detected_as_binary(self, tmp_path: Path) -> None:
        binary_file = tmp_path / "image.md"
        binary_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
        assert _is_binary(binary_file) is True

    def test_jpeg_file_detected_as_binary(self, tmp_path: Path) -> None:
        binary_file = tmp_path / "photo.md"
        binary_file.write_bytes(b"\xff\xd8\xff" + b"\x00" * 100)
        assert _is_binary(binary_file) is True

    def test_pdf_file_detected_as_binary(self, tmp_path: Path) -> None:
        binary_file = tmp_path / "doc.md"
        binary_file.write_bytes(b"%PDF-1.4" + b"\x00" * 100)
        assert _is_binary(binary_file) is True

    def test_null_bytes_detected_as_binary(self, tmp_path: Path) -> None:
        binary_file = tmp_path / "data.md"
        binary_file.write_bytes(b"some text\x00more text")
        assert _is_binary(binary_file) is True

    def test_normal_markdown_not_binary(self, tmp_path: Path) -> None:
        text_file = tmp_path / "normal.md"
        text_file.write_text("# Hello\n\nThis is markdown.", encoding="utf-8")
        assert _is_binary(text_file) is False

    def test_parse_file_skips_binary(self, tmp_path: Path) -> None:
        binary_file = tmp_path / "binary.md"
        binary_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
        result = parse_file(binary_file)
        assert result is None

    def test_nonexistent_file_treated_as_binary(self, tmp_path: Path) -> None:
        # _is_binary returns True on OSError (file not found)
        result = _is_binary(tmp_path / "does-not-exist.md")
        assert result is True


# ── parse_file: invalid YAML frontmatter ────────────────────────


class TestInvalidFrontmatter:
    """Test that invalid YAML frontmatter is gracefully handled."""

    def test_invalid_yaml_returns_document(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "bad-frontmatter.md")
        assert doc is not None

    def test_invalid_yaml_uses_body_as_content(self, tmp_knowledge_base: Path) -> None:
        doc = parse_file(tmp_knowledge_base / "bad-frontmatter.md")
        assert doc is not None
        # Body should contain "Some Content" from the file
        assert "Some Content" in doc.body


# ── Content hash determinism ─────────────────────────────────────


class TestContentHash:
    """Test that content hash computation is deterministic."""

    def test_same_content_produces_same_hash(self) -> None:
        text = "Hello, world!"
        assert _content_hash(text) == _content_hash(text)

    def test_different_content_produces_different_hash(self) -> None:
        assert _content_hash("Hello") != _content_hash("World")

    def test_hash_is_sha256_hex(self) -> None:
        h = _content_hash("test")
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)

    def test_file_hash_is_deterministic(self, tmp_knowledge_base: Path) -> None:
        doc1 = parse_file(tmp_knowledge_base / "order-processing.md")
        doc2 = parse_file(tmp_knowledge_base / "order-processing.md")
        assert doc1 is not None and doc2 is not None
        assert doc1.metadata.content_hash == doc2.metadata.content_hash


# ── _parse_doc_type and _parse_status ────────────────────────────


class TestEnumParsers:
    """Test the enum parsing helper functions."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("requirement", DocType.REQUIREMENT),
            ("REQUIREMENT", DocType.REQUIREMENT),
            ("  design  ", DocType.DESIGN),
            ("spec", DocType.SPEC),
            ("integration", DocType.INTEGRATION),
            ("standard", DocType.STANDARD),
            ("unknown", DocType.UNKNOWN),
            ("not-a-type", DocType.UNKNOWN),
        ],
    )
    def test_parse_doc_type(self, raw: str, expected: DocType) -> None:
        assert _parse_doc_type(raw) == expected

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("active", DocStatus.ACTIVE),
            ("ACTIVE", DocStatus.ACTIVE),
            ("deprecated", DocStatus.DEPRECATED),
            ("  deprecated  ", DocStatus.DEPRECATED),
            ("invalid-status", DocStatus.ACTIVE),
        ],
    )
    def test_parse_status(self, raw: str, expected: DocStatus) -> None:
        assert _parse_status(raw) == expected


# ── scan_directory ───────────────────────────────────────────────


class TestScanDirectory:
    """Test recursive directory scanning for markdown files."""

    def test_yields_parsed_documents(self, tmp_knowledge_base: Path) -> None:
        docs = list(scan_directory(tmp_knowledge_base))
        # Should skip empty.md and whitespace-only.md, parse the rest
        assert len(docs) >= 2

    def test_skips_empty_files(self, tmp_knowledge_base: Path) -> None:
        docs = list(scan_directory(tmp_knowledge_base))
        source_files = [d.metadata.source_file for d in docs]
        assert not any("empty.md" in sf for sf in source_files)

    def test_skips_whitespace_only_files(self, tmp_knowledge_base: Path) -> None:
        docs = list(scan_directory(tmp_knowledge_base))
        source_files = [d.metadata.source_file for d in docs]
        assert not any("whitespace-only.md" in sf for sf in source_files)

    def test_nonexistent_directory_yields_nothing(self, tmp_path: Path) -> None:
        docs = list(scan_directory(tmp_path / "nonexistent"))
        assert docs == []

    def test_empty_directory_yields_nothing(self, tmp_path: Path) -> None:
        empty_dir = tmp_path / "empty_dir"
        empty_dir.mkdir()
        docs = list(scan_directory(empty_dir))
        assert docs == []

    def test_recursive_scanning(self, tmp_path: Path) -> None:
        """Verify that scan_directory finds .md files in subdirectories."""
        sub_dir = tmp_path / "sub"
        sub_dir.mkdir()
        (sub_dir / "nested.md").write_text(
            "# Nested\n\nContent in a subdirectory.", encoding="utf-8"
        )
        docs = list(scan_directory(tmp_path))
        assert len(docs) == 1
        assert "nested.md" in docs[0].metadata.source_file
