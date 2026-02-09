"""Markdown parser with YAML frontmatter extraction.

Scans a directory recursively for .md files, extracts frontmatter metadata,
and returns ParsedDocument objects with content hashes for change detection.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Iterator

import frontmatter

from buz_expert.models import DocStatus, DocType, DocumentMetadata, ParsedDocument

logger = logging.getLogger(__name__)

# Byte sequences that indicate a binary file (common magic bytes).
_BINARY_SIGNATURES = [
    b"\x89PNG",
    b"\xff\xd8\xff",  # JPEG
    b"GIF8",
    b"%PDF",
    b"PK\x03\x04",  # ZIP / DOCX / XLSX
    b"\x7fELF",
    b"\x00\x00\x01\x00",  # ICO
    b"\xfe\xff",  # UTF-16 BE BOM (rarely used in markdown)
    b"\xff\xfe",  # UTF-16 LE BOM
]

_BINARY_CHECK_BYTES = 8192


def _is_binary(path: Path) -> bool:
    """Heuristic check: read first bytes and look for null bytes or magic signatures."""
    try:
        chunk = path.read_bytes()[:_BINARY_CHECK_BYTES]
    except OSError:
        return True

    # Check magic signatures
    for sig in _BINARY_SIGNATURES:
        if chunk.startswith(sig):
            return True

    # Null bytes are a strong indicator of binary content
    if b"\x00" in chunk:
        return True

    return False


def _content_hash(text: str) -> str:
    """Compute SHA-256 hex digest of the document body."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_doc_type(raw: str) -> DocType:
    """Convert a frontmatter doc_type string to the DocType enum."""
    cleaned = raw.strip().lower()
    try:
        return DocType(cleaned)
    except ValueError:
        logger.warning("Unknown doc_type '%s', defaulting to UNKNOWN", raw)
        return DocType.UNKNOWN


def _parse_status(raw: str) -> DocStatus:
    """Convert a frontmatter status string to the DocStatus enum."""
    cleaned = raw.strip().lower()
    try:
        return DocStatus(cleaned)
    except ValueError:
        logger.warning("Unknown status '%s', defaulting to ACTIVE", raw)
        return DocStatus.ACTIVE


def parse_file(path: Path) -> ParsedDocument | None:
    """Parse a single markdown file into a ParsedDocument.

    Returns None if the file should be skipped (empty, binary, unreadable).
    """
    if _is_binary(path):
        logger.warning("Skipping binary file: %s", path)
        return None

    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Cannot read file %s: %s", path, exc)
        return None

    if not raw_text.strip():
        logger.warning("Skipping empty file: %s", path)
        return None

    # Parse frontmatter. python-frontmatter handles missing frontmatter gracefully.
    try:
        post = frontmatter.loads(raw_text)
        fm: dict = dict(post.metadata)
        body: str = post.content
    except Exception:
        # Invalid YAML frontmatter -- use entire text as body, no metadata.
        logger.warning(
            "Invalid YAML frontmatter in %s, ignoring frontmatter", path
        )
        fm = {}
        body = raw_text

    # Build metadata from frontmatter fields with safe defaults.
    title = fm.get("title", path.stem.replace("-", " ").replace("_", " ").title())
    domain = fm.get("domain")  # None means "let AI classify"
    doc_type = _parse_doc_type(fm.get("doc_type", "unknown"))
    status = _parse_status(fm.get("status", "active"))

    content_hash = _content_hash(body)
    source_file = str(path)

    metadata = DocumentMetadata(
        title=title,
        domain=domain,
        doc_type=doc_type,
        status=status,
        source_file=source_file,
        content_hash=content_hash,
    )

    return ParsedDocument(
        metadata=metadata,
        body=body,
        raw_frontmatter=fm,
    )


def scan_directory(directory: Path) -> Iterator[ParsedDocument]:
    """Recursively scan a directory for .md files and yield ParsedDocuments.

    Skips empty files, binary files, and files with read errors.
    """
    if not directory.is_dir():
        logger.error("Not a directory: %s", directory)
        return

    md_files = sorted(directory.rglob("*.md"))
    if not md_files:
        logger.warning("No .md files found in %s", directory)
        return

    for md_path in md_files:
        doc = parse_file(md_path)
        if doc is not None:
            yield doc
