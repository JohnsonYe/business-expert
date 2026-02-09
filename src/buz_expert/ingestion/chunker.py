"""Section-level chunking for parsed markdown documents.

Splits document bodies on H2/H3 headings, applies size guards
(merge small chunks, split large ones), and produces Chunk objects.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass

from buz_expert.models import Chunk, DocType, ParsedDocument

logger = logging.getLogger(__name__)

# Regex matching H2 or H3 at the start of a line.
_HEADING_RE = re.compile(r"^(#{2,3})\s+(.+)$", re.MULTILINE)

# Default guard thresholds (can be overridden via config).
DEFAULT_MAX_CHUNK_TOKENS = 1000
DEFAULT_MIN_CHUNK_CHARS = 50


def _estimate_tokens(text: str) -> int:
    """Rough token estimation: ~4 characters per token."""
    return len(text) // 4


def _chunk_id(source_file: str, chunk_index: int) -> str:
    """Deterministic chunk ID from source file path and chunk index."""
    raw = f"{source_file}::{chunk_index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class _RawSection:
    """Intermediate representation of a document section before guard processing."""

    title: str
    content: str


def _split_on_headings(body: str) -> list[_RawSection]:
    """Split a markdown body into sections at H2/H3 boundaries.

    Returns a list of (title, content) pairs. Content before the first
    heading gets the title "Introduction".
    """
    matches = list(_HEADING_RE.finditer(body))

    if not matches:
        # No headings -- entire body is one chunk.
        stripped = body.strip()
        if stripped:
            return [_RawSection(title="Full Document", content=stripped)]
        return []

    sections: list[_RawSection] = []

    # Text before the first heading.
    preamble = body[: matches[0].start()].strip()
    if preamble:
        sections.append(_RawSection(title="Introduction", content=preamble))

    # Each heading starts a section; its content extends to the next heading.
    for i, match in enumerate(matches):
        title = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        content = body[start:end].strip()
        if content:
            sections.append(_RawSection(title=title, content=content))

    return sections


def _split_on_paragraphs(text: str, max_tokens: int) -> list[str]:
    """Split text on paragraph boundaries to stay under max_tokens.

    Paragraphs are separated by one or more blank lines.
    """
    paragraphs = re.split(r"\n\s*\n", text)
    parts: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        para_tokens = _estimate_tokens(para)

        if current and (current_tokens + para_tokens) > max_tokens:
            # Flush current accumulation.
            parts.append("\n\n".join(current))
            current = [para]
            current_tokens = para_tokens
        else:
            current.append(para)
            current_tokens += para_tokens

    if current:
        parts.append("\n\n".join(current))

    return parts


def _apply_guards(
    sections: list[_RawSection],
    max_chunk_tokens: int,
    min_chunk_chars: int,
) -> list[_RawSection]:
    """Apply size guards: split oversized chunks, merge undersized ones."""
    result: list[_RawSection] = []

    for section in sections:
        tokens = _estimate_tokens(section.content)

        if tokens > max_chunk_tokens:
            # Split large sections on paragraph boundaries.
            parts = _split_on_paragraphs(section.content, max_chunk_tokens)
            for idx, part in enumerate(parts):
                suffix = f" (part {idx + 1})" if len(parts) > 1 else ""
                result.append(
                    _RawSection(
                        title=f"{section.title}{suffix}",
                        content=part,
                    )
                )
        else:
            result.append(section)

    # Merge undersized chunks with the following chunk.
    merged: list[_RawSection] = []
    i = 0
    while i < len(result):
        current = result[i]
        if len(current.content) < min_chunk_chars and i + 1 < len(result):
            # Merge with next chunk.
            next_section = result[i + 1]
            combined_content = f"{current.content}\n\n{next_section.content}"
            merged.append(
                _RawSection(
                    title=next_section.title,
                    content=combined_content,
                )
            )
            i += 2  # Skip the next one since we merged it.
        else:
            merged.append(current)
            i += 1

    return merged


def chunk_document(
    document: ParsedDocument,
    domain: str,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    min_chunk_chars: int = DEFAULT_MIN_CHUNK_CHARS,
) -> list[Chunk]:
    """Split a ParsedDocument into Chunk objects.

    Args:
        document: The parsed markdown document to chunk.
        domain: The domain this document belongs to.
        max_chunk_tokens: Maximum estimated tokens per chunk (splits on paragraphs).
        min_chunk_chars: Minimum characters per chunk (merges with next).

    Returns:
        A list of Chunk objects ready for embedding and storage.
    """
    body = document.body.strip()
    if not body:
        logger.warning("Empty body in document: %s", document.metadata.source_file)
        return []

    source_file = document.metadata.source_file
    doc_type = document.metadata.doc_type

    # Step 1: Split on headings.
    sections = _split_on_headings(body)

    if not sections:
        logger.warning("No content sections found in: %s", source_file)
        return []

    # Step 2: Apply size guards.
    sections = _apply_guards(sections, max_chunk_tokens, min_chunk_chars)

    # Step 3: Build Chunk objects.
    chunks: list[Chunk] = []
    for idx, section in enumerate(sections):
        cid = _chunk_id(source_file, idx)
        chunk = Chunk(
            chunk_id=cid,
            content=section.content,
            raw_content=section.content,
            domain=domain,
            source_file=source_file,
            section_title=section.title,
            doc_type=doc_type,
        )
        chunks.append(chunk)

    logger.debug(
        "Chunked %s into %d chunks (domain=%s)", source_file, len(chunks), domain
    )
    return chunks
