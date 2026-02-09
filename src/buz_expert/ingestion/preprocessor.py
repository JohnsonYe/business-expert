"""AI knowledge distiller that converts raw text chunks into structured format."""

from __future__ import annotations

import logging

from buz_expert.agents.llm_provider import LLMProvider, LLMResponse
from buz_expert.models import Chunk

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a knowledge distiller for a business knowledge system. "
    "Your job is to extract structured, token-efficient summaries from "
    "raw business documentation."
)

_DISTILL_TEMPLATE = """\
Distill the following raw text into a structured, token-efficient format.

RULES:
1. Extract concrete requirements as bullet points
2. Identify system integrations (APIs, services, databases)
3. Identify related business systems
4. Preserve exact thresholds, numbers, and constraints
5. Aim for ~50% fewer tokens than the input
6. Do NOT add information that is not in the source text

DOMAIN: {domain}
TOPIC: {section_title}

RAW TEXT:
{raw_content}

Respond with ONLY the structured output in this exact format (no extra commentary):
DOMAIN: {domain}
TOPIC: {section_title}
REQUIREMENTS:
- (bullet points with key requirements, rules, constraints)
INTEGRATIONS: (comma-separated system names, or "none")
SYSTEMS: (comma-separated business systems, or "none")"""


class KnowledgePreprocessor:
    """Distills raw text chunks into structured, token-efficient format.

    Uses the LLM to extract requirements, integrations, and systems from
    raw documentation text.  On failure the raw text is kept as-is
    (graceful degradation) so ingestion is never blocked.
    """

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    # ── Public API ───────────────────────────────────────────────

    def preprocess(self, chunk: Chunk) -> Chunk:
        """Distill a single chunk's content into structured format.

        The original ``raw_content`` is always preserved for audit.  The
        ``content`` field is replaced with the structured distillation.

        Parameters
        ----------
        chunk:
            A chunk whose ``content`` currently holds the raw text.

        Returns
        -------
        Chunk
            A *new* Chunk with structured ``content`` and the original
            text preserved in ``raw_content``.
        """
        # Ensure raw_content is preserved (may already be set)
        raw_text = chunk.raw_content or chunk.content

        try:
            structured = self._distill(
                domain=chunk.domain,
                section_title=chunk.section_title,
                raw_content=raw_text,
            )
        except Exception:
            logger.exception(
                "AI preprocessing failed for chunk %s; keeping raw text",
                chunk.chunk_id,
            )
            structured = raw_text

        return chunk.model_copy(
            update={
                "content": structured,
                "raw_content": raw_text,
            }
        )

    def preprocess_batch(self, chunks: list[Chunk]) -> list[Chunk]:
        """Distill a batch of chunks sequentially.

        Parameters
        ----------
        chunks:
            List of chunks to preprocess.

        Returns
        -------
        list[Chunk]
            Preprocessed chunks (same length, same order).
        """
        return [self.preprocess(c) for c in chunks]

    # ── Private helpers ──────────────────────────────────────────

    def _distill(self, domain: str, section_title: str, raw_content: str) -> str:
        """Call the LLM to produce the structured output."""
        prompt = _DISTILL_TEMPLATE.format(
            domain=domain,
            section_title=section_title,
            raw_content=raw_content,
        )
        response: LLMResponse = self._llm.chat(
            messages=[{"role": "user", "content": prompt}],
            system=_SYSTEM_PROMPT,
        )
        return self._clean_response(response.content)

    @staticmethod
    def _clean_response(text: str) -> str:
        """Strip markdown fences or extraneous wrapper text."""
        text = text.strip()
        # Remove markdown code fences if the LLM wrapped its answer
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines[1:] if l.strip() != "```"]
            text = "\n".join(lines).strip()
        return text
