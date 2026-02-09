"""AI domain classifier using Claude to assign documents to business domains."""

from __future__ import annotations

import logging
import re

from buz_expert.agents.llm_provider import LLMProvider, LLMResponse
from buz_expert.agents.registry import AgentRegistry
from buz_expert.models import ClassificationResult, DocumentMetadata

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = "You are a document classifier for a business knowledge system."

_CLASSIFICATION_TEMPLATE = """\
Given a document, determine which business domain it belongs to.

EXISTING DOMAINS (prefer these):
{existing_domains}

RULES:
1. Prefer assigning to an existing domain if the document fits
2. Only create a new domain if no existing domain covers this topic
3. Domain IDs should be kebab-case (e.g., 'order-management')
4. Return a 1-sentence description for the domain

Document title: {title}
First 500 tokens: {content_preview}

Respond as JSON:
{{
  "domain_id": "order-management",
  "display_name": "Order Management",
  "is_new_domain": false,
  "reasoning": "Document covers order returns, fits existing order-management domain"
}}"""


def _truncate_to_tokens(text: str, max_tokens: int = 500) -> str:
    """Approximate token truncation using whitespace splitting.

    A rough heuristic: 1 token ~= 0.75 words. We use word count as
    a practical proxy since exact tokenisation would require the model's
    tokeniser, which is not worth the dependency here.
    """
    words = text.split()
    # ~500 tokens corresponds to roughly 375 words; stay conservative
    max_words = int(max_tokens * 0.75)
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def _sanitize_domain_id(raw: str) -> str:
    """Ensure the domain ID is valid kebab-case."""
    cleaned = raw.strip().lower()
    # Replace non-alphanumeric characters (except hyphens) with hyphens
    cleaned = re.sub(r"[^a-z0-9-]", "-", cleaned)
    # Collapse multiple hyphens
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    # Strip leading/trailing hyphens
    cleaned = cleaned.strip("-")
    return cleaned or "uncategorized"


class DocumentClassifier:
    """Classifies documents into business domains using an LLM.

    If the document's frontmatter already specifies a ``domain``, that
    override is used directly and the LLM is not called.  When the LLM
    call fails for any reason the classifier falls back to the
    ``uncategorized`` domain so ingestion can continue.
    """

    def __init__(self, llm: LLMProvider, registry: AgentRegistry) -> None:
        self._llm = llm
        self._registry = registry

    # ── Public API ───────────────────────────────────────────────

    def classify(
        self,
        metadata: DocumentMetadata,
        body: str,
    ) -> ClassificationResult:
        """Classify a document into a domain.

        Parameters
        ----------
        metadata:
            Parsed frontmatter metadata.  If ``metadata.domain`` is set
            the classifier uses it as an override and skips the LLM call.
        body:
            Full document body text.

        Returns
        -------
        ClassificationResult
            The domain assignment with reasoning.
        """
        # Frontmatter override takes precedence
        if metadata.domain:
            return self._from_override(metadata.domain)

        return self._classify_with_llm(metadata.title, body)

    # ── Private helpers ──────────────────────────────────────────

    def _from_override(self, domain_raw: str) -> ClassificationResult:
        domain_id = _sanitize_domain_id(domain_raw)
        # Check whether this is an existing domain
        existing = self._registry.get(domain_id)
        if existing:
            return ClassificationResult(
                domain_id=domain_id,
                display_name=existing.display_name,
                is_new_domain=False,
                reasoning="Domain set via frontmatter override (existing domain)",
            )
        # New domain from frontmatter
        display_name = domain_raw.strip().replace("-", " ").title()
        return ClassificationResult(
            domain_id=domain_id,
            display_name=display_name,
            is_new_domain=True,
            reasoning="Domain set via frontmatter override (new domain)",
        )

    def _classify_with_llm(self, title: str, body: str) -> ClassificationResult:
        """Call the LLM to classify the document."""
        try:
            prompt = self._build_prompt(title, body)
            response: LLMResponse = self._llm.chat(
                messages=[{"role": "user", "content": prompt}],
                system=_SYSTEM_PROMPT,
            )
            return self._parse_response(response)
        except Exception:
            logger.exception("AI classification failed; falling back to 'uncategorized'")
            return self._uncategorized_fallback()

    def _build_prompt(self, title: str, body: str) -> str:
        """Construct the classification prompt."""
        active_agents = self._registry.list_active()
        if active_agents:
            domain_lines = "\n".join(
                f"- {a.domain_id}: {a.description}" for a in active_agents
            )
        else:
            domain_lines = "(none yet — you will create the first domain)"

        content_preview = _truncate_to_tokens(body, max_tokens=500)

        return _CLASSIFICATION_TEMPLATE.format(
            existing_domains=domain_lines,
            title=title or "(untitled)",
            content_preview=content_preview,
        )

    def _parse_response(self, response: LLMResponse) -> ClassificationResult:
        """Parse the JSON response from the LLM into a ClassificationResult."""
        try:
            data = response.parse_json()
        except Exception:
            logger.warning("Failed to parse classifier JSON response; falling back")
            return self._uncategorized_fallback()

        domain_id = _sanitize_domain_id(data.get("domain_id", ""))
        if not domain_id:
            logger.warning("Empty domain_id from classifier; falling back")
            return self._uncategorized_fallback()

        return ClassificationResult(
            domain_id=domain_id,
            display_name=data.get("display_name", domain_id.replace("-", " ").title()),
            is_new_domain=bool(data.get("is_new_domain", True)),
            reasoning=data.get("reasoning", ""),
        )

    @staticmethod
    def _uncategorized_fallback() -> ClassificationResult:
        return ClassificationResult(
            domain_id="uncategorized",
            display_name="Uncategorized",
            is_new_domain=True,
            reasoning="Fallback: AI classification was unavailable",
        )
