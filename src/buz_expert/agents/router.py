"""Domain router agent -- classifies code segments into business domains.

Uses an LLM (Claude via LLMProvider) to analyze code signals and assign
each CodeSegment to one or more domains from the AgentRegistry.  Handles
confidence thresholds, fallback queries, and review-type classification.
"""

from __future__ import annotations

import ast
import json
import logging
import re
from typing import Any

from buz_expert.agents.llm_provider import LLMProvider, LLMResponse
from buz_expert.agents.registry import AgentRegistry
from buz_expert.models import (
    AgentRegistration,
    CodeSegment,
    DomainAssignment,
    RoutingResult,
)

logger = logging.getLogger(__name__)

# Confidence threshold for accepting a domain assignment.
_HIGH_CONFIDENCE = 0.7

# Domain IDs that indicate a coding-standards knowledge base.
_CODING_STANDARDS_DOMAIN_IDS = frozenset({
    "coding-standards",
    "coding_standards",
    "code-standards",
    "code_standards",
    "python-conventions",
    "python_conventions",
    "style-guide",
    "style_guide",
})


# ── Public API ───────────────────────────────────────────────────


class DomainRouter:
    """Routes code segments to business domains using LLM classification."""

    def __init__(self, llm: LLMProvider, registry: AgentRegistry) -> None:
        self._llm = llm
        self._registry = registry

    def route(self, segment: CodeSegment) -> RoutingResult:
        """Classify a single code segment and return routing assignments.

        Logic:
          1. Extract signals from the code.
          2. Ask the LLM to score every active domain.
          3. If any domain >= 0.7 confidence, route there.
          4. If none reach 0.7, run a fallback query with the top-3 domains.
          5. Assign review_types to each accepted domain.
        """
        active_agents = self._registry.list_active()
        if not active_agents:
            logger.warning("No active domains in registry. Returning empty routing.")
            return RoutingResult(segment=segment, assignments=[])

        signals = _extract_signals(segment)
        raw_assignments = self._classify(segment, signals, active_agents)

        # Determine accepted assignments based on confidence.
        accepted = [a for a in raw_assignments if a["confidence"] >= _HIGH_CONFIDENCE]

        if not accepted:
            # Fallback: re-query with only the top-3 candidates using more context.
            top3 = sorted(raw_assignments, key=lambda a: a["confidence"], reverse=True)[:3]
            top3_ids = {a["domain_id"] for a in top3}
            top3_agents = [ag for ag in active_agents if ag.domain_id in top3_ids]
            if top3_agents:
                fallback_assignments = self._classify_fallback(segment, signals, top3_agents)
                accepted = [a for a in fallback_assignments if a["confidence"] >= _HIGH_CONFIDENCE]
                if not accepted:
                    # Still nothing above threshold -- take the single best candidate.
                    best = max(fallback_assignments, key=lambda a: a["confidence"], default=None)
                    if best:
                        accepted = [best]

        # Build final DomainAssignment objects with review_types.
        has_coding_standards = _has_coding_standards_domain(active_agents)
        domain_assignments = [
            _build_assignment(a, has_coding_standards)
            for a in accepted
        ]

        return RoutingResult(segment=segment, assignments=domain_assignments)

    async def aroute(self, segment: CodeSegment) -> RoutingResult:
        """Async variant of :meth:`route`."""
        active_agents = self._registry.list_active()
        if not active_agents:
            logger.warning("No active domains in registry. Returning empty routing.")
            return RoutingResult(segment=segment, assignments=[])

        signals = _extract_signals(segment)
        raw_assignments = await self._aclassify(segment, signals, active_agents)

        accepted = [a for a in raw_assignments if a["confidence"] >= _HIGH_CONFIDENCE]

        if not accepted:
            top3 = sorted(raw_assignments, key=lambda a: a["confidence"], reverse=True)[:3]
            top3_ids = {a["domain_id"] for a in top3}
            top3_agents = [ag for ag in active_agents if ag.domain_id in top3_ids]
            if top3_agents:
                fallback_assignments = await self._aclassify_fallback(segment, signals, top3_agents)
                accepted = [a for a in fallback_assignments if a["confidence"] >= _HIGH_CONFIDENCE]
                if not accepted:
                    best = max(fallback_assignments, key=lambda a: a["confidence"], default=None)
                    if best:
                        accepted = [best]

        has_coding_standards = _has_coding_standards_domain(active_agents)
        domain_assignments = [
            _build_assignment(a, has_coding_standards)
            for a in accepted
        ]

        return RoutingResult(segment=segment, assignments=domain_assignments)

    # ── LLM classification (sync) ────────────────────────────────

    def _classify(
        self,
        segment: CodeSegment,
        signals: dict[str, Any],
        agents: list[AgentRegistration],
    ) -> list[dict[str, Any]]:
        """Ask the LLM to score every domain for this segment."""
        system_prompt = _build_system_prompt()
        user_prompt = _build_classification_prompt(segment, signals, agents)

        response = self._llm.chat(
            messages=[{"role": "user", "content": user_prompt}],
            system=system_prompt,
        )
        return _parse_classification_response(response, agents)

    def _classify_fallback(
        self,
        segment: CodeSegment,
        signals: dict[str, Any],
        agents: list[AgentRegistration],
    ) -> list[dict[str, Any]]:
        """Fallback classification with fewer domains and more code context."""
        system_prompt = _build_system_prompt()
        user_prompt = _build_fallback_prompt(segment, signals, agents)

        response = self._llm.chat(
            messages=[{"role": "user", "content": user_prompt}],
            system=system_prompt,
        )
        return _parse_classification_response(response, agents)

    # ── LLM classification (async) ───────────────────────────────

    async def _aclassify(
        self,
        segment: CodeSegment,
        signals: dict[str, Any],
        agents: list[AgentRegistration],
    ) -> list[dict[str, Any]]:
        system_prompt = _build_system_prompt()
        user_prompt = _build_classification_prompt(segment, signals, agents)

        response = await self._llm.achat(
            messages=[{"role": "user", "content": user_prompt}],
            system=system_prompt,
        )
        return _parse_classification_response(response, agents)

    async def _aclassify_fallback(
        self,
        segment: CodeSegment,
        signals: dict[str, Any],
        agents: list[AgentRegistration],
    ) -> list[dict[str, Any]]:
        system_prompt = _build_system_prompt()
        user_prompt = _build_fallback_prompt(segment, signals, agents)

        response = await self._llm.achat(
            messages=[{"role": "user", "content": user_prompt}],
            system=system_prompt,
        )
        return _parse_classification_response(response, agents)


# ── Signal extraction ────────────────────────────────────────────


def _extract_signals(segment: CodeSegment) -> dict[str, Any]:
    """Pull classification-relevant signals from the code segment.

    Signals:
    - function/class name
    - import statements
    - API calls (function calls in the form ``module.func()``)
    - variable names
    - docstrings
    - file path components
    """
    source = segment.source_code
    lines = source.splitlines()

    # Imports
    imports: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            imports.append(stripped)

    # Docstring: first string literal in the body.
    docstring = _extract_docstring(source)

    # API-style calls: patterns like ``some_module.some_func(``
    api_calls = re.findall(r"(\w+(?:\.\w+)+)\s*\(", source)
    # Deduplicate while preserving order.
    seen: set[str] = set()
    unique_api_calls: list[str] = []
    for call in api_calls:
        if call not in seen:
            seen.add(call)
            unique_api_calls.append(call)

    # Variable names from assignments (left-hand side of ``=``).
    variable_names: list[str] = []
    for line in lines:
        stripped = line.strip()
        # Simple assignment: ``var = ...`` or ``self.var = ...``
        match = re.match(r"^(self\.)?(\w+)\s*[=:]", stripped)
        if match and not stripped.startswith(("import ", "from ", "def ", "class ", "#")):
            variable_names.append(match.group(2))

    # File path components (split on path separators, drop extension).
    path_parts = [
        p for p in re.split(r"[/\\]", segment.file_path)
        if p and p != ".py" and not p.startswith(".")
    ]

    return {
        "name": segment.name,
        "segment_type": segment.segment_type.value,
        "file_path": segment.file_path,
        "path_parts": path_parts,
        "imports": imports[:20],  # Cap to avoid huge prompts.
        "docstring": (docstring or "")[:500],
        "api_calls": unique_api_calls[:20],
        "variable_names": list(dict.fromkeys(variable_names))[:20],
    }


def _extract_docstring(source: str) -> str | None:
    """Extract the docstring from a function or class source snippet."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            doc = ast.get_docstring(node)
            if doc:
                return doc
    return None


# ── Prompt building ──────────────────────────────────────────────


def _build_system_prompt() -> str:
    return (
        "You are a domain routing agent for a code review system. "
        "Your job is to analyze a code segment and determine which business "
        "domain(s) it belongs to. You must respond ONLY with valid JSON, "
        "no markdown fences, no commentary."
    )


def _build_classification_prompt(
    segment: CodeSegment,
    signals: dict[str, Any],
    agents: list[AgentRegistration],
) -> str:
    """Build the main classification prompt."""
    domains_text = _format_domain_list(agents)
    signals_text = _format_signals(signals)

    return f"""\
Classify the following code segment into one or more business domains.

AVAILABLE DOMAINS:
{domains_text}

CODE SIGNALS:
{signals_text}

CODE ({segment.segment_type.value}: {segment.name}, file: {segment.file_path}):
```python
{segment.source_code[:3000]}
```

For EACH domain, assign a confidence score between 0.0 and 1.0.
- 1.0 = clearly belongs to this domain
- 0.7+ = likely belongs
- 0.3-0.7 = possibly related
- <0.3 = unlikely

Respond as a JSON array of objects. Include ALL domains, even low-confidence ones:
[
  {{"domain_id": "...", "confidence": 0.85, "reasoning": "..."}},
  ...
]"""


def _build_fallback_prompt(
    segment: CodeSegment,
    signals: dict[str, Any],
    agents: list[AgentRegistration],
) -> str:
    """Build a fallback prompt with fewer domains and the full code for better matching."""
    domains_text = _format_domain_list(agents, verbose=True)
    signals_text = _format_signals(signals)

    return f"""\
The initial classification was uncertain. Re-analyze this code segment against \
these candidate domains with careful attention to detail.

CANDIDATE DOMAINS (with descriptions and key topics):
{domains_text}

CODE SIGNALS:
{signals_text}

FULL CODE ({segment.segment_type.value}: {segment.name}, file: {segment.file_path}):
```python
{segment.source_code[:5000]}
```

For each domain, assign a confidence score between 0.0 and 1.0.
Consider: function names, imports, API calls, variable names, docstrings, \
and file path when determining relevance.

Respond as a JSON array:
[
  {{"domain_id": "...", "confidence": 0.85, "reasoning": "..."}},
  ...
]"""


def _format_domain_list(agents: list[AgentRegistration], verbose: bool = False) -> str:
    """Format agent registrations into a readable list for the prompt."""
    lines: list[str] = []
    for ag in agents:
        if verbose:
            topics = ", ".join(ag.key_topics) if ag.key_topics else "none listed"
            lines.append(
                f"- {ag.domain_id}: {ag.display_name}\n"
                f"  Description: {ag.description}\n"
                f"  Key topics: {topics}"
            )
        else:
            desc = f" -- {ag.description}" if ag.description else ""
            topics = f" (topics: {', '.join(ag.key_topics)})" if ag.key_topics else ""
            lines.append(f"- {ag.domain_id}: {ag.display_name}{desc}{topics}")
    return "\n".join(lines)


def _format_signals(signals: dict[str, Any]) -> str:
    """Format extracted signals into a readable string for the prompt."""
    parts: list[str] = []
    parts.append(f"Name: {signals['name']} ({signals['segment_type']})")
    parts.append(f"File path: {signals['file_path']}")

    if signals["path_parts"]:
        parts.append(f"Path components: {', '.join(signals['path_parts'])}")
    if signals["imports"]:
        parts.append(f"Imports: {'; '.join(signals['imports'])}")
    if signals["docstring"]:
        parts.append(f"Docstring: {signals['docstring']}")
    if signals["api_calls"]:
        parts.append(f"API calls: {', '.join(signals['api_calls'])}")
    if signals["variable_names"]:
        parts.append(f"Variables: {', '.join(signals['variable_names'])}")

    return "\n".join(parts)


# ── Response parsing ─────────────────────────────────────────────


def _parse_classification_response(
    response: LLMResponse,
    agents: list[AgentRegistration],
) -> list[dict[str, Any]]:
    """Parse the LLM JSON response into a list of assignment dicts.

    Each dict has keys: ``domain_id``, ``confidence``, ``reasoning``.
    """
    valid_domain_ids = {ag.domain_id for ag in agents}

    try:
        data = response.parse_json()
    except (json.JSONDecodeError, ValueError):
        # Try to extract JSON array from the response text.
        data = _extract_json_array(response.content)

    if not isinstance(data, list):
        logger.warning("LLM response is not a JSON array. Got: %s", type(data).__name__)
        return []

    assignments: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        domain_id = item.get("domain_id", "")
        confidence = item.get("confidence", 0.0)

        # Validate domain_id exists in our registry.
        if domain_id not in valid_domain_ids:
            logger.debug("Ignoring unknown domain_id from LLM: %s", domain_id)
            continue

        # Clamp confidence to [0, 1].
        confidence = max(0.0, min(1.0, float(confidence)))

        assignments.append({
            "domain_id": domain_id,
            "confidence": confidence,
            "reasoning": item.get("reasoning", ""),
        })

    return assignments


def _extract_json_array(text: str) -> list[Any]:
    """Attempt to find and parse a JSON array from possibly messy LLM output."""
    # Strip markdown code fences.
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [ln for ln in lines[1:] if ln.strip() != "```"]
        text = "\n".join(lines)

    # Find the first '[' and last ']'.
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass

    logger.warning("Could not extract JSON array from LLM response.")
    return []


# ── Review-type assignment ───────────────────────────────────────


def _build_assignment(
    raw: dict[str, Any],
    has_coding_standards: bool,
) -> DomainAssignment:
    """Convert a raw assignment dict into a DomainAssignment with review_types."""
    domain_id = raw["domain_id"]
    confidence = raw["confidence"]

    review_types: list[str] = []

    # Bug detection and security are always included.
    review_types.append("bug_detection")
    review_types.append("security")

    # Business requirements: only if the domain is a genuine business domain
    # (not a coding-standards domain).
    is_standards_domain = domain_id.lower().replace("-", "_") in _CODING_STANDARDS_DOMAIN_IDS
    if not is_standards_domain:
        review_types.insert(0, "business_requirements")

    # Coding standards: if a coding-standards domain exists in the registry.
    if has_coding_standards:
        # Insert after business_requirements (if present) but before bug/security.
        insert_idx = 1 if "business_requirements" in review_types else 0
        review_types.insert(insert_idx, "coding_standards")

    return DomainAssignment(
        domain_id=domain_id,
        confidence=confidence,
        review_types=review_types,
    )


def _has_coding_standards_domain(agents: list[AgentRegistration]) -> bool:
    """Check whether any active agent represents a coding-standards domain."""
    for ag in agents:
        if ag.domain_id.lower().replace("-", "_") in _CODING_STANDARDS_DOMAIN_IDS:
            return True
    return False
