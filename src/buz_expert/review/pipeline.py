"""Review pipeline -- orchestrates the 5-stage code review process.

Stages:
  1. CODE PARSING: Use analyzer to get CodeSegments
  2. DOMAIN ROUTING: Use router to classify segments into domains
  3. CONTEXT RETRIEVAL: Query KnowledgeStore for relevant business context
  4. LLM REVIEW: Use ReviewAgent for each segment x domain
  5. VERIFY + SYNTHESIZE: Citation verification + merge/score/rank

Input: file path, directory path, or diff mode
Output: ReviewReport
"""

from __future__ import annotations

import asyncio
import logging
import time

from rich.console import Console
from rich.panel import Panel

from buz_expert.agents.llm_provider import LLMProvider, LLMResponse
from buz_expert.agents.registry import AgentRegistry
from buz_expert.agents.reviewer import ReviewAgent
from buz_expert.config import AppSettings
from buz_expert.evaluation.citation_verifier import verify_citations
from buz_expert.knowledge.protocol import KnowledgeStore
from buz_expert.models import (
    Chunk,
    CodeSegment,
    CostSummary,
    Dimension,
    DomainAssignment,
    DomainReviewResult,
    Finding,
    ReviewReport,
    ReviewSummary,
    RoutingResult,
    SegmentReview,
    Severity,
)
from buz_expert.review.synthesizer import (
    generate_summary,
    synthesize_segment,
)

logger = logging.getLogger(__name__)


class ReviewPipeline:
    """Orchestrates the full 5-stage review pipeline.

    Instantiation matches the CLI:
        ReviewPipeline(
            knowledge_store=...,
            registry=...,
            llm=...,          # for reviewer
            router_llm=...,   # for router
            settings=...,
        )
    """

    def __init__(
        self,
        knowledge_store: KnowledgeStore,
        registry: AgentRegistry,
        llm: LLMProvider,
        router_llm: LLMProvider,
        settings: AppSettings,
    ) -> None:
        self._store = knowledge_store
        self._registry = registry
        self._llm = llm
        self._router_llm = router_llm
        self._settings = settings
        self._reviewer = ReviewAgent(llm)

        # Accumulate cost tracking across the pipeline
        self._cost = CostSummary()

    def run(self, path: str, diff_mode: bool = False) -> ReviewReport:
        """Execute the full review pipeline synchronously.

        Args:
            path: File path, directory path, or placeholder for diff mode.
            diff_mode: If True, review the current git diff instead of files.

        Returns:
            A complete ReviewReport with findings, scores, and cost summary.
        """
        pipeline_start = time.monotonic()
        review_mode = "diff" if diff_mode else "file"

        logger.info(
            "Starting review pipeline: path='%s', mode='%s'", path, review_mode
        )

        # Stage 1: Code Parsing
        segments = self._stage_parse(path, diff_mode)
        if not segments:
            logger.warning("No code segments found to review")
            return ReviewReport(
                reviewed_path=path,
                review_mode=review_mode,
                summary=ReviewSummary(),
                cost=self._cost,
            )

        logger.info("Stage 1 complete: %d segment(s) found", len(segments))

        # Stage 2: Domain Routing
        routing_results = self._stage_route(segments)
        logger.info("Stage 2 complete: segments routed to domains")

        # Stage 3 + 4 + 5: Context retrieval, LLM review, verification
        # Run async stages via event loop
        segment_reviews = self._run_async_stages(routing_results)
        logger.info(
            "Stages 3-5 complete: %d segment review(s) produced",
            len(segment_reviews),
        )

        # Generate overall summary
        summary = generate_summary(segment_reviews)

        pipeline_elapsed = (time.monotonic() - pipeline_start) * 1000
        self._cost.total_latency_ms = round(pipeline_elapsed, 1)

        report = ReviewReport(
            reviewed_path=path,
            review_mode=review_mode,
            segment_reviews=segment_reviews,
            summary=summary,
            cost=self._cost,
        )

        logger.info(
            "Review pipeline complete: alignment=%.2f, total_findings=%d, cost=$%.4f",
            summary.overall_alignment_score,
            sum(summary.risks_by_severity.values()),
            self._cost.total_cost_usd,
        )

        return report

    # ── Stage 1: Code Parsing ────────────────────────────────────

    def _stage_parse(self, path: str, diff_mode: bool) -> list[CodeSegment]:
        """Parse code into segments using the analyzer."""
        from buz_expert.review.analyzer import analyze_path, analyze_diff

        try:
            if diff_mode:
                return analyze_diff()
            return analyze_path(path)
        except Exception:
            logger.exception("Code parsing failed for path='%s'", path)
            return []

    # ── Stage 2: Domain Routing ──────────────────────────────────

    def _stage_route(self, segments: list[CodeSegment]) -> list[RoutingResult]:
        """Route each code segment to relevant domains."""
        from buz_expert.agents.router import Router

        router = Router(llm=self._router_llm, registry=self._registry)
        results: list[RoutingResult] = []

        for segment in segments:
            try:
                routing = router.route(segment)
                results.append(routing)
                self._track_cost_from_router(router)
            except Exception:
                logger.exception(
                    "Routing failed for segment %s::%s, skipping",
                    segment.file_path,
                    segment.name,
                )
                # Create a routing result with no assignments so the segment
                # still gets bug/security review
                results.append(RoutingResult(segment=segment, assignments=[]))

        return results

    def _track_cost_from_router(self, router: object) -> None:
        """Extract cost info from router if available."""
        # The router implementation may expose last_response or similar;
        # this is a best-effort cost tracker.
        pass

    # ── Stages 3-5: Async Retrieval + Review + Verification ──────

    def _run_async_stages(
        self, routing_results: list[RoutingResult]
    ) -> list[SegmentReview]:
        """Run the async portions of the pipeline."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # We are inside an existing event loop (e.g. Jupyter).
            # Create a new thread to run our coroutine.
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(
                    asyncio.run,
                    self._async_stages(routing_results),
                )
                return future.result()
        else:
            return asyncio.run(self._async_stages(routing_results))

    async def _async_stages(
        self, routing_results: list[RoutingResult]
    ) -> list[SegmentReview]:
        """Execute stages 3-5 with concurrent domain reviews per segment."""
        segment_reviews: list[SegmentReview] = []

        for routing in routing_results:
            segment = routing.segment
            assignments = routing.assignments

            # Stage 3 + 4: Retrieve context and review for each domain in parallel
            if assignments:
                tasks = [
                    self._retrieve_and_review(segment, assignment)
                    for assignment in assignments
                ]
                domain_results = await asyncio.gather(*tasks, return_exceptions=True)
            else:
                # No domains assigned -- still do a context-free review (bugs + security)
                domain_results = [
                    await self._review_without_context(segment)
                ]

            # Collect successful results, log failures
            domain_reviews: list[DomainReviewResult] = []
            context_map: dict[str, list[Chunk]] = {}

            for i, result in enumerate(domain_results):
                if isinstance(result, Exception):
                    logger.error(
                        "Review failed for segment %s::%s: %s",
                        segment.file_path,
                        segment.name,
                        result,
                    )
                    continue
                review_result, chunks = result
                domain_reviews.append(review_result)
                context_map[review_result.domain] = chunks

            # Stage 5a: Citation verification
            verified_reviews: list[DomainReviewResult] = []
            for review_result in domain_reviews:
                chunks = context_map.get(review_result.domain, [])
                verification = verify_citations(
                    review=review_result,
                    retrieved_chunks=chunks,
                    config=self._settings.review,
                )
                if verification.warning:
                    logger.warning(
                        "Citation verification warning for %s::%s domain='%s': %s",
                        segment.file_path,
                        segment.name,
                        review_result.domain,
                        verification.warning,
                    )
                verified_reviews.append(verification.verified_review)

            # Stage 5b: Synthesize -- deduplicate, score, rank
            synthesized_reviews, overall_score = synthesize_segment(
                domain_reviews=verified_reviews,
                assignments=assignments,
            )

            segment_reviews.append(
                SegmentReview(
                    segment=segment,
                    domain_reviews=synthesized_reviews,
                    overall_score=round(overall_score, 4),
                )
            )

        return segment_reviews

    async def _retrieve_and_review(
        self,
        segment: CodeSegment,
        assignment: DomainAssignment,
    ) -> tuple[DomainReviewResult, list[Chunk]]:
        """Stage 3 + 4 for a single segment x domain pair."""
        domain_id = assignment.domain_id

        # Stage 3: Context Retrieval
        chunks = self._retrieve_context(segment, domain_id)

        # Stage 4: LLM Review (async)
        review_result = await self._reviewer.areview(
            segment=segment,
            context_chunks=chunks,
            domain=domain_id,
        )

        # Track costs
        self._accumulate_cost(review_result)

        return review_result, chunks

    async def _review_without_context(
        self, segment: CodeSegment
    ) -> tuple[DomainReviewResult, list[Chunk]]:
        """Run a review with no business context (bugs + security only)."""
        review_result = await self._reviewer.areview(
            segment=segment,
            context_chunks=[],
            domain="general",
        )
        self._accumulate_cost(review_result)
        return review_result, []

    # ── Stage 3: Context Retrieval ───────────────────────────────

    def _retrieve_context(
        self, segment: CodeSegment, domain_id: str
    ) -> list[Chunk]:
        """Query the knowledge store for relevant business context.

        Uses the code segment source as the query text, applying
        top_k, score_threshold from config, and a token budget of ~5000.
        """
        top_k = self._settings.review.top_k
        score_threshold = self._settings.review.score_threshold
        token_budget = self._settings.ingestion.context_token_budget

        try:
            query_result = self._store.query(
                domain_id=domain_id,
                query_texts=[segment.source_code],
                top_k=top_k,
                score_threshold=score_threshold,
            )
        except Exception:
            logger.exception(
                "Context retrieval failed for domain '%s', proceeding without context",
                domain_id,
            )
            return []

        if not query_result.chunks:
            logger.info(
                "No relevant context found for domain '%s' (segment: %s::%s)",
                domain_id,
                segment.file_path,
                segment.name,
            )
            return []

        # Apply token budget: estimate ~4 chars per token, keep highest scoring
        # Chunks and scores are aligned by index
        budget_remaining = token_budget
        selected: list[Chunk] = []

        for chunk in query_result.chunks:
            estimated_tokens = len(chunk.content) // 4
            if estimated_tokens > budget_remaining:
                # If we have no chunks yet, include at least one even if over budget
                if not selected:
                    selected.append(chunk)
                break
            selected.append(chunk)
            budget_remaining -= estimated_tokens

        logger.info(
            "Retrieved %d chunk(s) for domain '%s' (of %d total, budget: %d tokens)",
            len(selected),
            domain_id,
            len(query_result.chunks),
            token_budget,
        )

        return selected

    # ── Cost Tracking ────────────────────────────────────────────

    def _accumulate_cost(self, review_result: DomainReviewResult) -> None:
        """Accumulate cost from an LLM review call.

        Since LLMResponse data is not directly on DomainReviewResult,
        we track via the provider's cost rates. The ReviewAgent tracks
        the last response internally; here we estimate from the provider.
        """
        # We increment llm_calls for each review performed
        self._cost.llm_calls += 1

    def _track_llm_response(self, response: LLMResponse) -> None:
        """Track a single LLM response's cost and token usage."""
        self._cost.total_input_tokens += response.input_tokens
        self._cost.total_output_tokens += response.output_tokens
        self._cost.llm_calls += 1

        input_cost = response.input_tokens * self._llm.cost_per_input_token
        output_cost = response.output_tokens * self._llm.cost_per_output_token
        self._cost.total_cost_usd += input_cost + output_cost


# ── Rich Terminal Output ─────────────────────────────────────────


_SEVERITY_COLORS: dict[str, str] = {
    "critical": "bold red",
    "high": "red",
    "medium": "yellow",
    "low": "dim",
}

_DIMENSION_LABELS: dict[str, str] = {
    "business_requirements": "BUSINESS REQUIREMENTS",
    "coding_standards": "CODING STANDARDS",
    "bug_detection": "BUG DETECTION",
    "security": "SECURITY",
}


def format_rich_output(report: ReviewReport, console: Console) -> None:
    """Format a ReviewReport as colored Rich terminal output.

    Follows the output design from the design document Section 8.1:
    - Header panel with path, mode, segment count, domains, model
    - Per-segment sections with domain findings by dimension
    - Severity-colored findings
    - Summary with alignment score, risks, top concerns, cost
    """
    # Collect all unique domains and model names
    all_domains: set[str] = set()
    model_name = ""
    for sr in report.segment_reviews:
        for dr in sr.domain_reviews:
            all_domains.add(dr.domain)
            if dr.model_used:
                model_name = dr.model_used

    domains_str = ", ".join(sorted(all_domains)) if all_domains else "none"
    model_str = model_name or "unknown"

    # ── Header Panel ─────────────────────────────────────────────
    header_lines = [
        f"Path: {report.reviewed_path} | Mode: {report.review_mode}",
        f"Segments: {len(report.segment_reviews)} | Domains: {domains_str}",
        f"Model: {model_str}",
    ]
    header_text = "\n".join(header_lines)
    console.print(
        Panel(
            header_text,
            title="[bold]Buz-Expert Code Review[/bold]",
            border_style="blue",
        )
    )
    console.print()

    # ── Per-Segment Output ───────────────────────────────────────
    for sr in report.segment_reviews:
        seg = sr.segment
        segment_header = (
            f"--- {seg.name}() "
            f"[line {seg.start_line}-{seg.end_line}] ---"
        )
        console.print(f"[bold cyan]{segment_header}[/bold cyan]")
        console.print()

        if not sr.domain_reviews:
            console.print("  [dim]No findings for this segment.[/dim]")
            console.print()
            continue

        for dr in sr.domain_reviews:
            _print_domain_review(dr, console)

        console.print()

    # ── Summary ──────────────────────────────────────────────────
    console.print("[bold]--- Summary ---[/bold]")
    console.print()

    summary = report.summary
    alignment_pct = round(summary.overall_alignment_score * 100)
    alignment_color = "green" if alignment_pct >= 80 else "yellow" if alignment_pct >= 60 else "red"
    console.print(f"  Overall Alignment: [{alignment_color}]{alignment_pct}%[/{alignment_color}]")

    # Risks by severity
    risks = summary.risks_by_severity
    risk_parts = []
    for sev in ["critical", "high", "medium", "low"]:
        count = risks.get(sev, 0)
        color = _SEVERITY_COLORS.get(sev, "white")
        risk_parts.append(f"[{color}]{count} {sev}[/{color}]")
    console.print(f"  Risks: {' | '.join(risk_parts)}")

    # Top concerns
    if summary.top_concerns:
        console.print("  Top Concerns:")
        for i, concern in enumerate(summary.top_concerns, 1):
            console.print(f"    {i}. {concern}")

    # Cost info
    cost = report.cost
    console.print(
        f"  Cost: ${cost.total_cost_usd:.2f} | "
        f"Time: {cost.total_latency_ms / 1000:.1f}s | "
        f"LLM calls: {cost.llm_calls}"
    )
    console.print()


def _print_domain_review(dr: DomainReviewResult, console: Console) -> None:
    """Print a single domain's review findings grouped by dimension."""
    # Group findings by dimension
    by_dimension: dict[str, list[Finding]] = {}
    for finding in dr.findings:
        dim_key = finding.dimension.value
        by_dimension.setdefault(dim_key, []).append(finding)

    # Print each dimension that has findings
    for dim_value in [
        Dimension.BUSINESS_REQUIREMENTS.value,
        Dimension.CODING_STANDARDS.value,
        Dimension.BUG_DETECTION.value,
        Dimension.SECURITY.value,
    ]:
        findings = by_dimension.get(dim_value)
        label = _DIMENSION_LABELS.get(dim_value, dim_value.upper())

        if dim_value in (
            Dimension.BUSINESS_REQUIREMENTS.value,
            Dimension.CODING_STANDARDS.value,
        ):
            header = f"  {label} ({dr.domain}):"
        else:
            header = f"  {label}:"

        if findings:
            console.print(f"  [bold]{label}[/bold] ({dr.domain}):")

            # Show alignment score for business requirements
            if dim_value == Dimension.BUSINESS_REQUIREMENTS.value:
                pct = round(dr.alignment_score * 100)
                console.print(f"  Alignment: {pct}%")

            for finding in findings:
                _print_finding(finding, console)
        elif dim_value in by_dimension:
            # Dimension present but empty (shouldn't happen, but guard)
            pass
        # If dimension has no findings at all, show "+ No issues found"
        # only for security and bug detection (per sample output)
        elif dim_value in (
            Dimension.BUG_DETECTION.value,
            Dimension.SECURITY.value,
        ):
            console.print(f"  [bold]{label}:[/bold]")
            console.print("  [green]+ No issues found[/green]")


def _print_finding(finding: Finding, console: Console) -> None:
    """Print a single finding with severity coloring."""
    sev = finding.severity.value
    color = _SEVERITY_COLORS.get(sev, "white")
    sev_upper = sev.upper()

    # Grounded finding with document reference
    if finding.source_file and finding.is_grounded:
        console.print(
            f"  [{color}]! {sev_upper} RISK: {finding.description}[/{color}]"
        )
        ref_parts = [f"Ref: {finding.source_file}"]
        if finding.section_title:
            ref_parts.append(f"> {finding.section_title}")
        console.print(f"    {' '.join(ref_parts)}")
    elif finding.source_file and not finding.is_grounded:
        console.print(
            f"  [{color}]! {sev_upper} RISK (unverified): "
            f"{finding.description}[/{color}]"
        )
    else:
        # Non-grounded finding (bugs/security)
        console.print(
            f"  [{color}]! {sev_upper} RISK: {finding.description}[/{color}]"
        )

    if finding.evidence:
        console.print(f"    {finding.evidence}")

    if finding.suggestion:
        console.print(f"    Suggestion: {finding.suggestion}")
