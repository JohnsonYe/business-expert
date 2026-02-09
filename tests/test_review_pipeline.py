"""Tests for buz_expert.review.pipeline -- 5-stage review pipeline orchestration.

Covers:
- format_rich_output: produces terminal output from a ReviewReport without crashing
- Pipeline stage orchestration with all mocked dependencies
- Dependency injection of analyzer, router, knowledge_store, reviewer, verifier, synthesizer
- Empty segments result in an early-return empty report
"""

from __future__ import annotations

import json
from io import StringIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from rich.console import Console

from buz_expert.config import AppSettings
from buz_expert.models import (
    Chunk,
    CodeSegment,
    CostSummary,
    Dimension,
    DocType,
    DomainAssignment,
    DomainReviewResult,
    Finding,
    QueryResult,
    ReviewReport,
    ReviewSummary,
    RoutingResult,
    SegmentReview,
    SegmentType,
    Severity,
)
from buz_expert.review.pipeline import ReviewPipeline, format_rich_output
from conftest import MockAgentRegistry, MockLLMProvider


# ── Helpers ──────────────────────────────────────────────────────────


def _make_segment(name: str = "process_order") -> CodeSegment:
    """Create a minimal code segment for pipeline tests."""
    return CodeSegment(
        file_path="src/orders/processor.py",
        segment_type=SegmentType.FUNCTION,
        name=name,
        source_code=(
            "def process_order(order_id: str) -> dict:\n"
            '    """Process an order."""\n'
            "    total = compute_total(order_id)\n"
            "    return {'order_id': order_id, 'total': total}\n"
        ),
        start_line=1,
        end_line=4,
        is_new=True,
    )


def _make_finding(
    dimension: Dimension = Dimension.BUG_DETECTION,
    severity: Severity = Severity.MEDIUM,
    description: str = "Possible KeyError",
) -> Finding:
    return Finding(
        dimension=dimension,
        severity=severity,
        description=description,
        evidence="test evidence",
        suggestion="fix it",
    )


def _make_review_result(
    domain: str = "order-management",
    findings: list[Finding] | None = None,
) -> DomainReviewResult:
    if findings is None:
        findings = [_make_finding()]
    return DomainReviewResult(
        domain=domain,
        model_used="mock-model",
        alignment_score=0.85,
        findings=findings,
    )


def _make_sample_report() -> ReviewReport:
    """Create a fully populated ReviewReport for format_rich_output tests."""
    segment = _make_segment()
    findings = [
        Finding(
            dimension=Dimension.BUSINESS_REQUIREMENTS,
            severity=Severity.HIGH,
            description="Missing quantity validation",
            evidence="No check for quantity > 0",
            suggestion="Add validation",
            source_file="knowledge_base/order-processing.md",
            section_title="Order Processing",
            is_grounded=True,
        ),
        Finding(
            dimension=Dimension.CODING_STANDARDS,
            severity=Severity.LOW,
            description="Inconsistent naming convention",
            evidence="compute_total vs calculateTotal",
            suggestion="Use snake_case consistently",
            source_file="knowledge_base/coding-standards.md",
            section_title="Naming Conventions",
            is_grounded=True,
        ),
        Finding(
            dimension=Dimension.BUG_DETECTION,
            severity=Severity.MEDIUM,
            description="Possible KeyError on missing dict key",
            evidence="item['price']",
            suggestion="Use .get() with default",
        ),
        Finding(
            dimension=Dimension.SECURITY,
            severity=Severity.CRITICAL,
            description="SQL injection vulnerability",
            evidence="query = f'SELECT * FROM orders WHERE id={order_id}'",
            suggestion="Use parameterized queries",
        ),
    ]
    domain_review = DomainReviewResult(
        domain="order-management",
        model_used="mock-model",
        alignment_score=0.85,
        findings=findings,
    )
    segment_review = SegmentReview(
        segment=segment,
        domain_reviews=[domain_review],
        overall_score=0.85,
    )
    return ReviewReport(
        reviewed_path="src/orders/processor.py",
        review_mode="file",
        segment_reviews=[segment_review],
        summary=ReviewSummary(
            overall_alignment_score=0.85,
            risks_by_severity={
                "critical": 1,
                "high": 1,
                "medium": 1,
                "low": 1,
            },
            top_concerns=[
                "SQL injection vulnerability (CRITICAL)",
                "Missing quantity validation (HIGH)",
            ],
        ),
        cost=CostSummary(
            total_input_tokens=500,
            total_output_tokens=200,
            total_cost_usd=0.05,
            llm_calls=2,
            total_latency_ms=1500.0,
        ),
    )


def _make_settings() -> AppSettings:
    """Create test-friendly AppSettings."""
    return AppSettings(
        anthropic_api_key="test-key",
    )


# ── format_rich_output tests ─────────────────────────────────────────


class TestFormatRichOutput:
    """Test that format_rich_output produces terminal output without crashing."""

    def test_produces_output(self) -> None:
        """format_rich_output writes to the console without error."""
        report = _make_sample_report()
        string_io = StringIO()
        console = Console(file=string_io, force_terminal=True, width=120)

        # Should not raise any exception
        format_rich_output(report, console)

        output = string_io.getvalue()
        assert len(output) > 0

    def test_output_contains_path_and_mode(self) -> None:
        report = _make_sample_report()
        string_io = StringIO()
        console = Console(file=string_io, force_terminal=True, width=120)

        format_rich_output(report, console)

        output = string_io.getvalue()
        assert "processor.py" in output
        assert "file" in output

    def test_output_contains_segment_names(self) -> None:
        report = _make_sample_report()
        string_io = StringIO()
        console = Console(file=string_io, force_terminal=True, width=120)

        format_rich_output(report, console)

        output = string_io.getvalue()
        assert "process_order" in output

    def test_output_contains_severity_labels(self) -> None:
        report = _make_sample_report()
        string_io = StringIO()
        console = Console(file=string_io, force_terminal=True, width=120)

        format_rich_output(report, console)

        output = string_io.getvalue()
        assert "CRITICAL" in output
        assert "HIGH" in output

    def test_output_contains_summary_section(self) -> None:
        report = _make_sample_report()
        string_io = StringIO()
        console = Console(file=string_io, force_terminal=True, width=120)

        format_rich_output(report, console)

        output = string_io.getvalue()
        assert "Summary" in output
        assert "Alignment" in output

    def test_output_contains_cost_info(self) -> None:
        report = _make_sample_report()
        string_io = StringIO()
        console = Console(file=string_io, force_terminal=True, width=120)

        format_rich_output(report, console)

        output = string_io.getvalue()
        assert "Cost" in output
        assert "0.05" in output

    def test_empty_report_no_crash(self) -> None:
        """An empty report (no segment reviews) should not crash."""
        report = ReviewReport(
            reviewed_path="empty.py",
            review_mode="file",
            summary=ReviewSummary(),
            cost=CostSummary(),
        )
        string_io = StringIO()
        console = Console(file=string_io, force_terminal=True, width=120)

        format_rich_output(report, console)

        output = string_io.getvalue()
        assert "empty.py" in output

    def test_ungrounded_finding_shows_unverified(self) -> None:
        """Ungrounded findings with source_file show '(unverified)'."""
        finding = Finding(
            dimension=Dimension.BUSINESS_REQUIREMENTS,
            severity=Severity.HIGH,
            description="Hallucinated requirement",
            evidence="phantom reference",
            source_file="nonexistent.md",
            section_title="Fake Section",
            is_grounded=False,
        )
        domain_review = DomainReviewResult(
            domain="test",
            model_used="mock",
            alignment_score=0.5,
            findings=[finding],
        )
        segment_review = SegmentReview(
            segment=_make_segment(),
            domain_reviews=[domain_review],
            overall_score=0.5,
        )
        report = ReviewReport(
            reviewed_path="test.py",
            review_mode="file",
            segment_reviews=[segment_review],
            summary=ReviewSummary(
                overall_alignment_score=0.5,
                risks_by_severity={"critical": 0, "high": 1, "medium": 0, "low": 0},
                top_concerns=["Hallucinated requirement (HIGH)"],
            ),
            cost=CostSummary(),
        )
        string_io = StringIO()
        console = Console(file=string_io, force_terminal=True, width=120)

        format_rich_output(report, console)

        output = string_io.getvalue()
        assert "unverified" in output

    def test_no_findings_segment_shows_no_findings_message(self) -> None:
        """A segment with no domain reviews shows 'No findings' message."""
        segment_review = SegmentReview(
            segment=_make_segment(),
            domain_reviews=[],
            overall_score=0.0,
        )
        report = ReviewReport(
            reviewed_path="clean.py",
            review_mode="file",
            segment_reviews=[segment_review],
            summary=ReviewSummary(),
            cost=CostSummary(),
        )
        string_io = StringIO()
        console = Console(file=string_io, force_terminal=True, width=120)

        format_rich_output(report, console)

        output = string_io.getvalue()
        assert "No findings" in output


# ── Pipeline stage orchestration ─────────────────────────────────────


class TestPipelineOrchestration:
    """Test the full pipeline with all dependencies mocked via dependency injection."""

    def _make_pipeline(
        self,
        mock_llm: MockLLMProvider | None = None,
        mock_router_llm: MockLLMProvider | None = None,
        mock_registry: MockAgentRegistry | None = None,
        mock_store: MagicMock | None = None,
    ) -> ReviewPipeline:
        """Create a ReviewPipeline with mock dependencies."""
        llm = mock_llm or MockLLMProvider()
        router_llm = mock_router_llm or MockLLMProvider()
        registry = mock_registry or MockAgentRegistry()
        store = mock_store or MagicMock()
        settings = _make_settings()

        return ReviewPipeline(
            knowledge_store=store,
            registry=registry,
            llm=llm,
            router_llm=router_llm,
            settings=settings,
        )

    @patch("buz_expert.review.pipeline.ReviewPipeline._stage_parse")
    def test_no_segments_returns_empty_report(self, mock_parse: MagicMock) -> None:
        """When the analyzer finds no segments, an empty report is returned."""
        mock_parse.return_value = []

        pipeline = self._make_pipeline()
        report = pipeline.run("empty.py")

        assert report.reviewed_path == "empty.py"
        assert report.segment_reviews == []
        assert report.summary.overall_alignment_score == 0.0

    @patch("buz_expert.review.pipeline.ReviewPipeline._stage_parse")
    @patch("buz_expert.review.pipeline.ReviewPipeline._stage_route")
    def test_pipeline_returns_report_with_findings(
        self,
        mock_route: MagicMock,
        mock_parse: MagicMock,
    ) -> None:
        """Full pipeline produces a report with findings when segments are found."""
        segment = _make_segment()
        mock_parse.return_value = [segment]

        # Routing returns one domain assignment
        mock_route.return_value = [
            RoutingResult(
                segment=segment,
                assignments=[
                    DomainAssignment(
                        domain_id="order-management",
                        confidence=0.9,
                        review_types=["business_requirements", "bug_detection", "security"],
                    )
                ],
            )
        ]

        # Set up the LLM to return a review JSON
        review_json = json.dumps({
            "alignment_score": 0.85,
            "findings": [
                {
                    "dimension": "bug_detection",
                    "severity": "medium",
                    "description": "Possible KeyError",
                    "evidence": "item['price']",
                    "suggestion": "Use .get()",
                    "source_file": None,
                    "section_title": None,
                },
            ],
            "referenced_documents": [],
        })

        llm = MockLLMProvider(review_json)
        mock_store = MagicMock()
        mock_store.query.return_value = QueryResult(chunks=[], scores=[])

        pipeline = self._make_pipeline(mock_llm=llm, mock_store=mock_store)
        report = pipeline.run("src/orders/processor.py")

        assert report.reviewed_path == "src/orders/processor.py"
        assert len(report.segment_reviews) == 1
        assert report.cost.llm_calls >= 1

    @patch("buz_expert.review.pipeline.ReviewPipeline._stage_parse")
    @patch("buz_expert.review.pipeline.ReviewPipeline._stage_route")
    def test_pipeline_with_no_domain_assignments(
        self,
        mock_route: MagicMock,
        mock_parse: MagicMock,
    ) -> None:
        """When routing assigns no domains, pipeline still does a context-free review."""
        segment = _make_segment()
        mock_parse.return_value = [segment]

        # Routing returns no domain assignments (fallthrough to bug+security)
        mock_route.return_value = [
            RoutingResult(segment=segment, assignments=[])
        ]

        review_json = json.dumps({
            "alignment_score": 0.0,
            "findings": [
                {
                    "dimension": "bug_detection",
                    "severity": "low",
                    "description": "Minor issue",
                    "evidence": "code",
                    "suggestion": "Consider fixing",
                    "source_file": None,
                    "section_title": None,
                },
            ],
            "referenced_documents": [],
        })

        llm = MockLLMProvider(review_json)
        pipeline = self._make_pipeline(mock_llm=llm)
        report = pipeline.run("src/test.py")

        assert len(report.segment_reviews) == 1
        # Should have gotten a "general" domain review (no domain assignments)
        sr = report.segment_reviews[0]
        assert len(sr.domain_reviews) >= 1

    @patch("buz_expert.review.pipeline.ReviewPipeline._stage_parse")
    @patch("buz_expert.review.pipeline.ReviewPipeline._stage_route")
    def test_pipeline_with_context_retrieval(
        self,
        mock_route: MagicMock,
        mock_parse: MagicMock,
    ) -> None:
        """Pipeline retrieves context chunks from the knowledge store."""
        segment = _make_segment()
        mock_parse.return_value = [segment]

        mock_route.return_value = [
            RoutingResult(
                segment=segment,
                assignments=[
                    DomainAssignment(
                        domain_id="order-management",
                        confidence=0.9,
                        review_types=["business_requirements", "bug_detection"],
                    )
                ],
            )
        ]

        context_chunk = Chunk(
            chunk_id="ctx-001",
            content="All orders must validate quantities.",
            raw_content="Validate quantities.",
            domain="order-management",
            source_file="knowledge_base/order-processing.md",
            section_title="Order Processing",
            doc_type=DocType.REQUIREMENT,
        )

        review_json = json.dumps({
            "alignment_score": 0.80,
            "findings": [
                {
                    "dimension": "business_requirements",
                    "severity": "high",
                    "description": "Missing quantity validation",
                    "evidence": "No check for quantity > 0",
                    "suggestion": "Add validation",
                    "source_file": "knowledge_base/order-processing.md",
                    "section_title": "Order Processing",
                },
            ],
            "referenced_documents": [
                {
                    "source_file": "knowledge_base/order-processing.md",
                    "section_title": "Order Processing",
                    "domain": "order-management",
                }
            ],
        })

        llm = MockLLMProvider(review_json)
        mock_store = MagicMock()
        mock_store.query.return_value = QueryResult(
            chunks=[context_chunk],
            scores=[0.92],
        )

        pipeline = self._make_pipeline(mock_llm=llm, mock_store=mock_store)
        report = pipeline.run("src/orders/processor.py")

        # Knowledge store should have been queried
        mock_store.query.assert_called_once()
        assert len(report.segment_reviews) == 1

    @patch("buz_expert.review.pipeline.ReviewPipeline._stage_parse")
    @patch("buz_expert.review.pipeline.ReviewPipeline._stage_route")
    def test_pipeline_multiple_segments(
        self,
        mock_route: MagicMock,
        mock_parse: MagicMock,
    ) -> None:
        """Pipeline processes multiple segments independently."""
        segment_a = _make_segment(name="func_a")
        segment_b = _make_segment(name="func_b")
        mock_parse.return_value = [segment_a, segment_b]

        mock_route.return_value = [
            RoutingResult(segment=segment_a, assignments=[]),
            RoutingResult(segment=segment_b, assignments=[]),
        ]

        review_json = json.dumps({
            "alignment_score": 0.0,
            "findings": [],
            "referenced_documents": [],
        })

        llm = MockLLMProvider(review_json)
        pipeline = self._make_pipeline(mock_llm=llm)
        report = pipeline.run("src/")

        assert len(report.segment_reviews) == 2

    @patch("buz_expert.review.pipeline.ReviewPipeline._stage_parse")
    def test_pipeline_records_review_mode(self, mock_parse: MagicMock) -> None:
        """Pipeline records the review mode (file vs diff) in the report."""
        mock_parse.return_value = []

        pipeline = self._make_pipeline()

        file_report = pipeline.run("src/file.py", diff_mode=False)
        assert file_report.review_mode == "file"

    @patch("buz_expert.review.pipeline.ReviewPipeline._stage_parse")
    def test_pipeline_records_diff_mode(self, mock_parse: MagicMock) -> None:
        mock_parse.return_value = []

        pipeline = self._make_pipeline()

        diff_report = pipeline.run(".", diff_mode=True)
        assert diff_report.review_mode == "diff"

    @patch("buz_expert.review.pipeline.ReviewPipeline._stage_parse")
    @patch("buz_expert.review.pipeline.ReviewPipeline._stage_route")
    def test_pipeline_cost_tracking(
        self,
        mock_route: MagicMock,
        mock_parse: MagicMock,
    ) -> None:
        """Pipeline tracks LLM call count in the cost summary."""
        segment = _make_segment()
        mock_parse.return_value = [segment]

        mock_route.return_value = [
            RoutingResult(
                segment=segment,
                assignments=[
                    DomainAssignment(
                        domain_id="test",
                        confidence=0.9,
                        review_types=["bug_detection"],
                    )
                ],
            )
        ]

        review_json = json.dumps({
            "alignment_score": 0.0,
            "findings": [],
            "referenced_documents": [],
        })

        llm = MockLLMProvider(review_json)
        mock_store = MagicMock()
        mock_store.query.return_value = QueryResult(chunks=[], scores=[])

        pipeline = self._make_pipeline(mock_llm=llm, mock_store=mock_store)
        report = pipeline.run("src/test.py")

        assert report.cost.llm_calls >= 1
        assert report.cost.total_latency_ms > 0
