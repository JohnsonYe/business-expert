"""Shared data models used across the entire application."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ── Ingestion Models ──────────────────────────────────────────────


class DocType(str, Enum):
    REQUIREMENT = "requirement"
    DESIGN = "design"
    SPEC = "spec"
    INTEGRATION = "integration"
    STANDARD = "standard"
    UNKNOWN = "unknown"


class DocStatus(str, Enum):
    ACTIVE = "active"
    DEPRECATED = "deprecated"


class DocumentMetadata(BaseModel):
    title: str = ""
    domain: str | None = None  # Optional frontmatter override
    doc_type: DocType = DocType.UNKNOWN
    status: DocStatus = DocStatus.ACTIVE
    source_file: str = ""
    content_hash: str = ""


class ParsedDocument(BaseModel):
    metadata: DocumentMetadata
    body: str
    raw_frontmatter: dict[str, Any] = Field(default_factory=dict)


class ClassificationResult(BaseModel):
    domain_id: str
    display_name: str
    is_new_domain: bool
    reasoning: str


class Chunk(BaseModel):
    chunk_id: str
    content: str  # Structured/distilled content
    raw_content: str  # Original text preserved for audit
    domain: str
    source_file: str
    section_title: str
    doc_type: DocType = DocType.UNKNOWN
    version: int = 1
    ingested_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_metadata(self) -> dict[str, str]:
        return {
            "domain": self.domain,
            "source_file": self.source_file,
            "section_title": self.section_title,
            "doc_type": self.doc_type.value,
            "raw_content": self.raw_content,
            "version": str(self.version),
            "ingested_at": self.ingested_at,
        }


class UpsertResult(BaseModel):
    domain_id: str
    chunks_upserted: int
    chunks_deleted: int = 0


# ── Agent Registry Models ────────────────────────────────────────


class AgentStatus(str, Enum):
    ACTIVE = "ACTIVE"
    UPDATING = "UPDATING"
    RETIRED = "RETIRED"
    ERROR = "ERROR"


class AgentRegistration(BaseModel):
    domain_id: str
    display_name: str
    description: str = ""
    key_topics: list[str] = Field(default_factory=list)
    status: AgentStatus = AgentStatus.ACTIVE
    doc_count: int = 0
    chunk_count: int = 0
    total_tokens: int = 0
    version: int = 1
    content_hash: str = ""
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ── Review / Analysis Models ─────────────────────────────────────


class SegmentType(str, Enum):
    FUNCTION = "function"
    CLASS = "class"
    MODULE = "module"


class CodeSegment(BaseModel):
    file_path: str
    segment_type: SegmentType
    name: str
    source_code: str
    start_line: int
    end_line: int
    is_new: bool = False
    is_modified: bool = False


class DomainAssignment(BaseModel):
    domain_id: str
    confidence: float
    review_types: list[str] = Field(default_factory=list)


class RoutingResult(BaseModel):
    segment: CodeSegment
    assignments: list[DomainAssignment]


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Dimension(str, Enum):
    BUSINESS_REQUIREMENTS = "business_requirements"
    CODING_STANDARDS = "coding_standards"
    BUG_DETECTION = "bug_detection"
    SECURITY = "security"


class Finding(BaseModel):
    dimension: Dimension
    severity: Severity
    description: str
    evidence: str
    suggestion: str = ""
    source_file: str | None = None
    section_title: str | None = None
    is_grounded: bool = True


class DocumentReference(BaseModel):
    source_file: str
    section_title: str
    domain: str


class DomainReviewResult(BaseModel):
    domain: str
    model_used: str
    alignment_score: float = 0.0
    findings: list[Finding] = Field(default_factory=list)
    referenced_documents: list[DocumentReference] = Field(default_factory=list)


class CostSummary(BaseModel):
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    llm_calls: int = 0
    total_latency_ms: float = 0.0


class SegmentReview(BaseModel):
    segment: CodeSegment
    domain_reviews: list[DomainReviewResult] = Field(default_factory=list)
    overall_score: float = 0.0


class ReviewSummary(BaseModel):
    overall_alignment_score: float = 0.0
    risks_by_severity: dict[str, int] = Field(default_factory=dict)
    top_concerns: list[str] = Field(default_factory=list)


class ReviewReport(BaseModel):
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    reviewed_path: str = ""
    review_mode: str = "file"
    segment_reviews: list[SegmentReview] = Field(default_factory=list)
    summary: ReviewSummary = Field(default_factory=ReviewSummary)
    cost: CostSummary = Field(default_factory=CostSummary)


# ── Knowledge Store Models ────────────────────────────────────────


class QueryResult(BaseModel):
    chunks: list[Chunk] = Field(default_factory=list)
    scores: list[float] = Field(default_factory=list)


class DomainInfo(BaseModel):
    domain_id: str
    chunk_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)
