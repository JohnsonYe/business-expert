# Buz-Expert: System Design Document (v2)

## Context

**Problem**: Code reviews today only check code quality — they don't verify whether code meets business requirements, aligns with business goals, correctly integrates with other systems, or follows company-specific coding standards.

**Solution**: An AI code reviewer that ingests business knowledge (requirements, system designs, goals, coding standards) and reviews code against that business context — covering business alignment, coding standards, bug detection, and security.

**MVP Scope**: CLI tool that (1) ingests markdown business docs via AI preprocessing into a vector store, (2) analyzes Python code changes, and (3) produces comprehensive review feedback grounded in business knowledge.

**Key Design Decisions (from brainstorming):**

| Decision | Choice |
|----------|--------|
| MVP scope | Full pipeline: ingestion → routing → domain agents → review → evaluation |
| Review coverage | Business alignment + coding standards + bugs + security |
| LLM | Claude Opus 4.6 for all tasks (MVP). Thin abstraction for future model swapping. |
| Isolation | Data-layer only. Agents are stateless code; isolation comes from separate vector collections. |
| Domain naming | AI auto-classifies documents into domains. No manual folder organization required. |
| Knowledge preprocessing | AI distills raw docs into structured, token-efficient format before storing. |
| Conflict handling | Contradictions surface at review time, not ingestion time. |
| Deployment | Single-tenant local (MVP). Design supports future multi-tenant SaaS and self-hosted. |

---

## 1. High-Level Architecture

The system has exactly two modes of operation:

```mermaid
flowchart TB
    subgraph "MODE 1: INGEST (run occasionally)"
        DOCS[/"Markdown Business Docs<br/>(drop anywhere in knowledge_base/)"/]
        PARSE["Parse + Extract<br/>Frontmatter"]
        CLASSIFY["AI Classifier<br/>(Claude Opus):<br/>Assigns domain"]
        PREPROCESS["AI Preprocessor<br/>(Claude Opus):<br/>Distill into structured<br/>knowledge"]
        EMBED["Embed<br/>(sentence-transformers)"]
        STORE[("ChromaDB<br/>per-domain<br/>collections")]
        REGISTRY[("Agent Registry<br/>domain descriptions,<br/>topics, stats")]
        VALIDATE["Auto-Validate<br/>retrieval quality"]

        DOCS --> PARSE --> CLASSIFY --> PREPROCESS --> EMBED --> STORE
        CLASSIFY --> REGISTRY
        STORE --> VALIDATE
    end

    subgraph "MODE 2: REVIEW (run on every code change)"
        CODE[/"Python Code / Git Diff"/]
        AST["Parse AST<br/>Extract Segments"]
        ROUTE["Router Agent<br/>(Claude Opus):<br/>Classify domain(s)"]
        RETRIEVE["Retrieve Business<br/>Context from ChromaDB"]
        REVIEW_LLM["Review Agent<br/>(Claude Opus):<br/>4-dimension review"]
        SYNTH["Synthesizer:<br/>Merge, score, rank"]
        OUTPUT["Rich Terminal Output<br/>or JSON"]

        CODE --> AST --> ROUTE
        ROUTE --> RETRIEVE
        RETRIEVE --> REVIEW_LLM
        REVIEW_LLM --> SYNTH --> OUTPUT
    end

    STORE -.->|"provides knowledge"| RETRIEVE
    REGISTRY -.->|"provides domain list"| ROUTE
```

---

## 2. Ingestion Layer — Deep Dive

### 2.1 Complete Ingestion Pipeline

```mermaid
flowchart TB
    subgraph "Step 1: DISCOVER"
        KB["knowledge_base/<br/>(flat or nested, any structure)"]
        SCAN["Scan for all .md files"]
        KB --> SCAN
    end

    subgraph "Step 2: PARSE"
        SCAN --> FM["Extract YAML frontmatter<br/>(if present)"]
        FM --> BODY["Extract document body"]
        FM --> META["Metadata: title, doc_type<br/>(domain from frontmatter<br/>is optional override)"]
    end

    subgraph "Step 3: CLASSIFY (AI)"
        BODY --> HASH["Compute content hash<br/>(skip if unchanged)"]
        HASH -->|"changed/new"| AI_CLASS["Claude Opus classifies:<br/>• Assigns to existing domain<br/>  OR creates new domain<br/>• Returns: domain_id,<br/>  display_name, reasoning"]
        HASH -->|"unchanged"| SKIP["Skip (already ingested)"]
        META -->|"has domain override"| OVERRIDE["Use frontmatter domain"]
    end

    subgraph "Step 4: CHUNK"
        AI_CLASS & OVERRIDE --> SPLIT["Split on H2/H3 headings"]
        SPLIT --> GUARD["Guards:<br/>• >1000 tokens → split on paragraphs<br/>• <50 chars → merge with next"]
        GUARD --> CHUNKS["Chunks with metadata:<br/>domain, source_file,<br/>section_title, doc_type"]
    end

    subgraph "Step 5: AI PREPROCESS"
        CHUNKS --> DISTILL["Claude Opus distills<br/>each chunk into structured format:<br/>• REQUIREMENTS (bullet list)<br/>• INTEGRATIONS (systems)<br/>• CONSTRAINTS / RULES<br/>• THRESHOLDS"]
        DISTILL --> STRUCTURED["Structured chunks<br/>(~50% fewer tokens)"]
        DISTILL --> RAW_STORE["Raw text preserved<br/>in metadata for audit"]
    end

    subgraph "Step 6: EMBED + STORE"
        STRUCTURED --> EMBED["Embed with<br/>all-MiniLM-L6-v2"]
        EMBED --> UPSERT["Upsert into ChromaDB<br/>collection: domain_{name}<br/>ID: hash(file + chunk_index)"]
    end

    subgraph "Step 7: REGISTER"
        UPSERT --> REG["Update Agent Registry:<br/>• Domain description (auto-generated)<br/>• Key topics (from all headings)<br/>• Chunk count, token count<br/>• Version number, content hash"]
    end

    subgraph "Step 8: VALIDATE"
        REG --> VAL["For each domain:<br/>• Synthetic query from H2 heading<br/>• Verify expected chunk in top-3<br/>• Report pass/fail"]
    end
```

### 2.2 AI Document Classifier

The classifier reads each document and assigns it to a domain. It prefers existing domains to prevent domain explosion.

```
Prompt to Claude Opus:

"You are a document classifier for a business knowledge system.

Given a document, determine which business domain it belongs to.

EXISTING DOMAINS (prefer these):
{{for each domain in registry.list_active_agents()}}
- {{domain.domain_id}}: {{domain.description}}
{{endfor}}

RULES:
1. Prefer assigning to an existing domain if the document fits
2. Only create a new domain if no existing domain covers this topic
3. Domain IDs should be kebab-case (e.g., 'order-management')
4. Return a 1-sentence description for the domain

Document title: {{title}}
First 500 tokens: {{content_preview}}

Respond as JSON:
{
  'domain_id': 'order-management',
  'display_name': 'Order Management',
  'is_new_domain': false,
  'reasoning': 'Document covers order returns, fits existing order-management domain'
}"
```

### 2.3 AI Knowledge Preprocessor

Distills raw text into structured, token-efficient format:

```
Input (raw chunk, 280 tokens):
  "Our return policy allows customers to return products within 30 days
   of delivery. The customer must initiate a return through their account
   dashboard or by contacting support. Once initiated, we generate a
   return shipping label via our ShipStation integration..."

Output (structured, 120 tokens):
  "DOMAIN: order-management
   TOPIC: Returns & Refunds
   REQUIREMENTS:
   - Return window: 30 days from delivery
   - Return initiation: customer dashboard OR support contact
   - Shipping label: generated via ShipStation integration
   - Processing time: 3 business days after receipt
   - Refund method: original payment via Stripe
   - Refund timeline: 5 business days after processing
   - Approval gate: manager approval for items > $500
   INTEGRATIONS: ShipStation, Stripe, customer dashboard
   SYSTEMS: warehouse, support, payments"
```

**Benefits**: ~50% fewer tokens, structured for easy code-to-requirement matching, explicit system integrations extracted.

**Raw text preserved**: Stored in chunk metadata for audit trail and human reference.

### 2.4 Incremental Updates & Re-ingestion

```
WHEN A FILE IS ADDED:
  → AI classifies into existing or new domain
  → Chunks added to domain collection
  → Registry updated (chunk_count++, description refreshed)

WHEN A FILE IS MODIFIED:
  → Content hash detects change
  → Old chunks for this file replaced via upsert
  → New sections get new chunk IDs (inserted)
  → Registry updated

WHEN A FILE IS DELETED:
  → Detected by comparing file list with stored source_files
  → All chunks from that file removed
  → Registry updated (chunk_count--)
  → If domain has 0 chunks → agent status set to RETIRED

WITH --force FLAG:
  → Delete all collections and rebuild from scratch
```

### 2.5 Versioning & Audit Trail

```
Each ingestion run:
  → Creates a version number (auto-incremented)
  → Every chunk stores: version, ingested_at timestamp
  → Every review output records: which chunk versions were used

Audit query: "What requirements were checked for PR #47?"
  → Look at review output → find chunk IDs + versions → trace to source docs
```

### 2.6 Error Handling

| Error | Handling |
|-------|----------|
| Empty file | Skip, warn in console |
| No headings in file | Treat entire body as one chunk |
| Invalid YAML frontmatter | Ignore frontmatter, use AI classifier |
| Binary file in folder | Skip, error message |
| AI classifier fails | Fall back to folder name, or `uncategorized` domain |
| AI preprocessor fails | Store raw chunk as-is (graceful degradation) |

### 2.7 Markdown Document Format

Frontmatter is optional. If present, it can override AI classification:

```markdown
---
title: Order Return Policy
domain: order-management          # Optional: overrides AI classification
doc_type: requirement             # Optional: requirement | design | spec | integration | standard
status: active                    # Optional: active | deprecated
---

## Return Window
Customers may return products within 30 days...

## Refund Process
Refunds are issued to the original payment method...
```

---

## 3. Analysis / Review Layer — Deep Dive

### 3.1 Complete Review Pipeline

```mermaid
sequenceDiagram
    actor Dev as Developer
    participant CLI as CLI
    participant Analyzer as Code Analyzer (AST)
    participant Router as Router Agent (Opus)
    participant KS as Knowledge Store (ChromaDB)
    participant Reviewer as Review Agent (Opus)
    participant Verifier as Citation Verifier
    participant Output as Output Formatter

    Dev->>CLI: buz-expert review --diff

    rect rgb(240, 248, 255)
        Note over CLI,Analyzer: Stage 1: CODE PARSING (instant, no LLM)
        CLI->>Analyzer: Parse git diff
        Analyzer->>Analyzer: AST parse → extract functions/classes
        Analyzer-->>CLI: List[CodeSegment]
    end

    rect rgb(255, 248, 240)
        Note over CLI,Router: Stage 2: DOMAIN ROUTING
        CLI->>Router: Classify each segment
        Router->>Router: Read domain list from registry
        Router-->>CLI: Domain assignments + confidence
    end

    rect rgb(240, 255, 240)
        Note over CLI,KS: Stage 3: CONTEXT RETRIEVAL
        loop For each segment × domain
            CLI->>KS: Semantic search (code as query)
            KS-->>CLI: Top relevant chunks (structured format)
        end
    end

    rect rgb(255, 240, 255)
        Note over CLI,Reviewer: Stage 4: LLM REVIEW
        loop For each segment × domain (parallel)
            CLI->>Reviewer: Code + business context
            Reviewer->>Reviewer: 4-dimension review:<br/>business + standards + bugs + security
            Reviewer-->>CLI: Structured review result
        end
    end

    rect rgb(255, 255, 240)
        Note over CLI,Verifier: Stage 5: VERIFY + SYNTHESIZE
        CLI->>Verifier: Check all citations exist in retrieved context
        Verifier-->>CLI: Grounded results only
        CLI->>CLI: Merge domains, deduplicate, score, rank
        CLI->>Output: Format ReviewReport
        Output-->>Dev: Business-aware comprehensive review
    end
```

### 3.2 Stage 1: Code Parsing

Three input modes, all producing the same output: `List[CodeSegment]`

```mermaid
flowchart TB
    subgraph "Input Modes"
        FILE["buz-expert review file.py"]
        DIR["buz-expert review src/"]
        DIFF["buz-expert review --diff"]
    end

    FILE --> READ["Read file"]
    DIR --> WALK["Walk *.py files"]
    DIFF --> GIT["git diff → unidiff parser"]

    READ & WALK --> AST["Python AST parser"]
    GIT -->|"changed line ranges"| AST

    AST --> SEGMENTS["CodeSegments:<br/>• file_path, name, source_code<br/>• start_line, end_line<br/>• segment_type (function/class/module)<br/>• is_new, is_modified"]

    SEGMENTS --> FILTER["Filter out:<br/>• __init__ with only assignments<br/>• Import-only changes<br/>• Comments-only changes<br/>• Segments < 3 lines"]
```

**Diff mode algorithm**: Parse diff → get changed line ranges → parse full file AST → find which functions/classes contain changed lines → return only modified segments.

**Edge cases**: New files → all segments `is_new=True`. Syntax errors → fall back to raw text. Non-Python files → skip with warning.

### 3.3 Stage 2: Domain Routing

```mermaid
flowchart TB
    CODE["CodeSegment"] --> SIGNALS["Signal Extraction:<br/>• Function/class names<br/>• Import statements<br/>• API calls<br/>• Variable names<br/>• Docstrings<br/>• File path"]

    SIGNALS --> OPUS["Claude Opus classifies"]
    REGISTRY["Agent Registry:<br/>domain descriptions"] --> OPUS

    OPUS --> RESULT["Classification:<br/>domains + confidence"]

    RESULT --> HIGH["confidence >= 0.7<br/>→ route to domain(s)"]
    RESULT --> LOW["confidence < 0.7 on all<br/>→ fallback: query top-3<br/>domains with less context"]
    RESULT --> MULTI["2+ domains >= 0.7<br/>→ route to all (parallel)"]
```

**Also classifies review type**: The router determines which review dimensions apply:
- Business requirements? (if code maps to a business domain)
- Coding standards? (always, if coding-standards domain exists)
- Bug/security? (always, using Claude's expertise — no retrieval needed)

### 3.4 Stage 3: Context Retrieval

```
For each CodeSegment × classified domain:
  1. Embed the code segment text (function source code)
  2. Query domain's ChromaDB collection (cosine similarity)
  3. Return top-5 chunks with relevance score > 0.3
  4. Filter out deprecated chunks (status != 'deprecated')
  5. Chunks are already in structured format (from preprocessing)

Token budget: Max ~5000 tokens of context per domain per segment.
If more chunks than budget allows, keep highest relevance scores.
```

### 3.5 Stage 4: LLM Review (Core Value)

The review prompt covers all four dimensions in one call:

```
System: You are a senior code reviewer for {{company_name}}.

BUSINESS CONTEXT (from company documents):
{{for each chunk in retrieved_context}}
---
Source: {{chunk.source_file}} > {{chunk.section_title}}
Domain: {{chunk.domain}}
{{chunk.content}}  ← (structured format from preprocessing)
---
{{endfor}}

REVIEW THIS CODE across four dimensions:

1. BUSINESS REQUIREMENTS (GROUNDED — cite documents only)
   - Does the code meet requirements from the business context above?
   - Does it correctly integrate with systems mentioned in the context?
   - ONLY reference requirements that appear in the BUSINESS CONTEXT.
     Do NOT invent or assume requirements.

2. CODING STANDARDS (GROUNDED — cite documents only)
   - Does the code follow coding standards from the context?
   - If no coding standards in context, skip this section.

3. BUG DETECTION (YOUR EXPERTISE — no context needed)
   - Logic errors, edge cases, race conditions
   - Could this code fail in production?

4. SECURITY (YOUR EXPERTISE — no context needed)
   - Injection risks, auth bypasses, data exposure
   - Security best practices violations

RULES:
- Every finding must include: severity (critical/high/medium/low),
  description, and evidence (code line OR document reference)
- For dimensions 1-2: EVERY claim MUST cite a specific document.
- For dimensions 3-4: Use your general expertise. No citation needed.
- If no business context was provided, skip dimensions 1-2.

Respond as JSON: { ... structured DomainReviewResult ... }

CODE TO REVIEW:
File: {{segment.file_path}}
{{segment.segment_type}}: {{segment.name}} [lines {{start}}-{{end}}]
{{if segment.is_new}}(NEW CODE){{endif}}
{{if segment.is_modified}}(MODIFIED CODE){{endif}}

```python
{{segment.source_code}}
```
```

### 3.6 Stage 5: Citation Verification + Synthesis

**Citation verification (anti-hallucination)**:
```
For each DomainReviewResult:
  For each finding that claims to reference a document:
    → Check: does the cited source_file + section_title match
      a chunk that was actually retrieved in Stage 3?
    → If YES: finding is GROUNDED (keep it)
    → If NO: finding is UNGROUNDED (strip it, log warning)
    → Faithfulness score = grounded_findings / total_grounded_findings
```

**Synthesis (multi-domain merge)**:
```
For each CodeSegment with reviews from multiple domains:
  1. Deduplicate: same risk from two domains → keep highest severity
  2. Weighted score: overall = sum(score × confidence) / sum(confidence)
  3. Rank all risks: critical > high > medium > low
  4. Generate summary: top concerns, overall alignment score
```

---

## 4. Agent Architecture

### 4.1 Agent Isolation Model

Agents are **stateless code**. Isolation comes from the **data layer**.

```mermaid
flowchart TB
    subgraph "Agent Code (shared, stateless)"
        ROUTER["Router Agent<br/>(one instance)"]
        DA["Domain Agent<br/>(one class, reused per domain)"]
    end

    subgraph "Data Layer (isolated per domain)"
        C1[("domain_order_mgmt<br/>collection")]
        C2[("domain_user_onboarding<br/>collection")]
        C3[("domain_coding_standards<br/>collection")]
        CN[("domain_N<br/>collection")]
    end

    ROUTER -->|"routes to"| DA
    DA -->|"queries only assigned domain"| C1
    DA -->|"queries only assigned domain"| C2
    DA -->|"queries only assigned domain"| C3
    DA -->|"queries only assigned domain"| CN

    NOTE["Each LLM call is independent.<br/>No shared memory between calls.<br/>No data leaks between domains."]
```

**Isolation guarantees:**

| Layer | Mechanism | Guarantee |
|-------|-----------|-----------|
| Vector Store | Separate collection per domain | Query scoped to one collection |
| LLM Call | Independent per domain per segment | No shared conversation state |
| Agent Instance | Stateless — no persistent memory | Clean slate every invocation |
| Future multi-tenant | Prefix: `tenant_X_domain_Y` | Complete tenant isolation |

### 4.2 Agent Registry

Auto-populated during ingestion. Provides the router with domain discovery.

```
AgentRegistration:
  ├── domain_id: str              # "order-management"
  ├── display_name: str           # "Order Management"
  ├── description: str            # Auto-generated from doc titles + headings
  ├── key_topics: list[str]       # ["orders", "returns", "fulfillment"]
  ├── status: ACTIVE | UPDATING | RETIRED | ERROR
  ├── doc_count: int
  ├── chunk_count: int
  ├── total_tokens: int
  ├── version: int                # Bumped on each ingestion
  ├── content_hash: str           # Detects changes
  └── updated_at: str
```

### 4.3 Agent Lifecycle

```mermaid
stateDiagram-v2
    [*] --> ACTIVE: buz-expert ingest
    ACTIVE --> UPDATING: Re-ingestion starts
    UPDATING --> ACTIVE: Success
    UPDATING --> ERROR: Failure
    ACTIVE --> RETIRED: Domain deleted
    RETIRED --> ACTIVE: Re-ingest domain
    ERROR --> UPDATING: Re-ingest with --force
```

UPDATING agents still serve queries (stale data) for zero-downtime re-ingestion.

---

## 5. Model Abstraction

### 5.1 MVP: All Opus 4.6

```
Every LLM call in the system uses Claude Opus 4.6:
  - Document classifier (ingestion)
  - Knowledge preprocessor (ingestion)
  - Domain router (review)
  - Review agent (review)
```

### 5.2 Abstraction for Future Swapping

```python
class LLMProvider(Protocol):
    def chat(self, messages, response_format) -> Response: ...
    async def achat(self, messages, response_format) -> Response: ...
    @property
    def model_id(self) -> str: ...
    @property
    def cost_per_input_token(self) -> float: ...
    @property
    def cost_per_output_token(self) -> float: ...
```

**Configuration:**

```toml
# .buz-expert.toml
[llm]
provider = "anthropic"
default_model = "claude-opus-4-6"

# Future per-task overrides (uncomment when needed):
# [llm.overrides]
# router = "claude-haiku-4-5"
# reviewer = "claude-opus-4-6"
# classifier = "claude-sonnet-4-5"
# preprocessor = "claude-haiku-4-5"
```

### 5.3 Future: Different Models Per Task

The abstraction supports assigning different models to different pipeline stages:

| Task | MVP | Future Optimization |
|------|-----|-------------------|
| Document classifier | Opus 4.6 | Haiku 4.5 (classification is simple) |
| Knowledge preprocessor | Opus 4.6 | Sonnet 4.5 (summarization) |
| Domain router | Opus 4.6 | Haiku 4.5 (classification) |
| Review agent | Opus 4.6 | Opus for critical, Sonnet for standard domains |
| Synthesizer | Code only | Haiku 4.5 (simple merge) |

---

## 6. Knowledge Store Abstraction

### 6.1 Protocol (all code depends on this, not on ChromaDB)

```python
class KnowledgeStore(Protocol):
    def upsert_chunks(self, domain_id, chunks) -> UpsertResult: ...
    def query(self, domain_id, query_embedding, top_k, score_threshold) -> QueryResult: ...
    def delete_chunks(self, domain_id, source_file) -> int: ...
    def list_domains(self) -> list[DomainInfo]: ...
    def health_check(self) -> dict: ...
```

### 6.2 MVP: ChromaDB (local)

- One collection per domain: `domain_{domain_id}`
- Agent registry in `__agent_registry` collection
- Cosine similarity search
- Persisted to `.buz-expert-data/` directory

### 6.3 Future: Swap via Config

```toml
[knowledge_store]
backend = "chromadb"             # "chromadb" | "pinecone" | "pgvector"
chromadb_persist_dir = ".buz-expert-data"
```

Factory function creates the right implementation. Agent code never changes.

---

## 7. Quality Assurance & Evaluation

### 7.1 Three Evaluation Layers

```mermaid
flowchart TB
    subgraph "Layer 1: Ingestion Quality (built-in)"
        IQ["buz-expert validate:<br/>• Retrieval hit rate (expected chunk in top-3?)<br/>• Coverage (all H2 sections indexed?)<br/>• Chunk integrity (non-empty, correct metadata?)<br/>• Embedding coherence (same-domain results?)"]
    end

    subgraph "Layer 2: Review Accuracy (built-in)"
        RA["Citation Verifier:<br/>• Every document reference exists in retrieved context?<br/>• Faithfulness score (grounded claims / total claims)<br/>• Score >= 0.90: show as-is<br/>• Score 0.70-0.89: show with warning<br/>• Score < 0.70: strip unverified claims"]
    end

    subgraph "Layer 3: Business Value (future)"
        BV["Developer Feedback:<br/>• Was this review useful? (thumbs up/down)<br/>• Did it catch a real issue?<br/>• Was the suggestion actionable?"]
    end

    IQ --> RA --> BV
```

### 7.2 Key Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| Retrieval hit rate | Synthetic queries returning expected chunk in top-3 | >= 90% |
| Coverage | Indexed sections / total sections in source docs | 100% |
| Citation accuracy | Verified citations / total citations | >= 90% |
| Faithfulness | RAGAS-style grounded claims / total claims | >= 0.85 |
| False positive rate | Incorrect risks / total risks reported | <= 30% |

### 7.3 Observability

Every component logs structured JSON with trace IDs:

```json
{
  "trace_id": "rev-abc123",
  "component": "review_agent",
  "domain": "order-management",
  "model": "claude-opus-4-6",
  "input_tokens": 3200,
  "output_tokens": 480,
  "latency_ms": 4500,
  "alignment_score": 0.85,
  "risks_found": 1,
  "faithfulness_score": 0.92,
  "cost_usd": 0.105,
  "timestamp": "2026-02-08T10:30:00Z"
}
```

---

## 8. Review Output Design

### 8.1 Sample CLI Output

```
+----------------------------------------------------------+
|  Buz-Expert Code Review                                  |
|  Path: src/orders/returns.py | Mode: file                |
|  Segments: 3 | Domains: order-management, coding-standards |
|  Model: Claude Opus 4.6                                  |
+----------------------------------------------------------+

--- process_return() [line 45-89] ---

  BUSINESS REQUIREMENTS (order-management):
  Alignment: 85%
  + Meets: "Return window: 30 days from delivery" (return-policy.md)
  + Meets: "Return initiation via customer dashboard" (return-policy.md)
  ! MEDIUM RISK: Missing manager approval check for items > $500
    Ref: return-policy.md > Returns & Refunds
    Suggestion: Add approval gate before refund processing

  CODING STANDARDS:
  + Follows error handling conventions (error-handling.md)
  ! LOW: Variable naming doesn't match conventions
    Ref: python-conventions.md > Naming

  BUG DETECTION:
  ! HIGH RISK: Race condition — two concurrent returns could
    double-refund the same order. No locking mechanism.
    Line 67: refund = stripe.refund(charge_id)

  SECURITY:
  + No issues found

--- Summary ---

  Overall Alignment: 78%
  Risks: 0 critical | 1 high | 1 medium | 1 low
  Top Concerns:
    1. Race condition in refund processing (HIGH)
    2. Missing manager approval for high-value returns (MEDIUM)
  Cost: $0.31 | Time: 12.4s | LLM calls: 4
```

### 8.2 Output Formats

- **Rich terminal** (default): Colored, formatted with Rich library
- **JSON** (`--format json`): Full ReviewReport for programmatic use

---

## 9. Data Models

```mermaid
classDiagram
    class CodeSegment {
        +str file_path
        +str segment_type
        +str name
        +str source_code
        +int start_line
        +int end_line
        +bool is_new
        +bool is_modified
    }

    class DomainReviewResult {
        +str domain
        +str model_used
        +float alignment_score
        +list~Finding~ findings
        +list~DocumentReference~ referenced_documents
    }

    class Finding {
        +str dimension
        +str severity
        +str description
        +str evidence
        +str suggestion
        +bool is_grounded
    }

    class ReviewReport {
        +str timestamp
        +str reviewed_path
        +str review_mode
        +list~SegmentReview~ segment_reviews
        +ReviewSummary summary
        +CostSummary cost
    }

    class SegmentReview {
        +CodeSegment segment
        +list~DomainReviewResult~ domain_reviews
        +float overall_score
    }

    class ReviewSummary {
        +float overall_alignment_score
        +int total_risks_by_severity
        +list~str~ top_concerns
    }

    ReviewReport --> SegmentReview
    ReviewReport --> ReviewSummary
    SegmentReview --> CodeSegment
    SegmentReview --> DomainReviewResult
    DomainReviewResult --> Finding
```

---

## 10. Project Structure

```
buz-expert/
├── pyproject.toml
├── .env.example                    # ANTHROPIC_API_KEY
├── .buz-expert.toml.example        # Model + backend config
├── src/
│   └── buz_expert/
│       ├── __init__.py
│       ├── app.py                  # Dependency injection, wiring
│       ├── cli.py                  # Typer CLI
│       ├── config.py               # Pydantic Settings
│       ├── models.py               # Shared data models
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── parser.py           # Markdown parsing + frontmatter
│       │   ├── classifier.py       # AI domain classifier (Opus)
│       │   ├── preprocessor.py     # AI knowledge distiller (Opus)
│       │   ├── chunker.py          # Section-level chunking
│       │   ├── embeddings.py       # EmbeddingFunction implementations
│       │   └── pipeline.py         # Orchestrates full ingestion
│       ├── knowledge/
│       │   ├── __init__.py
│       │   ├── protocol.py         # KnowledgeStore protocol
│       │   ├── chromadb_store.py   # ChromaDB implementation
│       │   └── factory.py          # Backend factory
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── registry.py         # AgentRegistry protocol + data
│       │   ├── chromadb_registry.py # Registry implementation
│       │   ├── router.py           # Domain router (Opus)
│       │   ├── reviewer.py         # Review agent (Opus, 4-dimension)
│       │   └── llm_provider.py     # LLMProvider protocol + Claude impl
│       ├── review/
│       │   ├── __init__.py
│       │   ├── analyzer.py         # Python AST + diff parsing
│       │   ├── pipeline.py         # Orchestrates full review
│       │   └── synthesizer.py      # Merge + score + rank
│       └── evaluation/
│           ├── __init__.py
│           ├── validator.py        # Ingestion quality (buz-expert validate)
│           └── citation_verifier.py # Anti-hallucination check
├── knowledge_base/                 # Drop business docs here
└── tests/
    ├── conftest.py
    ├── test_ingestion.py
    ├── test_analyzer.py
    ├── test_router.py
    ├── test_reviewer.py
    └── test_evaluation.py
```

---

## 11. Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| CLI | Typer + Rich |
| LLM | Claude Opus 4.6 (all tasks for MVP) |
| Agent Orchestration | LangGraph (state management for domain agent) |
| Vector Store | ChromaDB (local, swappable via protocol) |
| Embeddings | sentence-transformers all-MiniLM-L6-v2 (local) |
| Doc Parsing | python-frontmatter |
| Diff Parsing | unidiff |
| Code Parsing | Python ast (stdlib) |
| Data Models | Pydantic v2 |
| Async | asyncio (parallel domain agent calls) |

---

## 12. CLI Commands

| Command | Description |
|---------|-------------|
| `buz-expert ingest` | Ingest all docs from knowledge_base/ (incremental) |
| `buz-expert ingest --force` | Full re-ingest (delete + rebuild) |
| `buz-expert ingest --domain X` | Ingest only domain X |
| `buz-expert validate` | Validate ingestion quality |
| `buz-expert review <path>` | Review a file or directory |
| `buz-expert review --diff` | Review git diff |
| `buz-expert review --diff --format json` | JSON output |
| `buz-expert domains` | List domains with stats |
| `buz-expert config` | Show configuration |

---

## 13. Scalability Path

| Phase | Knowledge Store | Embedding | LLM |
|-------|----------------|-----------|-----|
| **MVP** | ChromaDB local | sentence-transformers | Opus 4.6 for all |
| **Growth** | ChromaDB persistent | Same | Mixed models per task |
| **Scale** | Pinecone/pgvector | OpenAI/Voyage API | Mixed + prompt caching |
| **Enterprise** | Distributed cluster | Dedicated service | Mixed + batch API |

Architecture layers (protocols, agents, CLI) remain unchanged across all phases. Only implementations swap via config.

---

## 14. Future Extensions (Post-MVP)

- GitHub App + Webhooks for auto-review on PRs
- PDF, Google Docs, Notion ingestion
- Knowledge graph for system relationship tracking
- Developer feedback loop (thumbs up/down)
- Multi-language code support
- Cross-domain impact analysis
- Interactive chat mode
- Multi-tenant SaaS deployment
