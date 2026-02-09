# Buz-Expert: Setup & Usage Guide

## Prerequisites

- Python 3.10 or higher
- An [Anthropic API key](https://console.anthropic.com/settings/keys)
- Git (required for `--diff` review mode)

## Installation

```bash
cd buz-expert

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate    # macOS / Linux
# .venv\Scripts\activate     # Windows

# Install the package
pip install -e ".[dev]"
```

## API Key Setup

You need an Anthropic API key to use Buz-Expert. Choose one of these methods:

### Option A: Environment variable (recommended)

```bash
export ANTHROPIC_API_KEY=sk-ant-your-key-here
```

Add this to your shell profile (`~/.bashrc`, `~/.zshrc`, etc.) to persist across sessions.

### Option B: `.env` file

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Then edit `.env` and replace the placeholder with your actual key:

```
ANTHROPIC_API_KEY=sk-ant-your-key-here
```

> **Important**: Never commit your `.env` file to version control. It is already listed in `.gitignore`.

## Configuration (Optional)

Buz-Expert works with sensible defaults. To customize, create a config file:

```bash
cp .buz-expert.toml.example .buz-expert.toml
```

Key settings you can adjust:

| Setting | Default | Description |
|---------|---------|-------------|
| `llm.default_model` | `claude-opus-4-6` | LLM model for all AI tasks |
| `knowledge_store.chromadb_persist_dir` | `.buz-expert-data` | Where vector data is stored |
| `ingestion.knowledge_base_dir` | `knowledge_base` | Where to place your business docs |
| `review.top_k` | `5` | Number of context chunks retrieved per query |
| `review.faithfulness_threshold` | `0.90` | Minimum citation accuracy before warnings |

## Step 1: Add Your Business Documents

Place your business documentation as Markdown files in the `knowledge_base/` directory:

```
knowledge_base/
  order-policy.md
  coding-standards.md
  api-design-spec.md
  payment-integration.md
```

Documents can be flat or nested in subdirectories -- Buz-Expert scans recursively.

### Document format

Plain Markdown works. Optionally, add YAML frontmatter for more control:

```markdown
---
title: Order Return Policy
domain: order-management          # Optional: overrides AI auto-classification
doc_type: requirement             # requirement | design | spec | integration | standard
status: active                    # active | deprecated
---

## Return Window
Customers may return products within 30 days...

## Refund Process
Refunds are issued to the original payment method...
```

If you omit the frontmatter, the AI will automatically classify each document into the appropriate business domain.

## Step 2: Ingest Your Documents

```bash
# Ingest all documents (incremental -- only processes new/changed files)
buz-expert ingest

# Force a full rebuild from scratch
buz-expert ingest --force

# Ingest only a specific domain
buz-expert ingest --domain order-management
```

After ingestion, verify quality:

```bash
buz-expert validate
```

This checks retrieval accuracy, coverage, and chunk integrity.

## Step 3: Review Code

### Review a single file

```bash
buz-expert review src/orders/processor.py
```

### Review an entire directory

```bash
buz-expert review src/
```

### Review your latest git changes

```bash
buz-expert review --diff .
```

### Get JSON output (for CI/CD integration)

```bash
buz-expert review src/orders/processor.py --format json
```

## Other Commands

```bash
# List all registered business domains with stats
buz-expert domains

# Show current configuration
buz-expert config
```

## What the Review Covers

Every review evaluates your code across four dimensions:

1. **Business Requirements** -- Does the code meet requirements from your business docs? (cites specific documents)
2. **Coding Standards** -- Does it follow your documented conventions? (cites your standards docs)
3. **Bug Detection** -- Logic errors, edge cases, race conditions (AI expertise, no docs needed)
4. **Security** -- Injection risks, auth issues, data exposure (AI expertise, no docs needed)

## Example Output

```
+----------------------------------------------------------+
|  Buz-Expert Code Review                                  |
|  Path: src/orders/returns.py | Mode: file                |
|  Segments: 3 | Domains: order-management, coding-standards |
+----------------------------------------------------------+

--- process_return() [line 45-89] ---

  BUSINESS REQUIREMENTS (order-management):
  Alignment: 85%
  + Meets: "Return window: 30 days from delivery" (return-policy.md)
  ! MEDIUM RISK: Missing manager approval check for items > $500
    Ref: return-policy.md > Returns & Refunds

  BUG DETECTION:
  ! HIGH RISK: Race condition in concurrent refund processing
    Line 67: refund = stripe.refund(charge_id)

  SECURITY:
  + No issues found

--- Summary ---
  Overall Alignment: 78%
  Risks: 0 critical | 1 high | 1 medium | 1 low
```

## Workflow Summary

```
1. Add API key       →  export ANTHROPIC_API_KEY=sk-ant-...
2. Add business docs  →  Drop .md files into knowledge_base/
3. Ingest             →  buz-expert ingest
4. Review code        →  buz-expert review <path>
```

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `ANTHROPIC_API_KEY not set` | Set the env var or create `.env` file (see above) |
| `Knowledge base directory not found` | Create the `knowledge_base/` directory and add .md files |
| `No domains registered` | Run `buz-expert ingest` first |
| Slow first run | The embedding model (`all-MiniLM-L6-v2`) downloads on first use (~90MB) |
| Want to start fresh | Run `buz-expert ingest --force` or delete `.buz-expert-data/` |

## Data Storage

All data is stored locally:

- `.buz-expert-data/` -- ChromaDB vector store (auto-created)
- `knowledge_base/` -- Your source business documents
- `.buz-expert.toml` -- Configuration (optional)
- `.env` -- API key (optional)
