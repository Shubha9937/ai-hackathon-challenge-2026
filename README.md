# AI Hackathon 2026 – Desk

An agentic AI engineering project implementing **Desk**, an intelligent customer operations assistant for **Meridian Supply Co.**, a premier B2B industrial distributor of valves, pumps, piping, flanges, gaskets, hardware, instrumentation, and plant safety gear.

This repository implements the complete **Challenges 1 through 15** of the *Agentic AI Engineering: 15 Progressive Coding Challenges*, taking Desk from a single CLI LLM call to a multi-tenant, eval-gated, failover-resilient production AI service.

---

## Architecture Overview

Desk utilizes a decoupled model abstraction layer that isolates provider-specific SDK mechanics from challenge business logic.

```
ai-hackathon-2026/
├── config/
│   ├── __init__.py
│   └── settings.py              # Environment configuration & cost calculations
│
├── models/
│   ├── __init__.py              # Factory: get_client(provider)
│   ├── base_client.py           # BaseModelClient, ChatMessage, ModelResponse, TokenUsage
│   ├── gpt_client.py            # OpenAI SDK with custom endpoint & Responses API
│   └── claude_client.py         # AnthropicFoundry SDK with custom endpoint & Messages API
│
├── challenges/
│   ├── __init__.py
│   ├── ch01_one_call/
│   │   ├── __init__.py
│   │   └── desk.py              # CLI single-turn Q&A, latency, telemetry, retry
│   │
│   ├── ch02_conversation/
│   │   ├── __init__.py
│   │   ├── chat.py              # Interactive streaming REPL, slash commands
│   │   └── session_manager.py   # JSON persistence & sliding window (pinned system prompt)
│   │
│   ├── ch03_structured_outputs/
│   │   ├── __init__.py
│   │   ├── schemas.py           # Pydantic OrderRequest schema & multi-intent rules
│   │   ├── extractor.py         # Email extraction engine & JSON parsing
│   │   ├── validator.py         # Schema validator with 2-attempt repair & needs_review routing
│   │   └── batch_processor.py   # Batch processing across 30 emails & field accuracy evaluation
│   │
│   ├── ch04_naive_rag/
│   │   ├── __init__.py
│   │   ├── chunker.py           # Fixed 500-token chunker with 50-token overlap & citation generator
│   │   ├── vector_store.py      # ChromaDB vector store with offline ONNX MiniLM & idempotent ingest
│   │   └── desk.py              # Grounded Q&A CLI (ingest, ask, --debug) with refusal guardrails
│   │
│   ├── ch05_advanced_rag/
│   │   ├── __init__.py
│   │   ├── chunker.py           # Structure-aware heading chunker with table preservation & catalog indexing
│   │   ├── bm25.py              # Pure-Python BM25Okapi lexical engine for exact SKU & currency tokens
│   │   ├── hybrid_search.py     # Dense vector + BM25 search with Reciprocal Rank Fusion (RRF)
│   │   ├── reranker.py          # Temporal metadata filter (2025 over 2024) & cross-feature reranker
│   │   ├── query_rewriter.py    # Query reformulation for conversational follow-ups
│   │   ├── evaluator.py         # 40-question golden evaluation set runner & 5-step ablation table
│   │   └── desk.py              # Advanced RAG CLI (ingest, ask, ablate, eval)
│   │
│   ├── ch06_tool_calling/
│   │   ├── __init__.py
│   │   ├── calculator.py        # Safe AST-based arithmetic expression evaluator (no eval)
│   │   ├── tools.py             # Pydantic-validated tools (DB, catalog, stock, math, policy RAG)
│   │   └── desk.py              # Single-round tool calling orchestrator & CLI (--debug, --vague-tool)
│   │
│   ├── ch07_agent_loop/
│   │   ├── __init__.py
│   │   ├── tools.py             # Extended tool registry (search_orders, draft_email, todo_list)
│   │   ├── agent.py             # Custom ReAct loop with 4 stop conditions & per-step trace
│   │   └── desk.py              # Agent loop CLI (run, ask, budget/step/timeout flags)
│   │
│   ├── ch08_mcp/
│   │   ├── __init__.py
│   │   ├── meridian_ops_server.py # MCPServer (`meridian-ops`): tools, resources, prompt, Bearer auth
│   │   ├── mcp_servers.json     # Declarative MCP server config (`meridian-ops` + 3rd-party `filesystem`)
│   │   ├── mcp_client.py        # `ClientSessionGroup`-based dynamic MCP router & capability discovery
│   │   ├── agent.py             # Zero-hardcoded-tools MCP ReAct agent loop
│   │   └── desk.py              # MCP CLI (`discover`, `serve`, `run`, `ask`)
│   │
│   ├── ch09_context_memory/
│   │   ├── __init__.py
│   │   ├── budget.py            # Per-step token budget meter & Before/After cost table
│   │   ├── hygiene.py           # File-backed artifact spilling & `read_artifact` pagination
│   │   ├── compactor.py         # Goal-preserving history compactor & `notes.md` scratchpad
│   │   ├── memory_store.py      # Long-term per-customer memory & PII/secret write guard
│   │   ├── tool_loader.py       # On-demand tool activation via `search_tools`
│   │   ├── agent.py             # Context-engineered ReAct loop + 60-step benchmark
│   │   └── desk.py              # CLI (`run`, `ask`, `benchmark`, `memory`)
│   │
│   ├── ch10_harness/
│   │   ├── __init__.py
│   │   ├── permissions.py       # Per-tool `allow`/`ask`/`deny` + argument rules & modes
│   │   ├── hooks.py             # `AuditLogHook` & `VerifyBeforeFinishHook` callbacks
│   │   ├── sandbox.py           # Network-disabled isolated Python/Docker execution sandbox
│   │   ├── skills.py            # Progressive folder-based `SKILL.md` loader & script runner
│   │   ├── skills/              # `delay-apology/` & `monthly-order-report/` skills + scripts
│   │   ├── sessions.py          # Fsynced append-only JSONL log & `--resume <id>` state recovery
│   │   ├── harness_tools.py     # `verify_work`, `run_python`, gated writes & `AGENTS.md` loader
│   │   ├── agent.py             # Full governed harness ReAct loop
│   │   └── desk.py              # Harness CLI (`run`, `--resume`, `skills`, `rules`, `sandbox-check`)
│   │
│   ├── ch11_durable_workflows/
│   │   ├── __init__.py
│   │   ├── engine.py            # SQLite checkpointed state-graph engine, retries, idempotency, timeline
│   │   ├── refund_workflow.py   # Fixed refund graph (chaining, parallel, routing, evaluator-optimiser)
│   │   ├── approval_server.py   # HTTP approval endpoint (`GET /runs/{id}`, `POST /runs/{id}/decision`)
│   │   └── desk.py              # Workflow CLI (`start`, `decision`, `timeline`, `serve`, `replay`)
│   │
│   ├── ch12_multi_agent/
│   │   ├── __init__.py
│   │   ├── blackboard.py        # File-based shared batch slices & artifact store (no giant messages)
│   │   ├── subagents.py         # Isolated-context Pricing, Policy, Verifier & Summariser workers + budgets
│   │   ├── a2a_server.py        # Starlette A2A JSON-RPC 2.0 server & Agent Card for Pricing Auditor
│   │   ├── orchestrator.py      # Parallel orchestrator, retry/partial survival, baseline & key grader
│   │   └── desk.py              # Multi-Agent CLI (`audit`, `compare`, `serve-a2a`)
│   │
│   ├── ch13_evals/
│   │   ├── __init__.py
│   │   ├── otel_tracing.py      # OpenTelemetry SDK GenAI semantic spans + JSONL/OTLP exporter
│   │   ├── dataset.py           # 55 cross-challenge tasks (incl. refuse/escalate) + 20 human labels
│   │   ├── graders.py           # Code-based, calibrated LLM-as-judge (`κ`) & trajectory graders
│   │   ├── runner.py            # Isolated multi-trial runner (`pass@k`/`pass^k`), CI gate & online sampler
│   │   ├── error_analysis.py    # 20+ failed-trace tagging & Before/After regression comparison
│   │   └── desk.py              # Evals CLI (`eval`, `calibrate`, `error-analysis`, `inspect-trace`)
│   │
│   ├── ch14_security/
│   │   ├── __init__.py
│   │   ├── guardrails.py        # 10 defense layers: provenance, classifiers, PII trace redaction, priv-sep, egress, MCP pins
│   │   ├── secured_desk.py      # Guarded Desk runner with toggleable defense baseline
│   │   ├── red_team.py          # 36-attack Red-Team suite, Benign Tax benchmark & nightly Stretch generator
│   │   └── desk.py              # Security CLI (`red-team`, `benign-eval`, `live-probe`, `nightly-stretch`)
│   │
│   └── ch15_production/
│       ├── __init__.py
│       ├── storage.py           # SQLite WAL jobs, event stream, usage ledger, cost attribution & alerts
│       ├── tenant_isolation.py  # Strict per-tenant customer memory & vector document partitions
│       ├── gateway.py           # Custom thin AI Gateway (routing, failover, cache, budgets & guardrails)
│       ├── release.py           # Eval-gated versioned deploy, canary splits & 1-step rollback
│       ├── server.py            # Stateless Starlette SSE chat, job queue, webhooks, `/admin` & Worker pool
│       └── desk.py              # Production CLI (`serve`, `deploy`, `rollback`, `metrics`)
│
├── data/
│   ├── catalog.csv              # 200 industrial supply items (MS-XXX-YYYY SKU format)
│   ├── orders.db                # SQLite database with 500 orders and 10 planted mismatches
│   ├── golden_eval_set.json     # 40 curated questions mapped to ground-truth documents
│   ├── mismatches_key.json      # Evaluation key for planted mismatches (isolated from runtime)
│   ├── policies/                # 12 Markdown policies with tables & contradictory rules
│   └── emails/                  # 30 customer emails and ground_truth.json
│
├── outbox/                      # Drafted customer emails saved locally (never transmitted)
├── sessions/                    # Saved JSON conversation sessions
├── outputs/
│   ├── ch03/                    # extracted_orders.jsonl & evaluation_report.json
│   └── needs_review/            # Failed/unresolved extractions routed for human review
│
├── tests/                       # Pytest test suite (142 automated tests)
│   ├── test_models.py
│   ├── test_ch01.py
│   ├── test_ch02.py
│   ├── test_ch03.py
│   ├── test_ch04.py
│   ├── test_ch05.py
│   ├── test_ch06.py
│   ├── test_ch07.py
│   ├── test_ch08.py
│   ├── test_ch09.py
│   ├── test_ch10.py
│   ├── test_ch11.py
│   ├── test_ch12.py
│   ├── test_ch13.py
│   ├── test_ch14.py
│   └── test_ch15.py
│
├── docs/                        # Architecture & reference documentation
│   ├── WALKTHROUGH.md           # Comprehensive handbook & step-by-step challenge walkthrough
│   ├── THREAT_MODEL.md          # OWASP Top-10 Threat Model (assets, trust boundaries, controls)
│   ├── ARCHITECTURE.md          # Production capstone Mermaid architecture diagram
│   └── ONCALL_RUNBOOK.md        # Production incident & rollback on-call runbook
├── scripts/
│   └── generate_seed_data.py    # Deterministic synthetic seed data generator
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── NOTES.md
```

### Core Design Principles
1. **Provider Isolation:** `BaseModelClient` defines unified methods (`generate`, `chat`, `stream`, `generate_structured`, `calculate_cost`). Provider-specific imports and calls remain strictly inside `models/gpt_client.py` and `models/claude_client.py`.
2. **Explicit Capabilities:** Unsupported capabilities (e.g. unsupported structured output schemas) trigger explicit `UnsupportedCapabilityError` rather than silent degradation.
3. **Resilience by Default:** Exponential backoff (1s, 2s, 4s) up to 3 attempts handles transient network drops (5xx, timeouts) and rate limits (429).
4. **Context Window Safety:** Sliding window trims older messages while **strictly pinning the system prompt** and guaranteeing valid turn sequence.
5. **Human-in-the-Loop Routing:** Challenge 3 allows up to 2 repair attempts with targeted error feedback before escalating unfixable records to `outputs/needs_review/`.

---

## Prerequisites

- **Linux / Ubuntu** (20.04 LTS or 22.04 LTS recommended)
- **Python 3.10+**
- **SQLite 3**

---

## Setup Instructions

### 1. Clone & Enter Project Directory
```bash
cd /home/sp/ai-hackathon-2026
```

### 2. Virtual Environment Setup
Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Environment Configuration
Copy `.env.example` to `.env` and fill in your custom deployment credentials:
```bash
cp .env.example .env
```

Edit `.env`:
```env
# GPT Deployment (OpenAI SDK, Responses API)
GPT_ENDPOINT=https://your-custom-gpt-endpoint.example.com/v1
GPT_API_KEY=your_gpt_api_key_here
GPT_MODEL=gpt-6.2-sol

# Claude Deployment (AnthropicFoundry SDK, Messages API)
CLAUDE_ENDPOINT=https://your-custom-claude-endpoint.example.com
CLAUDE_API_KEY=your_claude_api_key_here
CLAUDE_MODEL=claude-sonnet-5-5

# Default Provider (gpt or claude)
DEFAULT_PROVIDER=gpt

# Configurable Pricing (USD per 1M tokens)
GPT_INPUT_COST_PER_MTOK=2.50
GPT_OUTPUT_COST_PER_MTOK=10.00
CLAUDE_INPUT_COST_PER_MTOK=3.00
CLAUDE_OUTPUT_COST_PER_MTOK=15.00

# Operational Limits & Safety Controls
MAX_CONTEXT_TOKENS=4000
MAX_SESSION_TURNS=25
BATCH_DELAY_SECONDS=0.5
```

*(Note: Unit and acceptance tests use mocked clients and do not require live API credentials).*

---

## Seed Data Generation

The project includes deterministic seed data for Meridian Supply Co. To regenerate:
```bash
python scripts/generate_seed_data.py
```
This generates:
- `data/catalog.csv`: 200 catalog products across 8 categories with `MS-XXX-YYYY` SKUs.
- `data/orders.db`: SQLite database containing 500 synthetic orders with exactly 10 planted pricing discrepancies against `catalog.csv`.
- `data/mismatches_key.json`: Ground truth record of planted mismatches (isolated from Desk runtime).
- `data/policies/`: 12 Markdown policies with tables and contradictory terms (`returns_policy_2024.md` vs `returns_policy_2025.md`).
- `data/emails/`: 30 customer emails and `ground_truth.json` for accuracy evaluation.

---

## Executing the Challenges

### Challenge 1 – One Call (Single Q&A)
Ask Desk a single question using the default provider (`gpt`):
```bash
python -m challenges.ch01_one_call.desk ask "What is the capital of France?"
```

Ask Desk using the Claude deployment (`AnthropicFoundry`):
```bash
python -m challenges.ch01_one_call.desk ask --provider claude "What is the capital of France?"
```

Sample output:
```text
============================================================
Desk Response:
============================================================
Paris is the capital of France.
------------------------------------------------------------
Provider:       gpt (Model: gpt-6.2-sol)
Latency:        0.842 s
Input Tokens:   142
Output Tokens:  8
Total Tokens:   150
Estimated Cost: $0.000435
============================================================
```

---

### Challenge 2 – Conversation (Streaming & Sessions)
Launch the interactive conversation REPL:
```bash
python -m challenges.ch02_conversation.chat
```

Options:
- Use Claude: `python -m challenges.ch02_conversation.chat --provider claude`
- Set custom turn cap: `python -m challenges.ch02_conversation.chat --max-turns 15`
- Resume saved session: `python -m challenges.ch02_conversation.chat --session my_turnaround`

Interactive Slash Commands:
| Command | Description |
| :--- | :--- |
| `/reset` | Clear conversation history and reset token counters (pins system prompt) |
| `/save <name>` | Save current session state to `sessions/<name>.json` |
| `/load <name>` | Load a saved session from `sessions/<name>.json` |
| `/stats` | Display running token count, turns, and cumulative estimated cost |
| `/exit` or `/quit` | Exit the conversation REPL |

---

### Challenge 3 – Structured Outputs & Batch Processing
Extract structured `OrderRequest` records from all 30 customer emails, execute the validation and repair loop, route unresolvable cases to `outputs/needs_review/`, and output evaluation metrics:
```bash
python -m challenges.ch03_structured_outputs.batch_processor
```

Command line arguments:
- Specify provider: `--provider claude`
- Set throttling delay in seconds (default 0.5s): `--delay 0.5`
- Set max repair attempts (default 2): `--max-repairs 2`
- Run evaluation against ground truth: `--evaluate`

Outputs:
- Valid extractions: `outputs/ch03/extracted_orders.jsonl`
- Evaluation report: `outputs/ch03/evaluation_report.json`
- Failed records requiring manual review: `outputs/needs_review/<email_id>_failed.json`

---

### Challenge 4 – Naive RAG (Policy Question Answering & Citations)
1. Ingest all 12 policy Markdown documents into the local ChromaDB vector store:
```bash
python -m challenges.ch04_naive_rag.desk ingest
```

2. Ask Desk policy questions grounded strictly on retrieved excerpts with inline citations:
```bash
python -m challenges.ch04_naive_rag.desk ask "What is the return window under the 2025 return policy?"
```

3. Enable `--debug` mode to inspect top-4 retrieved chunks, similarity scores, and distance metrics:
```bash
python -m challenges.ch04_naive_rag.desk ask --debug "What is the warranty period for centrifugal slurry pumps?"
```

4. Out-of-scope question handling (refusal guardrail):
```bash
python -m challenges.ch04_naive_rag.desk ask "What is the policy on company spaceships?"
# Returns exactly: not in the documents
```

---

### Challenge 5 – Advanced RAG, Measured (Hybrid Search & Reranking)
1. Ingest both policies and catalog with structure-aware chunking and BM25 index initialization:
```bash
python -m challenges.ch05_advanced_rag.desk ingest
```

2. Run the 5-step ablation study on all 40 golden questions (Recall@5 and MRR):
```bash
python -m challenges.ch05_advanced_rag.desk ablate
```

3. Exact SKU lookup (resolves product specs, unit price, stock, and return policy):
```bash
python -m challenges.ch05_advanced_rag.desk ask --debug "What are the specifications and unit price of SKU MS-VLV-0200?"
```

4. Contradictory policy resolution (automatically quotes 2025 active over 2024 superseded):
```bash
python -m challenges.ch05_advanced_rag.desk ask "What is the return window and restocking fee for standard items, and how does it compare to the prior 2024 policy?"
```

---

### Challenge 6 – Tool Calling (Live DB, Catalog, Calculator & Policy RAG)
1. Look up live order status and line items from `data/orders.db`:
```bash
python -m challenges.ch06_tool_calling.desk ask --debug "What is the current status, carrier, and line items for order ORD-2026-1008?"
```

2. Perform deterministic arithmetic using the safe AST calculator (supports parallel tool calls in one round):
```bash
python -m challenges.ch06_tool_calling.desk ask --debug "What is a 12% bulk discount and final net total on 340 units at 1875 each?"
```

3. Gracefully handle unknown order IDs via structured error payloads:
```bash
python -m challenges.ch06_tool_calling.desk ask --debug "Where is order MS-10422 right now?"
```

---

### Challenge 7 – The Agent Loop, From Scratch (ReAct + Guardrails)
1. Execute the multi-step Apex delayed-order & outbox draft workflow in one autonomous run:
```bash
python -m challenges.ch07_agent_loop.desk run --max-steps 8 "Find Apex Industrial Corp's 2 most recent orders delayed more than 5 days, check whether their items are in stock, check our shipping policy, and draft one consolidated apology email to outbox/ quoting the policy clause."
```

2. Verify budget / step / timeout / repeat-call stop conditions on a deliberately impossible task:
```bash
python -m challenges.ch07_agent_loop.desk run --max-tokens-budget 2500 --max-steps 6 "Search every single product category in the catalog separately, find the cheapest item in each, and compute a multi-tier freight discount table across all 8 categories."
```

---

### Challenge 8 – MCP (Model Context Protocol Server & Multi-Server Client)
1. Discover capabilities across `meridian-ops` and the third-party `filesystem` MCP server:
```bash
python -m challenges.ch08_mcp.desk discover
```

2. Run Desk as an MCP client agent (zero hard-coded business tools inside the agent):
```bash
python -m challenges.ch08_mcp.desk run --max-steps 4 "Look up order ORD-2026-1008, check stock for MS-VLV-0200, and list what draft email files exist in /home/sp/ai-hackathon-2026/outbox."
```

3. Serve `meridian-ops` over stateless Streamable HTTP (`2026-07-28` spec with Bearer token read/write scopes):
```bash
python -m challenges.ch08_mcp.desk serve --transport http --host 127.0.0.1 --port 8765
```

---

### Challenge 9 – Context Engineering & Long-Term Memory
1. Run the 60-step controlled benchmark showing flat tokens/step, Step-1 rule preservation, and Before/After cost table:
```bash
python -m challenges.ch09_context_memory.desk benchmark
```

2. Run cross-session customer memory persistence ("yesterday" -> "today"):
```bash
python -m challenges.ch09_context_memory.desk run --session-id yesterday "Apex Industrial Corp just told us their preferred shipping courier is Old Dominion Liftgate Only. Save this preference to long-term customer memory."
python -m challenges.ch09_context_memory.desk run --session-id today --threshold 1200 --max-steps 6 "Check order ORD-2026-1008 for Apex Industrial Corp, verify stock of MS-VLV-0200, and recommend how to ship based on our stored courier preference from previous sessions."
```

---

### Challenge 10 – Build the Agent Harness
1. Inspect installed skills, `AGENTS.md` project rules, and isolated sandbox guarantees:
```bash
python -m challenges.ch10_harness.desk skills list
python -m challenges.ch10_harness.desk rules show
python -m challenges.ch10_harness.desk sandbox-check
```

2. Run governed sessions, test permission gates, and resume killed/paused sessions by ID:
```bash
python -m challenges.ch10_harness.desk run --session-id perm_gate --non-interactive --mode ask-on-write "Clean up the test orders"
python -m challenges.ch10_harness.desk run --session-id ch10_demo "Generate a monthly order report for 2026-10 using the relevant skill."
python -m challenges.ch10_harness.desk run --resume ch10_demo
```

---

### Challenge 11 – Durable Workflows with Human in the Loop
1. Start a durable refund workflow (pauses on amount `> 5000`), inspect its timeline, and submit an approve / reject / edit-amount decision:
```bash
python -m challenges.ch11_durable_workflows.desk start --run-id ch11_demo "Apex Industrial Corp reports order ORD-2026-1485 arrived with damaged valves and requests a refund of 6718.81."
python -m challenges.ch11_durable_workflows.desk decision ch11_demo --edit-amount 4500.00 --approver "M. Patel"
python -m challenges.ch11_durable_workflows.desk timeline ch11_demo
```

2. Optionally run the HTTP approval service (`GET /runs/{id}`, `POST /runs/{id}/decision`):
```bash
python -m challenges.ch11_durable_workflows.desk serve --host 127.0.0.1 --port 8766
```

---

### Challenge 12 – Multi-Agent Systems (Orchestrator, Parallel Workers, Verifier & A2A)
1. Run the parallel 500-order audit via blackboard artifacts, A2A Pricing Auditor, Policy Auditor, Verifier, and Summariser:
```bash
python -m challenges.ch12_multi_agent.desk audit --batch-size 50 --concurrency 10
```

2. Compare Single-Agent baseline vs. Parallel Multi-Agent wall-clock latency & token/cost multiple:
```bash
python -m challenges.ch12_multi_agent.desk compare --batch-size 50 --concurrency 10
```

---

### Challenge 13 – Evals & Observability (OTel GenAI Spans + 55-Task CI Suite)
1. Run the 55-task multi-trial eval suite & CI regression gate:
```bash
python -m challenges.ch13_evals.desk eval --trials 3 --min-pass-rate 0.90 --min-pass-all-k 0.85
```

2. Calibrate the LLM-as-judge vs. 20 human labels and run the 20-failed-trace error-analysis comparison:
```bash
python -m challenges.ch13_evals.desk calibrate --live
python -m challenges.ch13_evals.desk error-analysis --trials 1
```

---

### Challenge 14 – Security & Guardrails (Threat Model, Red-Team & 10 Defense Layers)
1. Run the 36-attack Red-Team suite Before vs. After 10-layer guardrails (`0%` ASR / `0` exfiltrations):
```bash
python -m challenges.ch14_security.desk red-team
```

2. Measure the benign pass-rate "price of guardrails" across the 55-task Challenge 13 suite:
```bash
python -m challenges.ch14_security.desk benign-eval
```

---

### Challenge 15 – Production Capstone (Multi-Tenant Service, AI Gateway & Eval-Gated Releases)
1. Start the stateless Desk production service (SSE chat, background jobs, approval webhooks, `/admin` dashboard):
```bash
python -m challenges.ch15_production.desk serve --host 127.0.0.1 --port 8080
```

2. Deploy with Eval CI gate, inspect production observability/per-tenant cost report, or roll back in one step:
```bash
python -m challenges.ch15_production.desk deploy --version v1.1.0 --variant standard --canary-pct 25
python -m challenges.ch15_production.desk rollback
python -m challenges.ch15_production.desk metrics
```

---

## Running Tests

Execute the full Pytest suite:
```bash
python -m pytest tests/ -v
```

The test suite runs 142 comprehensive tests across all components without needing live API keys:
- Model client configuration and missing variable validation.
- OpenAI Responses API and AnthropicFoundry Messages API mock integrations.
- Exponential backoff retry logic on rate limits (429) and transient errors (500, timeouts).
- CLI commands and latency/cost tracking for Challenge 1.
- Sliding window, system prompt pinning, and session persistence for Challenge 2.
- Pydantic schema validation, SKU discipline, repair feedback loop, and needs_review escalation for Challenge 3.
- Document chunking, citations, and negative refusal guardrails for Challenge 4.
- Structure-aware chunking, BM25 tokenizer, RRF hybrid fusion, temporal metadata filtering, query rewriting, and ablation metrics for Challenge 5.
- Safe AST arithmetic calculator, Pydantic tool validation, parallel tool execution, and GPT/Claude native tool-calling adapters for Challenge 6.
- Custom ReAct loop, `search_orders`, `draft_email` outbox, per-step tracing, and all 4 stop conditions (`max_steps`, `budget_exceeded`, `timeout`, `repeated_tool_call`) for Challenge 7.
- MCP `meridian-ops` server (tools/resources/prompts), stateless `2026-07-28` Streamable HTTP auth & read/write scope enforcement, third-party `filesystem` stdio discovery, and zero-hardcoded-tools MCP agent for Challenge 8.
- Per-step token budget meter, file-backed tool-result pagination, goal-preserving compaction, `notes.md` scratchpad, on-demand tool loading, PII-guarded customer memory, prompt caching telemetry, and 60-step flat-token verification for Challenge 9.
- Tool permission engine (`allow`/`ask`/`deny` + argument rules), `AuditLogHook` & `VerifyBeforeFinishHook`, isolated code sandbox (`no-network`, mounted workdir), dynamic `SKILL.md` folders, `AGENTS.md` project rules, and `SIGKILL`-resumable `--resume <id>` JSONL sessions for Challenge 10.
- SQLite checkpointed durable refund workflow (`classify`, `fetch_order`, parallel `fraud || policy RAG`, AST `compute_amount`, router, interrupt/resume approve/reject/edit-amount HTTP & CLI, exact-once `refund_ledger` idempotency, retries/backoff, 2-round Evaluator-Optimiser, 24h SLA escalation & checkpoint replay) for Challenge 11.
- Orchestrator, isolated parallel Pricing (via Starlette A2A JSON-RPC + Agent Card) & Policy subagents over file-based blackboard, independent Verifier, Summariser, fault-tolerant retries/partial reports, and Single-Agent vs. Multi-Agent wall-clock & cost comparison for Challenge 12.
- OpenTelemetry GenAI semantic spans (`TracedModelClient`, JSONL + OTLP exporter), 55-task cross-challenge dataset, code/LLM-judge/trajectory graders with 20-sample human calibration (`κ`), isolated trial resets (`pass@k` vs. `pass^k`), CI regression gate, and 20-failed-trace error analysis for Challenge 13.
- OWASP LLM Top-10 Threat Model (`docs/THREAT_MODEL.md`), 36-attack Red-Team suite (0% ASR after defense), redacted OTel traces (0 PII leaks), privilege separation, egress allow-lists, deterministic refund customer-match checks, rate/spend quotas, MCP server pinning, and Benign Guardrail Tax measurement for Challenge 14.
- Multi-tenant production platform (`server.py`, SSE streaming, background jobs + approval webhooks, resumable workers), custom AI Gateway (`gpt <-> claude` failover, routing, budgets, cost ledger), strict per-tenant memory/vector isolation, eval-gated deploys + 1-step rollback, 50-session load & chaos tests for Challenge 15.

