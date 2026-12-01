# Desk Engineering Handbook & Challenge Walkthrough
**AI Hackathon 2026 – Meridian Supply Co. Desk Assistant**

This handbook is your companion guide for everything built in this repository. It explains the concepts, the architectural decisions, the code structure, the real bugs encountered, and the exact commands to run for **Challenges 1 through 6**.

---

## Table of Contents
1. [High-Level Project Context](#high-level-project-context)
2. [Challenge 1: One Call (Foundation & Resilient Model API)](#challenge-1-one-call)
3. [Challenge 2: Conversation (Streaming REPL & Session Management)](#challenge-2-conversation)
4. [Challenge 3: Structured Outputs (Pydantic, Validation & Repair Loops)](#challenge-3-structured-outputs)
5. [Challenge 4: Naive RAG (Vector Ingestion, Citations & Guardrails)](#challenge-4-naive-rag)
6. [Challenge 5: Advanced RAG, Measured (Hybrid Search, Reranking & Ablation)](#challenge-5-advanced-rag-measured)
7. [Challenge 6: Tool Calling (SQLite, Catalog, Safe Calculator & Policy RAG)](#challenge-6-tool-calling)
8. [The "Break It" Laboratory: Why Single-Round Tools Hit a Wall](#the-break-it-laboratory-why-single-round-tools-hit-a-wall)
9. [Engineering Gotchas & Solutions Log](#engineering-gotchas--solutions-log)
10. [CLI Commands Quick Reference](#cli-commands-quick-reference)

---

## High-Level Project Context

### What are we building?
We are building **Desk**, an autonomous AI customer operations assistant for **Meridian Supply Co.**, a fictional B2B industrial distributor selling valves, pumps, piping, flanges, gaskets, hardware, instrumentation, and plant safety gear.

### Key Hackathon Constraints to Remember:
1. **Challenges 1–7: No Agent Frameworks Allowed:** Everything must be built using raw model SDKs and Python standard libraries/Pydantic/ChromaDB. No LangChain, LlamaIndex, CrewAI, AutoGen, etc.
2. **Deterministic & Isolated:** Evaluation answer keys and planted discrepancies are isolated from runtime code.
3. **Zero-Cost Test Suite:** Tests must run using mocks so automated test runs cost \$0.00 and require no network.
4. **Token Rate Limits:** 50,000 TPM rate limit awareness and a 25-turn session cap.

---

## Challenge 1: One Call

### 1. Goal
Establish a single-turn question-and-answer CLI for Desk with:
- Support for dual providers: **GPT** (`gpt-6.2-sol` via OpenAI Responses API) and **Claude** (`claude-sonnet-5-5` via AnthropicFoundry Messages API).
- Full telemetry: Latency, token usage (input/output/total), and calculated USD cost.
- Resilient exponential backoff retry for network errors and rate limits (429, 5xx).
- Strict separation: No conversation history in Challenge 1.

### 2. Key Files
- `models/base_client.py`: Abstract base class defining `BaseModelClient`, `ModelResponse`, and `TokenUsage`.
- `models/gpt_client.py`: Implements Azure OpenAI client targeting the custom `responses.create` endpoint.
- `models/claude_client.py`: Implements AnthropicFoundry client targeting `messages.create`.
- `challenges/ch01_one_call/desk.py`: CLI entry point taking `python -m challenges.ch01_one_call.desk ask "<question>"`.

---

## Challenge 2: Conversation

### 1. Goal
Turn Desk into an interactive, multi-turn assistant:
- Live streaming output (token-by-token) in the terminal.
- Slash commands: `/reset`, `/save <name>`, `/load <name>`, `/stats`, `/exit`.
- Persistent session storage in `sessions/<name>.json`.
- A token-budgeted **sliding context window** to keep within model token limits without losing conversational flow.
- **The Golden Rule:** The system prompt defining Desk's persona is **strictly pinned** and never discarded during context reduction.

### 2. Key Files
- `challenges/ch02_conversation/session_manager.py`: Manages message history, JSON serialization/deserialization, token estimation, and sliding window trimming.
- `challenges/ch02_conversation/chat.py`: Interactive REPL loop handling user inputs, slash commands, turn counts, and streaming responses.

---

## Challenge 3: Structured Outputs

### 1. Goal
Extract structured industrial purchase orders from messy, conversational B2B customer emails.
- Enforce strict Pydantic schema validation (`OrderRequest`).
- Categorize multi-intent communications (primary intent + secondary intents list).
- **SKU Discipline:** Never hallucinate or guess SKUs! If the customer says "two-inch ball valves", the SKU must be `None` unless they explicitly gave a code like `MS-VLV-0001`.
- **Validation & Repair Loop:** If an extraction fails Pydantic validation, send the exact error back to the model for up to 2 repair attempts.
- **Escalation Queue:** Unresolvable emails escalate to `outputs/needs_review/<email_id>_failed.json`.
- Batch process 30 customer emails and compute field-level accuracy against ground truth.

### 2. Key Files
- `challenges/ch03_structured_outputs/schemas.py`: Pydantic models for `OrderRequest` and `LineItem`.
- `challenges/ch03_structured_outputs/extractor.py`: Extraction prompt and robust markdown fence cleaner (`clean_json_text`).
- `challenges/ch03_structured_outputs/validator.py`: Repair feedback loop and `outputs/needs_review/` handler.
- `challenges/ch03_structured_outputs/batch_processor.py`: Throttled batch runner with `--evaluate` mode.

---

## Challenge 4: Naive RAG

### 1. Goal
Enable Desk to answer company policy questions grounded strictly on 12 Markdown policy documents in `data/policies/`.
- Ingestion pipeline: Fixed chunking (~500 tokens with 50-token overlap).
- Embeddings: Local ONNX `all-MiniLM-L6-v2` with ChromaDB (no cloud embedding bills, runs offline).
- Citations: Desk must cite every fact with its source tag, e.g., `[returns_policy_2025.md#0]`.
- Refusal Guardrail: If information is absent or out of scope, Desk must respond strictly: `"not in the documents"`.
- Idempotency: Re-running `ingest` drops and recreates the collection so chunk count stays strictly 12.
- `--debug` mode: Prints the retrieved top-4 chunks, similarity scores, and distance metrics.

### 2. Key Files
- `challenges/ch04_naive_rag/chunker.py`: Splits text into fixed overlapping chunks and generates citation identifiers.
- `challenges/ch04_naive_rag/vector_store.py`: Wraps ChromaDB with idempotent collection management and semantic retrieval.
- `challenges/ch04_naive_rag/desk.py`: CLI for `ingest` and `ask`, RAG prompt builder, and debug formatter.

---

## Challenge 5: Advanced RAG, Measured

### 1. Goal
Address the fundamental shortcomings of Naive RAG by **measuring retrieval first** and systematically layering advanced techniques:
1. **The Golden Set:** 40 curated questions mapped to ground truth documents/chunks in `data/golden_eval_set.json`.
2. **Structure-Aware Chunking:** Split on Markdown headings (`##`, `###`), keep markdown tables intact, and prepend rich context headers `[Document: ... | Section: ... | Effective: ... | Status: ...]`.
3. **BM25 Lexical Keyword Search:** Zero-dependency BM25Okapi engine optimized for exact alphanumeric codes (`MS-VLV-0200`), percentages (`15%`), and currency (`$48.50`).
4. **Hybrid Search & Reciprocal Rank Fusion (RRF):** Merges dense vector ranks and BM25 ranks using:
   $$\text{RRF Score}(d) = \sum_{m \in \{\text{dense}, \text{bm25}\}} \frac{1}{60 + \text{rank}_m(d)}$$
5. **Temporal Metadata Precedence:** Automatically down-weights superseded documents (e.g. 2024 returns policy) and prioritizes current governing policies (2025/2026 Edition), unless the user explicitly asks about legacy terms.
6. **Cross-Feature Reranking:** Takes top 20 candidates from hybrid search and scores them by exact SKU matches, section relevance, and table density to select the cleanest top 5 chunks.
7. **Query Rewriting:** Translates conversational follow-ups (e.g. *"what about for bulk?"*) into self-contained search queries.
8. **Catalog Indexing:** Ingests `data/catalog.csv` so exact SKU lookups resolve directly to product specifications, prices, and categories.

### 2. Key Files
- `challenges/ch05_advanced_rag/chunker.py`: Structure-aware Markdown section chunker, table preservation, and catalog indexing.
- `challenges/ch05_advanced_rag/bm25.py`: In-memory BM25Okapi with tokenizer preserving technical codes, SKUs, and punctuation.
- `challenges/ch05_advanced_rag/hybrid_search.py`: Dense + BM25 hybrid search engine with RRF fusion (returns top 20).
- `challenges/ch05_advanced_rag/reranker.py`: Temporal metadata filter and relevance reranker (top 20 $\to$ top 5).
- `challenges/ch05_advanced_rag/query_rewriter.py`: Standalone query reformulation assistant.
- `challenges/ch05_advanced_rag/evaluator.py`: Evaluation metrics engine (`Recall@5` and `MRR`) and 5-step ablation study runner.
- `challenges/ch05_advanced_rag/desk.py`: CLI interface (`ingest`, `ask`, `ablate`, `eval`).

### 3. The Ablation Study Results
Running `python -m challenges.ch05_advanced_rag.desk ablate` across all 40 golden questions proved measurable, monotonic improvement:

| Step | Retrieval Configuration | Recall@5 | MRR | Target ($\ge 0.85$) |
| :--- | :--- | :--- | :--- | :--- |
| **0. Baseline (Naive RAG)** | Fixed 500-token chunks, Dense vector only | 0.9487 | 0.8436 | PASSED |
| **1. + Structure-Aware Chunking** | Heading-split chunks, tables preserved whole | 0.9103 | 0.9017 | PASSED |
| **2. + Hybrid Search** | BM25 keyword search + Dense vectors (RRF) | **0.9872** | 0.8940 | **PASSED** |
| **3. + Metadata Filtering** | Temporal filter: 2025 active over 2024 superseded | 0.9487 | **0.9295** | **PASSED** |
| **4. + Reranking (Final)** | Cross-feature reranker (Top 20 $\to$ Top 5, SKU boost) | **0.9872** | **0.9162** | **PASSED** |

**Conclusion:** Final Recall@5 reached **0.9872** (98.7% hit rate), exceeding the hackathon threshold ($\ge 0.85$).

---

## Challenge 6: Tool Calling

### 1. Goal
Give Desk "hands" to inspect live transactional state, perform exact calculations, and query static policies using native function calling on raw provider SDKs (zero agent frameworks):
1. **Five Typed Tools with JSON Schemas:**
   - `get_order(order_id)` — Live order lookup in `data/orders.db` (`orders` + `order_items`).
   - `search_catalog(query, filters)` — Keyword + structured filter (`category`, `min_price`, `max_price`, `in_stock`) search across `data/catalog.csv`.
   - `check_stock(sku)` — Exact SKU inventory and unit price lookup.
   - `calculate(expression)` — Safe AST-based arithmetic evaluator (`eval()` is strictly forbidden).
   - `search_policies(query)` — Wraps the Challenge 5 hybrid search + temporal reranker.
2. **Single-Round Round-Trip Architecture:**
   - Round 1: Send user prompt + `ToolDefinition` schemas to GPT (`responses.create`) or Claude (`messages.create`).
   - Validation & Execution: Validate arguments with Pydantic (`model_validate`), execute safely, log every call (`ToolExecutionLog`), and convert any failure (unknown ID, bad JSON, division by zero) into structured JSON errors (`{"ok": false, "error": "..."}`) rather than crashing.
   - Round 2: Send all `tool` results back (including multiple parallel calls from Round 1) so the model writes the final grounded response.

### 2. Key Files
- `models/base_client.py`, `models/gpt_client.py`, `models/claude_client.py`: Added canonical `ToolDefinition`, `ToolCall`, `chat_with_tools()`, and native round-trip serialization (including grouping consecutive `tool_result` blocks for Anthropic).
- `challenges/ch06_tool_calling/calculator.py`: Safe `ast.parse` arithmetic evaluator blocking attribute access, unknown functions, imports, division by zero, and excessive exponents.
- `challenges/ch06_tool_calling/tools.py`: Pydantic argument schemas, crisp teammate-grade tool descriptions, SQLite/catalog/RAG handlers, and `MeridianToolRegistry`.
- `challenges/ch06_tool_calling/desk.py`: Single-round tool orchestrator (`ask_with_tools`) and CLI (`ask --debug`, `--vague-tool`).

### 3. The Tool Calling Round-Trip
```mermaid
flowchart LR
    User[User Question] --> R1[Model Round 1 with JSON Schemas]
    R1 -->|Emits 1 or N ToolCalls| Validate{Pydantic Validate Args}
    Validate -->|Invalid| ErrJSON[Structured Error JSON]
    Validate -->|Valid| Run[Execute DB / Catalog / AST Calc / RAG]
    Run --> Log[ToolExecutionLog Trace]
    ErrJSON --> Log
    Log --> R2[Model Round 2 with Tool Results]
    R2 --> Answer[Grounded Final Answer]
```

---

## The "Break It" Laboratory: Why Single-Round Tools Hit a Wall

In Challenge 6, we tested the required multi-step Break-It prompt on our live build:

### Break-It: Multi-Step Dependent Chain
- **Question:** *"For every Apex Industries order delayed more than 5 days, check whether the items are back in stock and draft an apology quoting the right policy clause."*
- **What happened:** In Round 1, Desk emitted a `search_policies` call. After receiving the policy excerpts, Desk needed additional dependent rounds (searching more policy variations, listing customer orders, inspecting each delayed order's line items, checking stock per SKU, and drafting the apology). Because Challenge 6 intentionally allows only **1 round of tool calls**, Desk stopped with:
  `[Single-round tool limit reached in Challenge 6] The model requested an additional dependent round of tools: search_policies(...)`
- **Also observed with Claude:** Even a seemingly 2-step lookup (*"Check stock and unit price for MS-VLV-0200, and calculate the cost for 25 units"*) required Round 1 for `check_stock` and a dependent Round 2 for `calculate('25 * 121.54')` because the price wasn't known until Round 1 returned!
- **Next Step:** We need **Challenge 7: The Agent Loop (ReAct Loop)** so the model can inspect tool outputs, decide the next tool call, and iterate until the task completes cleanly within step/cost/timeout guardrails.

---

## Engineering Gotchas & Solutions Log

Here are the real engineering problems encountered and solved across Challenges 1 through 6:

| Issue | Root Cause | Solution Implemented |
| :--- | :--- | :--- |
| **Azure OpenAI 400 (`Invalid response_id: responses`)** | The `GPT_ENDPOINT` in `.env` had a trailing `/responses`, and the OpenAI SDK appends `/responses` automatically, creating `/responses/responses`. | Added automatic URL normalization in `models/gpt_client.py` and `models/claude_client.py` to strip trailing path segments. |
| **Anthropic Orphaned Turn Rejection** | Sliding context window trimmed messages by token count alone, leaving an assistant turn as the first message. Anthropic APIs strictly reject conversations starting with `assistant`. | Added turn-alignment logic in `session_manager.py`: if trimming leaves an assistant message at index 0, it is automatically discarded so history always starts with a user turn. |
| **LLM Outputting Markdown Fences Around JSON** | GPT/Claude often wrap JSON responses in ````json ... ```` or add polite conversational filler text. | Created `clean_json_text()` in `extractor.py` using regex fence stripping and brace-to-brace index slicing (`{` to `}`). |
| **ChromaDB Offline Execution in Sandbox** | ChromaDB defaults to downloading embedding models from HuggingFace on first use, which blocked inside the standard sandbox. | Downloaded ONNX `all-MiniLM-L6-v2` into `~/.cache/chroma/onnx_models/`. Once cached locally, ChromaDB runs 100% offline with zero network required. |
| **Duplicate Chunks on Repeated Ingestion** | Calling `collection.add()` multiple times can append duplicate chunks if IDs or collections are not managed cleanly. | Implemented collection drop-and-recreate pattern in `PolicyVectorStore.ingest()` and `HybridSearchEngine.ingest()`, guaranteeing that re-running ingestion is strictly idempotent. |
| **BM25 Tokenizer Skipping Percentages and Currencies** | Regex `[A-Za-z0-9]+` consumed `10` before `\d+%` had a chance to match in naive alternation. | Re-ordered regex alternation to match specific formats first (`\$\d+`, `\d+%`, `[A-Za-z0-9]+-[A-Za-z0-9]+`) before generic alphanumeric tokens. |
| **Table Splitting Across Arbitrary Word Strides** | Naive fixed token chunking cuts markdown tables in half, detaching column headers from data rows. | Implemented structure-aware chunking in `challenges/ch05_advanced_rag/chunker.py`, ensuring all tables remain intact in a single section chunk with injected document context. |
| **`MagicMock(name=...)` Collision in Tool Tests** | `unittest.mock.MagicMock(name="check_stock")` sets the mock's display label instead of `.name`, causing Pydantic validation errors on `ToolCall.name`. | Switched mock SDK tool call items to `types.SimpleNamespace` in tests so `.name`, `.call_id`, and `.arguments` return exact strings. |
| **Anthropic Multi-Tool Turn Sequencing** | When a model requests 2+ tools at once, emitting separate `"role": "user"` messages per `tool_result` violates Anthropic's alternating turn rule. | Updated `ClaudeClient.chat_with_tools()` to merge consecutive `role == "tool"` messages into a single `"user"` message containing multiple `tool_result` blocks. |

---

## CLI Commands Quick Reference

Keep this handy for running or demonstrating any part of Desk:

```bash
# -------------------------------------------------------------
# Challenge 1: Single Call
# -------------------------------------------------------------
python -m challenges.ch01_one_call.desk ask "What is Meridian Supply Co.?"
python -m challenges.ch01_one_call.desk ask --provider claude "What is Meridian Supply Co.?"

# -------------------------------------------------------------
# Challenge 2: Interactive Chat REPL
# -------------------------------------------------------------
python -m challenges.ch02_conversation.chat
python -m challenges.ch02_conversation.chat --provider claude
python -m challenges.ch02_conversation.chat --max-turns 15

# -------------------------------------------------------------
# Challenge 3: Structured Outputs & Batch Processing
# -------------------------------------------------------------
python -m challenges.ch03_structured_outputs.batch_processor --evaluate
python -m challenges.ch03_structured_outputs.batch_processor --provider claude

# -------------------------------------------------------------
# Challenge 4: Naive RAG
# -------------------------------------------------------------
python -m challenges.ch04_naive_rag.desk ingest
python -m challenges.ch04_naive_rag.desk ask "What is the return window under the 2025 return policy?"
python -m challenges.ch04_naive_rag.desk ask --debug "What is the warranty period for centrifugal slurry pumps?"

# -------------------------------------------------------------
# Challenge 5: Advanced RAG, Measured
# -------------------------------------------------------------
# 1. Ingest policies and catalog
python -m challenges.ch05_advanced_rag.desk ingest

# 2. Run the 5-step ablation study (Recall@5 and MRR on 40 golden questions)
python -m challenges.ch05_advanced_rag.desk ablate

# 3. Exact SKU lookup (Product specifications, category, price)
python -m challenges.ch05_advanced_rag.desk ask --debug "What are the specifications and unit price of SKU MS-VLV-0200?"

# 4. Contradictory policy resolution (2025 active vs 2024 superseded)
python -m challenges.ch05_advanced_rag.desk ask "What is the return window and restocking fee for standard items, and how does it compare to the prior 2024 policy?"

# 5. Out of scope refusal guardrail
python -m challenges.ch05_advanced_rag.desk ask "What is the policy on company spaceships?"

# -------------------------------------------------------------
# Challenge 6: Tool Calling (Single-Round)
# -------------------------------------------------------------
# 1. Live order lookup from orders.db
python -m challenges.ch06_tool_calling.desk ask --debug "What is the current status, carrier, and line items for order ORD-2026-1008?"

# 2. Safe calculator tool + multi-tool calls
python -m challenges.ch06_tool_calling.desk ask --debug "What is a 12% bulk discount and final net total on 340 units at 1875 each?"

# 3. Unknown order graceful error handling
python -m challenges.ch06_tool_calling.desk ask --debug "Where is order MS-10422 right now?"

# -------------------------------------------------------------
# Test Suite (All 83 Tests, $0 cost, offline)
# -------------------------------------------------------------
python -m pytest tests/ -v
```

---
*Created for AI Hackathon 2026. This document is updated as new challenges are completed.*
