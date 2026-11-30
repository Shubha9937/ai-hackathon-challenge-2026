# Desk Engineering Handbook & Challenge Walkthrough
**AI Hackathon 2026 – Meridian Supply Co. Desk Assistant**

This handbook is your companion guide for everything built in this repository. It explains the concepts, the architectural decisions, the code structure, the real bugs encountered, and the exact commands to run for **Challenges 1 through 4**.

---

## Table of Contents
1. [High-Level Project Context](#high-level-project-context)
2. [Challenge 1: One Call (Foundation & Resilient Model API)](#challenge-1-one-call)
3. [Challenge 2: Conversation (Streaming REPL & Session Management)](#challenge-2-conversation)
4. [Challenge 3: Structured Outputs (Pydantic, Validation & Repair Loops)](#challenge-3-structured-outputs)
5. [Challenge 4: Naive RAG (Vector Ingestion, Citations & Guardrails)](#challenge-4-naive-rag)
6. [The "Break It" Laboratory: Why Naive RAG Fails](#the-break-it-laboratory-why-naive-rag-fails)
7. [Engineering Gotchas & Solutions Log](#engineering-gotchas--solutions-log)
8. [CLI Commands Quick Reference](#cli-commands-quick-reference)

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

### 3. How It Works
```mermaid
flowchart LR
    User[User CLI] --> Desk[desk.py]
    Desk --> ClientFactory[models.get_client]
    ClientFactory --> GPT[GPTClient]
    ClientFactory --> Claude[ClaudeClient]
    GPT --> AzureOpenAI[(Azure Responses API)]
    Claude --> Foundry[(AnthropicFoundry API)]
    AzureOpenAI --> Telemetry[Calculate Cost & Latency]
    Foundry --> Telemetry
    Telemetry --> Output[Desk Response & Telemetry Box]
```

### 4. How to Run
```bash
# Using default provider (GPT):
python -m challenges.ch01_one_call.desk ask "What is the capital of France?"

# Using Claude provider:
python -m challenges.ch01_one_call.desk ask --provider claude "What is the capital of France?"
```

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

### 3. Key Concept: Turn-Aligned Sliding Window
When conversation history grows too long:
1. The budget first subtracts the system prompt tokens: $\text{available} = \text{budget} - \text{system\_tokens}$.
2. Messages are retained from newest to oldest until the budget is filled.
3. **Turn Alignment:** If trimming causes the oldest retained message to be an `assistant` message, it is discarded so the conversation always starts with a valid `user` turn (preventing API rejections from Anthropic and hallucinations from GPT).

### 4. How to Run
```bash
python -m challenges.ch02_conversation.chat

# In the chat, try:
# /stats        -> shows turn count and tokens
# /save test1   -> saves to sessions/test1.json
# /reset        -> clears history, keeps system prompt
# /load test1   -> restores saved conversation
```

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

### 3. The Extraction & Repair Pipeline
```mermaid
flowchart TD
    Email[Customer Email] --> Extract[LLM Extraction Call]
    Extract --> Clean[clean_json_text: strip fences]
    Clean --> Pydantic{Pydantic Validation}
    Pydantic -->|Valid| Save[outputs/ch03/extracted_orders.jsonl]
    Pydantic -->|Invalid| Attempts{Attempts < 2?}
    Attempts -->|Yes| RepairPrompt[Feed Error Message back to LLM]
    RepairPrompt --> Extract
    Attempts -->|No| ReviewQueue[outputs/needs_review/email_failed.json]
```

### 4. How to Run
```bash
# Process all 30 emails with 0.5s delay and evaluate against ground truth:
python -m challenges.ch03_structured_outputs.batch_processor --evaluate
```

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

### 3. How to Run
```bash
# Ingest policies into vector database:
python -m challenges.ch04_naive_rag.desk ingest

# Ask a grounded policy question:
python -m challenges.ch04_naive_rag.desk ask "What is the return window under the 2025 return policy?"

# Ask with debug mode (shows retrieved chunks & similarity scores):
python -m challenges.ch04_naive_rag.desk ask --debug "What is the warranty period for centrifugal slurry pumps?"

# Test out-of-scope refusal:
python -m challenges.ch04_naive_rag.desk ask "What is the policy on company spaceships?"
# Returns: not in the documents
```

---

## The "Break It" Laboratory: Why Naive RAG Fails

In Challenge 4, we conducted three experiments to prove why basic vector search ("Naive RAG") breaks down in production. This sets up the exact problems we will solve in **Challenge 5 (Advanced RAG)**:

### Break-It 1: Multi-Document Synthesis Failure
- **Question:** *"If an Enterprise account with Net 60 terms places an emergency expedited order on a Saturday for 120 valves, what discount tier do they get and what emergency expedite surcharge applies?"*
- **What happened:** This question requires information from three separate documents (`credit_terms_policy.md`, `bulk_pricing_policy.md`, and `emergency_orders_policy.md`).
- **Why Naive RAG failed:** Naive semantic search retrieves chunks based solely on overall sentence similarity. Chunks #1 and #2 matched bulk pricing and emergency orders, but chunks #3 and #4 were filled with irrelevant return policies! `credit_terms_policy.md` was ranked 5th and dropped. Missing the Net 60 definition, Desk responded: `"not in the documents"`.
- **Solution needed in Challenge 5:** Query expansion / multi-query decomposition and hybrid retrieval.

### Break-It 2: Exact Alphanumeric & Catalog Lookup Failure
- **Question:** *"What is the return policy for SKU MS-VLV-0200?"*
- **What happened:** Desk refused with `"not in the documents"`.
- **Why Naive RAG failed:** `MS-VLV-0200` is an exact catalog SKU. The policy documents do not list individual part numbers; they use category names like "Valves & Actuators". Dense semantic embedding models do not map SKU codes to category concepts.
- **Solution needed in Challenge 5:** Entity extraction, metadata tagging, or catalog joining before retrieval.

### Break-It 3: Temporal Contradiction & Superseded Documents
- **Question:** *"What is the inspection fee for heavy slurry pumps when returned?"*
- **What happened:** Desk retrieved the archived 2024 policy (`returns_policy_2024.md#0`) and answered that there is a **$75.00 inspection fee**.
- **Why Naive RAG failed:** In reality, the active 2025 policy (`returns_policy_2025.md`) removed inspection fees completely! But because the 2024 document explicitly mentioned "inspection fee", its vector similarity score was higher than the 2025 document. Naive RAG has zero awareness of document status, effective dates, or superseded versions.
- **Solution needed in Challenge 5:** Metadata filtering (`status: active`, `effective_date >= 2025-01-01`).

---

## Engineering Gotchas & Solutions Log

Here are the real engineering problems encountered and solved during development:

| Issue | Root Cause | Solution Implemented |
| :--- | :--- | :--- |
| **Azure OpenAI 400 (`Invalid response_id: responses`)** | The `GPT_ENDPOINT` in `.env` had a trailing `/responses`, and the OpenAI SDK appends `/responses` automatically, creating `/responses/responses`. | Added automatic URL normalization in `models/gpt_client.py` and `models/claude_client.py` to strip trailing path segments. |
| **Anthropic Orphaned Turn Rejection** | Sliding context window trimmed messages by token count alone, leaving an assistant turn as the first message. Anthropic APIs strictly reject conversations starting with `assistant`. | Added turn-alignment logic in `session_manager.py`: if trimming leaves an assistant message at index 0, it is automatically discarded so history always starts with a user turn. |
| **LLM Outputting Markdown Fences Around JSON** | GPT/Claude often wrap JSON responses in ````json ... ```` or add polite conversational filler text. | Created `clean_json_text()` in `extractor.py` using regex fence stripping and brace-to-brace index slicing (`{` to `}`). |
| **ChromaDB Offline Execution in Sandbox** | ChromaDB defaults to downloading embedding models from HuggingFace on first use, which blocked inside the standard sandbox. | Downloaded ONNX `all-MiniLM-L6-v2` into `~/.cache/chroma/onnx_models/`. Once cached locally, ChromaDB runs 100% offline with zero network required. |
| **Duplicate Chunks on Repeated Ingestion** | Calling `collection.add()` multiple times can append duplicate chunks if IDs or collections are not managed cleanly. | Implemented collection drop-and-recreate pattern in `PolicyVectorStore.ingest()`, guaranteeing that re-running ingestion is strictly idempotent. |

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
# 1. Ingest
python -m challenges.ch04_naive_rag.desk ingest

# 2. Ask with citations
python -m challenges.ch04_naive_rag.desk ask "What is the return window under the 2025 return policy?"

# 3. Ask with debug scores
python -m challenges.ch04_naive_rag.desk ask --debug "What is the warranty period for centrifugal slurry pumps?"

# 4. Out of scope refusal
python -m challenges.ch04_naive_rag.desk ask "What is the policy on company spaceships?"

# -------------------------------------------------------------
# Test Suite (All 44 Tests, $0 cost, offline)
# -------------------------------------------------------------
python -m pytest tests/ -v
```

---
*Created for AI Hackathon 2026. This document is updated as new challenges are completed.*
