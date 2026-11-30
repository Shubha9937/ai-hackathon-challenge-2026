# NOTES: AI Hackathon 2026 – Desk

This document records the architectural objectives, implementation decisions, acceptance test results, "break-it" experiments, observations, and forward-looking improvements for Challenges 1, 2, 3, and 4.

---

## 1. Challenge Objectives

### Challenge 1 – One Call
- Establish a resilient CLI command to query Desk using a defined persona for Meridian Supply Co.
- Enable model selection between GPT (`gpt-6.2-sol` via OpenAI Responses API) and Claude (`claude-sonnet-5-5` via AnthropicFoundry Messages API).
- Accurately measure and report latency, token usage (input, output, total), and estimated USD cost based on configurable per-million token rates.
- Handle timeouts, rate limits (429), and transient 5xx errors with up to 3 attempts using exponential backoff.
- Strictly keep conversation history out of Challenge 1.

### Challenge 2 – Conversation
- Build an interactive, streaming chat loop supporting multi-turn conversation history.
- Implement session persistence via JSON in `sessions/` with `/save <name>` and `/load <name>`.
- Provide `/reset` and `/stats` commands.
- Implement a sliding context window based on configurable token limits.
- **Critical rule:** The system prompt defining Desk's persona must be strictly pinned and never trimmed during context window reduction.

### Challenge 3 – Structured Outputs
- Define a Pydantic `OrderRequest` schema covering customer, intent (`order`, `status`, `complaint`, `return`, `other`), line items, quantity, unit, requested date, urgency, and confidence score.
- Explicitly define and handle multi-intent communications.
- Strictly enforce SKU discipline: do not invent or fabricate SKUs when the customer supplies only a natural language description.
- Implement an extraction and validation pipeline with a maximum of two repair attempts feeding validation errors back to the model.
- Escalate unresolvable outputs to an `outputs/needs_review/` review queue.
- Execute batch processing across 30 synthetic emails, outputting to JSONL, and compute field-level accuracy metrics against ground truth.

### Challenge 4 – Naive RAG
- Ingest Meridian Supply Co. policy documents (`data/policies/`, 12 Markdown files).
- Chunk documents (~500 tokens with 50-token overlap), embed them using local ONNX MiniLM (`all-MiniLM-L6-v2`), and store in ChromaDB.
- Update Desk prompt to ground answers strictly on retrieved excerpts and enforce inline citations (`[document.md#chunk_id]`).
- Enforce strict refusal guardrail: output exactly `"not in the documents"` if information is missing or out-of-scope.
- Provide a CLI with `ingest` and `ask` subcommands and a `--debug` flag displaying retrieved chunks, similarity scores, and distances.
- Guarantee idempotency on re-ingestion.

---

## 2. Implementation Decisions

| Component | Decision | Rationale |
| :--- | :--- | :--- |
| **Model Abstraction** | Abstract base class `BaseModelClient` in `models/base_client.py` with standard `ChatMessage`, `TokenUsage`, and `ModelResponse`. | Isolates all challenge code from vendor-specific SDK changes; future challenges interact solely with `BaseModelClient`. |
| **GPT Client** | Uses `openai.OpenAI` SDK targeting the `responses.create` endpoint. | Aligns with the company-supplied GPT deployment specifications without falling back to generic chat completion wrappers. |
| **Claude Client** | Uses `anthropic.AnthropicFoundry` SDK targeting `messages.create` and `messages.stream`. | Aligns with company-provided custom Foundry endpoint while preserving streaming and error semantics. |
| **Retry Strategy** | Custom retry loop in `_execute_with_retry` with exponential backoff: $2^{\text{attempt}-1}$ seconds (1s, 2s, 4s). | Standardizes retry behavior and logging across both providers without relying on SDK defaults. |
| **Sliding Window** | Token budgeting calculates system prompt tokens first, allocates remaining budget to conversation history, and ensures trimmed history begins with a user turn. | Prevents model hallucinations from lost persona and avoids API rejection from orphaned assistant turns (e.g. Anthropic user-first rule). |
| **Multi-Intent Rule** | Priority hierarchy for primary intent: `order` > `complaint` > `return` > `status` > `other`. All additional concurrent intents captured in `secondary_intents`. | Eliminates ambiguity in multi-request emails while capturing complete customer intent. |
| **SKU Discipline** | `LineItem.sku` defaults to `None`. The extraction prompt strictly forbids generating an SKU unless the customer explicitly provided one matching `MS-XXX-YYYY`. | Prevents catastrophic warehouse errors where an LLM hallucinates an arbitrary SKU based on item keywords. |
| **Review Escalation** | `outputs/needs_review/<email_id>_failed.json` records original text, full validation error log, last candidate output, and complete repair attempt history. | Provides operations personnel with full diagnostic context to manually resolve unparseable orders. |
| **Local Embedding Engine** | Cached local ONNX MiniLM (`all-MiniLM-L6-v2`) in `~/.cache/chroma/onnx_models/`. | Bypasses non-existent cloud embedding endpoints, ensures zero external API cost for embeddings, and runs 100% offline within test harnesses. |
| **ChromaDB Idempotency** | Collection drop-and-recreate pattern in `PolicyVectorStore.ingest()`. | Guarantees chunk counts remain constant across repeated ingestions without phantom duplicate chunks or orphaned embeddings. |
| **Refusal Precision** | Dedicated negative guardrail in `RAG_SYSTEM_PROMPT` instructing the model to output strictly `"not in the documents"` when context is insufficient. | Eliminates conversational hedging, polite filler, and hallucinated policy assertions. |

---

## 3. Acceptance Test Results

All 44 automated tests pass across five test suites (`tests/test_models.py`, `tests/test_ch01.py`, `tests/test_ch02.py`, `tests/test_ch03.py`, `tests/test_ch04.py`):

```text
============================= test session starts ==============================
platform linux -- Python 3.10.12, pytest-8.3.4, pluggy-1.5.0
rootdir: /home/sp/ai-hackathon-2026
plugins: anyio-4.16.0
collected 44 items

tests/test_ch01.py ......                                                [ 13%]
tests/test_ch02.py ......                                                [ 27%]
tests/test_ch03.py ........                                              [ 45%]
tests/test_ch04.py ................                                      [ 81%]
tests/test_models.py ........                                            [100%]

============================== 44 passed in 5.05s ==============================
```

### Challenge 4 Acceptance Verification:
1. **5 Policy Test Questions:**
   - 2025 Return window: 45 calendar days `[returns_policy_2025.md#0]` (PASSED)
   - Pump mechanical warranty: 24 months `[warranty_policy.md#0]` (PASSED)
   - Domestic ground Hazmat surcharge: $48.50 per parcel `[hazardous_materials_policy.md#0]` (PASSED)
   - Concealed freight damage reporting window: 5 business days `[damaged_goods_claims_policy.md#0]` (PASSED)
   - Custom fabrication order cancellation: Non-cancellable once machining begins `[cancellation_policy.md#0]` (PASSED)
2. **2 Out-of-Scope Questions Refused:**
   - Company spaceships policy: `"not in the documents"` (PASSED)
   - Employee Antarctica remote work policy: `"not in the documents"` (PASSED)
3. **Idempotency Verified:** Re-running `ingest` drops collection and re-indexes exactly 12 chunks (PASSED).
4. **Retrieval Latency:** Vector query execution < 30ms; total pipeline latency < 3.0s (PASSED).

---

## 4. Break-It Experiments & Observations

### Experiment 1: Rate Limit & Transient Network Fault Simulation (Ch 1)
- **Setup:** Configured `GPTClient` with a mock raising `openai.RateLimitError` twice before returning a successful `Response`.
- **Observation:** `_execute_with_retry` logged retry warnings, applied exponential backoff ($1.0\text{s} \to 2.0\text{s}$), and returned the response cleanly on attempt 3.

### Experiment 2: Sliding Window Boundary Trimming (Ch 2)
- **Setup:** Fed a conversation history exceeding the token budget by 100 tokens.
- **Fix Implemented:** In `apply_sliding_window`, added turn-level alignment: if the first remaining message is `role == "assistant"` and more messages exist, it is discarded so the conversation begins with a clean user query.

### Experiment 3: LLM Code-Fence Stripping in Structured Extraction (Ch 3)
- **Setup:** Tested raw LLM outputs containing markdown fences, conversational filler, and trailing notes.
- **Fix Implemented:** Built `clean_json_text()` with regex fence extraction and substring brace detection, achieving 100% parse resilience.

### Experiment 4: Naive RAG Failure on Multi-Document Synthesis (Ch 4 Break-It #1)
- **Question:** *"If an Enterprise account with Net 60 terms places an emergency expedited order on a Saturday for 120 valves, what discount tier do they get and what emergency expedite surcharge applies?"*
- **Failure Mode:** Naive vector search retrieved `bulk_pricing_policy.md` and `emergency_orders_policy.md`, but filled the remaining two slots with irrelevant return policies (`returns_policy_2024.md` and `returns_policy_2025.md`). `credit_terms_policy.md` (which defines Net 60) was crowded out of the top-4 chunks.
- **Result:** Desk refused with `"not in the documents"`, failing to synthesize facts spread across three distinct documents.

### Experiment 5: Naive RAG Failure on Tabular / Catalog Coordinate Lookups (Ch 4 Break-It #2)
- **Question:** *"What is the return policy for SKU MS-VLV-0200?"*
- **Failure Mode:** Naive semantic embeddings could not connect the alphanumeric SKU token `MS-VLV-0200` to the natural language phrase `"Valves & Actuators"` in the policy documents.
- **Result:** Desk refused with `"not in the documents"`. Demonstrates that naive semantic vectors fail on exact alphanumeric keyword lookups and catalog cross-references without hybrid search or entity resolution.

### Experiment 6: Temporal Contradiction & Superseded Documents (Ch 4 Break-It #3)
- **Question:** *"What is the inspection fee for heavy slurry pumps when returned?"*
- **Failure Mode:** The 2024 returns policy (`returns_policy_2024.md`) included a `$75.00` inspection fee, whereas the 2025 current policy (`returns_policy_2025.md`) eliminated inspection fees for pumps. The vector store scored the 2024 archived document at 0.4116 similarity and failed to include the 2025 policy in the top chunks.
- **Result:** Desk quoted the obsolete $75.00 fee from `[returns_policy_2024.md#0]`. Demonstrates that naive RAG lacks temporal filters, document version precedence, and metadata awareness.

---

## 5. Future Roadmap & Readiness for Challenges 5–15

The current architecture directly prepares Desk for upcoming challenges:
- **Challenge 5 (Advanced RAG):** Addresses Naive RAG failures through query expansion, temporal metadata filtering (ignoring superseded 2024 docs), document routing, and reciprocal rank fusion (RRF) hybrid search.
- **Challenge 6 (Single-Tool Agent):** SQLite schema in `data/orders.db` is seeded with 500 orders and 10 planted pricing discrepancies ready for SQL execution tools.
- **Challenge 7+ (Multi-Tool & Multi-Agent Collaboration):** Unified `BaseModelClient`, `SessionManager`, and `PolicyVectorStore` enable dynamic agents with specialized tools and isolated working state.
