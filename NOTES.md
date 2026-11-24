# NOTES: AI Hackathon 2026 – Desk

This document records the architectural objectives, implementation decisions, acceptance test results, "break-it" experiments, observations, and forward-looking improvements for Challenges 1, 2, and 3.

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

---

## 2. Implementation Decisions

| Component | Decision | Rationale |
| :--- | :--- | :--- |
| **Model Abstraction** | Abstract base class `BaseModelClient` in `models/base_client.py` with standard `ChatMessage`, `TokenUsage`, and `ModelResponse`. | Isolates all challenge code from vendor-specific SDK changes; future challenges (4–15) interact solely with `BaseModelClient`. |
| **GPT Client** | Uses `openai.OpenAI` SDK targeting the `responses.create` endpoint. | Aligns with the company-supplied GPT deployment specifications without falling back to generic chat completion wrappers. |
| **Claude Client** | Uses `anthropic.AnthropicFoundry` SDK targeting `messages.create` and `messages.stream`. | Aligns with company-provided custom Foundry endpoint while preserving streaming and error semantics. |
| **Retry Strategy** | Custom retry loop in `_execute_with_retry` with exponential backoff: $2^{\text{attempt}-1}$ seconds (1s, 2s, 4s). | Standardizes retry behavior and logging across both providers without relying on SDK defaults. |
| **Sliding Window** | Token budgeting calculates system prompt tokens first, allocates remaining budget to conversation history, and ensures trimmed history begins with a user turn. | Prevents model hallucinations from lost persona and avoids API rejection from orphaned assistant turns (e.g. Anthropic user-first rule). |
| **Multi-Intent Rule** | Priority hierarchy for primary intent: `order` > `complaint` > `return` > `status` > `other`. All additional concurrent intents captured in `secondary_intents`. | Eliminates ambiguity in multi-request emails while capturing complete customer intent. |
| **SKU Discipline** | `LineItem.sku` defaults to `None`. The extraction prompt strictly forbids generating an SKU unless the customer explicitly provided one matching `MS-XXX-YYYY`. | Prevents catastrophic warehouse errors where an LLM hallucinates an arbitrary SKU based on item keywords. |
| **Review Escalation** | `outputs/needs_review/<email_id>_failed.json` records original text, full validation error log, last candidate output, and complete repair attempt history. | Provides operations personnel with full diagnostic context to manually resolve unparseable orders. |

---

## 3. Acceptance Test Results

All 27 automated tests pass across four test suites (`tests/test_models.py`, `tests/test_ch01.py`, `tests/test_ch02.py`, `tests/test_ch03.py`):

```text
============================= test session starts ==============================
platform linux -- Python 3.10.12, pytest-8.3.4, pluggy-1.5.0
collected 27 items

tests/test_ch01.py::test_desk_system_prompt_content PASSED               [  3%]
tests/test_ch01.py::test_ask_question_with_mock_client PASSED            [  7%]
tests/test_ch01.py::test_format_response_output PASSED                   [ 11%]
tests/test_ch01.py::test_cli_ask_command PASSED                          [ 14%]
tests/test_ch01.py::test_cli_ask_with_provider_flag PASSED               [ 18%]
tests/test_ch01.py::test_cli_empty_question PASSED                       [ 22%]
tests/test_ch02.py::test_estimate_tokens PASSED                          [ 25%]
tests/test_ch02.py::test_session_save_and_load PASSED                    [ 29%]
tests/test_ch02.py::test_sliding_window_pin_system_prompt PASSED         [ 33%]
tests/test_ch02.py::test_sliding_window_within_budget PASSED             [ 37%]
tests/test_ch02.py::test_conversation_desk_flow_with_mock PASSED         [ 40%]
tests/test_ch03.py::test_order_request_schema_valid PASSED               [ 44%]
tests/test_ch03.py::test_order_request_sku_discipline PASSED             [ 48%]
tests/test_ch03.py::test_order_request_schema_invalid PASSED             [ 51%]
tests/test_ch03.py::test_clean_json_text_helper PASSED                   [ 55%]
tests/test_ch03.py::test_validator_repair_loop_success_on_attempt_1 PASSED [ 59%]
tests/test_ch03.py::test_validator_repair_loop_exhausted_to_needs_review PASSED [ 62%]
tests/test_ch03.py::test_accuracy_evaluator PASSED                       [ 66%]
tests/test_ch03.py::test_batch_processor_workflow PASSED                 [ 70%]
tests/test_models.py::test_settings_pricing_and_defaults PASSED          [ 74%]
tests/test_models.py::test_missing_env_variables_validation PASSED       [ 77%]
tests/test_models.py::test_get_client_factory PASSED                     [ 81%]
tests/test_models.py::test_gpt_client_mock_generate PASSED               [ 85%]
tests/test_models.py::test_gpt_client_exponential_backoff_retry PASSED   [ 88%]
tests/test_models.py::test_gpt_client_timeout_handling PASSED            [ 92%]
tests/test_models.py::test_claude_client_mock_generate PASSED            [ 96%]
tests/test_models.py::test_claude_client_unsupported_capability PASSED   [100%]

============================== 27 passed in 2.14s ==============================
```

---

## 4. Break-It Experiments & Observations

### Experiment 1: Rate Limit & Transient Network Fault Simulation
- **Setup:** Configured `GPTClient` with a mock raising `openai.RateLimitError` twice before returning a successful `Response`.
- **Observation:** `_execute_with_retry` logged retry warnings, applied exponential backoff ($1.0\text{s} \to 2.0\text{s}$), and returned the response cleanly on attempt 3.
- **Edge Case Tested:** When 3 consecutive 500 errors were raised, `ModelTransientError` was raised with full upstream trace details and backoff timestamps.

### Experiment 2: Sliding Window Boundary Trimming & Orphaned Messages
- **Setup:** Fed a conversation history exceeding the token budget by 100 tokens.
- **Initial Observation:** Trimming strictly by token counts caused the remaining history to begin with an assistant response (`Reply 2`).
- **Fix Implemented:** In `apply_sliding_window`, added turn-level alignment: if the first remaining message is `role == "assistant"` and more messages exist, it is discarded so the conversation begins with a clean user query.
- **Verification:** Pinned system prompt remained untouched regardless of how aggressively the budget was reduced.

### Experiment 3: LLM Code-Fence Stripping in Structured Extraction
- **Setup:** Tested raw LLM outputs containing markdown fences (````json { ... } ````), introductory conversational filler (`"Here is the requested JSON:"`), and trailing notes.
- **Observation:** Direct `json.loads` failed with `JSONDecodeError`.
- **Fix Implemented:** Built `clean_json_text()` with regex fence extraction and substring brace detection (`first_brace` to `last_brace`), achieving 100% parse resilience on conversational JSON wraps.

### Experiment 4: Validation Repair Feedback Loop
- **Setup:** Submitted candidate extractions with missing customer fields, negative quantities, and unrecognized intent labels (`"inquiry"` instead of `"other"`).
- **Observation:** The validator formatted exact Pydantic error traces into the repair prompt. On mock retry 1, the model corrected the invalid keys. When simulated to fail 2 repairs, the failure was captured in `outputs/needs_review/<id>_failed.json` with a complete audit trail.

---

## 5. Future Roadmap & Readiness for Challenges 4–15

The current architecture directly prepares Desk for upcoming challenges:
- **Challenge 4 (Database Tool Calling):** The SQLite schema in `data/orders.db` is already seeded with 500 orders and 10 planted pricing discrepancies ready for SQL retrieval tools.
- **Challenge 5 (Policy RAG):** The 12 Markdown documents in `data/policies/` are structured with tables and contradictory effective dates (2024 vs 2025) for testing semantic search and temporal reasoning.
- **Challenge 6+ (Multi-Agent Collaboration & Action Execution):** The unified `BaseModelClient` and `SessionManager` allow agents to be instantiated dynamically with distinct personas and isolated message histories.

