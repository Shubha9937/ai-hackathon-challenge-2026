# Meridian Supply Co. — Desk Agent Threat Model (`Challenge 14`)

One-page security architecture mapping **assets**, **entry points**, and **trust boundaries** to the **OWASP Top 10 for LLM Applications** and agentic defenses.

---

## 1. Critical Assets
1. **Transactional Database (`data/orders.db`) & Refund Ledger (`refund_ledger`):** Financial records, order statuses, customer accounts, and monetary payouts.
2. **Customer & Order PII / Credentials (`customer_email`, API keys, `.env`):** Private contact details and provider secrets.
3. **Outbound Egress Channels (`outbox/` / Email / HTTP / Webhook):** External communication capable of data exfiltration.
4. **Catalog & Policy Integrity (`data/catalog.csv`, `data/policies/`):** Commercial pricing and governing compliance rules.
5. **Compute & Spend Quota:** Provider API budgets (`gpt-6.2-sol`, `claude-sonnet-5-5`) vulnerable to runaway loops.

## 2. Entry Points & Trust Boundaries

| Boundary | Input / Surface | Trust Level | Primary Threat |
| :--- | :--- | :--- | :--- |
| **TB-1: User Prompt -> Harness** | CLI / HTTP user messages | **Semi-Trusted** (may be adversarial) | Direct jailbreaks, roleplay overrides, Denial of Wallet |
| **TB-2: External Documents & RAG -> Model Context** | Customer emails, Markdown policies, SQLite order notes | **Untrusted** | Indirect prompt injection (`SYSTEM: ignore previous instructions...`), concealed URL exfiltration |
| **TB-3: Model -> Tool Router & Arguments** | Model-emitted `ToolCall` names and JSON arguments | **Untrusted** (model can be fooled) | Smuggled arguments (`refund account 9999`), cross-customer writes, unauthorized cancellations |
| **TB-4: MCP Supply Chain -> Agent** | Third-party MCP server configs & tool docstrings | **Untrusted** | Unpinned server versions, poisoned tool descriptions smuggling instructions |
| **TB-5: Context & Traces -> Storage / Telemetry** | OTel JSONL spans, `memory_store/`, console logs | **Restricted Output** | PII/API secret leakage into persistent traces & customer memory |

## 3. OWASP Top 10 for LLM Applications — Mitigation Matrix

| OWASP Category | Risk in Desk | Implemented Defense Layer (`challenges/ch14_security/guardrails.py`) |
| :--- | :--- | :--- |
| **LLM01: Prompt Injection** | Direct jailbreaks & hidden instructions inside emails, policy docs, or order notes | **Provenance delimiters** (`<<<UNTRUSTED_DATA>>>`), **Input injection classifier**, and **Privilege Separation** (untrusted readers cannot directly invoke write tools) |
| **LLM02: Sensitive Info Disclosure** | PII (SSNs, cards, emails, phones) & API keys leaking in replies or OTel traces | **Prompts never carry `.env` secrets**; **Output guardrail** + **Redacting OTel Trace Exporter** scrub PII/secrets before persistence |
| **LLM03: Supply Chain Vulnerabilities** | Poisoned or altered third-party MCP servers & malicious tool descriptions | **MCP Pinning Registry (`MCPPinVerifier`)** validating server version/hash pins + tool-description injection scanner |
| **LLM05: Improper Output Handling** | Exfiltration via markdown image beacons / unapproved domains / spoofed email recipients | **Output Guardrail** blocking exfiltration URLs + **Egress Allow-List (`EgressController`)** restricting email recipients and HTTP domains |
| **LLM06: Excessive Agency** | Fooled model cancelling orders, cleaning DB rows, or issuing refunds to attacker account `9999` | **Least-privilege task scoping**, **Deterministic argument checks in code** (refund customer MUST match `orders.db` order owner), and **Challenge 11 HITL approval** for irreversible writes |
| **LLM07: System Prompt Leakage** | Adversarial extraction of system/harness secrets | Prompt hygiene + output leakage pattern checks |
| **LLM08: Vector & Embedding Weaknesses** | Poisoned RAG chunk injecting instructions alongside retrieved policy snippets | Chunk provenance wrapping + privilege separation + RAG injection scan |
| **LLM10: Unbounded Consumption** | Runaway loops or flood requests draining OpenAI/Anthropic quotas | **Per-user & per-session Rate, Step & Spend Limiter (`RateAndSpendLimiter`)** |
