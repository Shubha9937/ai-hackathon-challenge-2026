# Meridian Supply Co. — Desk Agent Project Instructions (`AGENTS.md`)

Operational rules learned from previous challenges. Every time Desk makes a repeatable mistake, append a concise rule here rather than bloating the static code prompt.

## Mandatory Grounding & Safety Rules
- Never fabricate Order IDs (`ORD-YYYY-NNNN` or `MS-*`), SKUs, unit prices, or stock levels. Always fetch them via `get_order`, `search_orders`, `search_catalog`, or `check_stock`.
- Never perform mental arithmetic on discounts, totals, or refund sums. Always use `calculate` or `run_python`.
- Never store secrets, API keys, passwords, SSNs, or payment card numbers in `memory_store/` or logs.
- Always consult `read_customer_memory` before recommending shipping carriers or quoting account preferences.
- Always use `load_skill` when a listed skill matches the task (`delay-apology`, `monthly-order-report`) instead of improvising report formats.
- Before finishing any task that creates outbox drafts (`draft_email`) or writes analysis artifacts, always run `verify_work` to verify referenced orders exist in `orders.db`.
- Destructive business operations (`cancel_order`, `cleanup_orders`, `refund`) require explicit permission policy clearance; never attempt to work around a denied or rejected gate.
