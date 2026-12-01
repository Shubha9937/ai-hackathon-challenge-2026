---
name: delay-apology
description: Draft policy-compliant customer delay apology emails verified against real orders, inventory stock, and customer shipping memory.
---

# Delay Apology Skill

Use this workflow whenever a customer asks about delayed shipments or requires a delay apology email:

1. **Check Long-Term Memory First:** Call `read_customer_memory` for the customer so carrier/delivery constraints are respected.
2. **Verify Real Order IDs:** Call `search_orders` or `get_order` to obtain exact `ORD-*` order IDs, SKUs, and days delayed. Never invent order IDs.
3. **Verify Replenishment Stock:** Call `check_stock` for backordered/delayed SKUs to provide accurate restock availability.
4. **Quote Applicable Policy:** Call `search_policies` for shipping delay SLA / freight rules and cite the exact clause.
5. **Draft Locally:** Call `draft_email` (saved to `outbox/`, never auto-sent).
6. **Self-Verify Before Stop:** Run `run_skill_script(skill_name="delay-apology", script_name="check_apology.py", args=["--draft", "<path>"])` or `verify_work()` so `VerifyBeforeFinishHook` confirms every cited order exists in `orders.db`.
