#!/usr/bin/env python3
"""Validate that a drafted delay-apology email references real orders and key sections."""

import argparse
import json
from pathlib import Path
import re
import sqlite3
import sys

BASE_DIR = next(
    (p for p in Path(__file__).resolve().parents if (p / "data" / "orders.db").exists()),
    Path(__file__).resolve().parents[5],
)
DEFAULT_DB = BASE_DIR / "data" / "orders.db"
ORDER_RE = re.compile(r"\b(?:ORD-\d{4}-\d{3,6}|MS-\d{3,6})\b", re.IGNORECASE)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a delay-apology email draft.")
    parser.add_argument("--draft", required=True, help="Path to drafted JSON/text email file.")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="Path to orders.db.")
    args = parser.parse_args()

    draft_path = Path(args.draft)
    if not draft_path.exists():
        print(json.dumps({"ok": False, "error": f"Draft not found: {draft_path}"}))
        return 1

    raw = draft_path.read_text(encoding="utf-8", errors="replace")
    try:
        payload = json.loads(raw)
        text = f"{payload.get('subject', '')}\n{payload.get('body', '')}"
    except json.JSONDecodeError:
        text = raw

    order_ids = sorted(set(m.upper() for m in ORDER_RE.findall(text)))
    if not order_ids:
        print(json.dumps({"ok": False, "error": "No order ID found in draft."}))
        return 1

    conn = sqlite3.connect(args.db)
    try:
        missing = []
        for oid in order_ids:
            found = conn.execute(
                "SELECT 1 FROM orders WHERE UPPER(order_id) = UPPER(?) LIMIT 1", (oid,)
            ).fetchone()
            if not found:
                missing.append(oid)
    finally:
        conn.close()

    if missing:
        print(json.dumps({"ok": False, "error": f"Unknown order ID(s): {missing}", "order_ids": order_ids}))
        return 1

    has_policy_ref = any(k in text.lower() for k in ("policy", "freight", "shipping", "delay", "clause", "business day"))
    print(
        json.dumps(
            {
                "ok": True,
                "verified_orders": order_ids,
                "has_policy_reference": has_policy_ref,
                "draft": str(draft_path),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
