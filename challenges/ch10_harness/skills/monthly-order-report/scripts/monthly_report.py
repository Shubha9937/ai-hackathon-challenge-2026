#!/usr/bin/env python3
"""Generate a clean JSON monthly order report from Meridian's orders.db."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys

BASE_DIR = next(
    (p for p in Path(__file__).resolve().parents if (p / "data" / "orders.db").exists()),
    Path(__file__).resolve().parents[5],
)
DEFAULT_DB = BASE_DIR / "data" / "orders.db"


def main() -> int:
    parser = argparse.ArgumentParser(description="Monthly Meridian Supply Co. order report.")
    parser.add_argument("--month", default="", help="Optional YYYY-MM filter (defaults to latest month).")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="Path to orders.db.")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(json.dumps({"ok": False, "error": f"Database not found: {db_path}"}))
        return 1

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        month = args.month.strip()
        if not month:
            row = conn.execute(
                "SELECT substr(order_date, 1, 7) AS ym FROM orders ORDER BY order_date DESC LIMIT 1"
            ).fetchone()
            month = row["ym"] if row else ""

        rows = conn.execute(
            """
            SELECT status, shipping_carrier, total_amount
            FROM orders
            WHERE substr(order_date, 1, 7) = ?
            """,
            (month,),
        ).fetchall()

        status_counts: dict[str, int] = {}
        carrier_counts: dict[str, int] = {}
        total_revenue = 0.0
        for r in rows:
            st = r["status"]
            cr = r["shipping_carrier"]
            status_counts[st] = status_counts.get(st, 0) + 1
            carrier_counts[cr] = carrier_counts.get(cr, 0) + 1
            total_revenue += float(r["total_amount"] or 0.0)

        print(
            json.dumps(
                {
                    "ok": True,
                    "month": month,
                    "order_count": len(rows),
                    "total_revenue_usd": round(total_revenue, 2),
                    "status_breakdown": status_counts,
                    "carrier_breakdown": dict(sorted(carrier_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
                },
                indent=2,
            )
        )
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
