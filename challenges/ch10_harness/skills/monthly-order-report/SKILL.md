---
name: monthly-order-report
description: Generate monthly order volume, revenue, status breakdown, and carrier distribution metrics directly from orders.db.
---

# Monthly Order Report Skill

Use this skill whenever asked for a monthly operations summary, carrier breakdown, revenue report, or SLA overview across orders:

1. **Run the Script First:** Execute `run_skill_script(skill_name="monthly-order-report", script_name="monthly_report.py", args=["--month", "YYYY-MM"])` (omit `--month` to analyze the latest available month automatically).
2. **Present Structured Findings:** Report exact order counts, revenue totals (`$`), top shipping carriers, and open/delayed status counts returned by the script without recalculating numbers by hand.
3. **Self-Verify:** Call `verify_work(check_type="auto")` before finishing if asked to validate outputs.
