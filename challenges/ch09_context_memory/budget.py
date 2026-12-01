"""Budget Meter & Before/After Cost Telemetry for Challenge 9.

Tracks tokens per step broken down into 4 components:
1. System prompt
2. Active tool definitions
3. Conversation history (user + assistant turns + compacted summary)
4. Tool results currently in context

Also computes prompt cache savings and generates Before/After comparison tables.
"""

from dataclasses import dataclass, field
import json
import math
from typing import Any, Dict, List

from models.base_client import ChatMessage, ToolDefinition


def estimate_text_tokens(text: str) -> int:
    """Fast, deterministic token estimate (~4 characters per token)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4.0))


@dataclass
class StepBudgetSnapshot:
    """Per-step breakdown of context window token consumption."""
    step: int
    system_tokens: int
    tool_defs_tokens: int
    history_tokens: int
    tool_results_tokens: int
    estimated_total_prompt_tokens: int
    actual_input_tokens: int = 0
    actual_output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    uncached_equivalent_cost_usd: float = 0.0
    compaction_triggered: bool = False
    active_tool_count: int = 0

    @property
    def cache_savings_usd(self) -> float:
        return max(0.0, self.uncached_equivalent_cost_usd - self.cost_usd)


class BudgetMeter:
    """Measures prompt budget breakdown across every step of an agent run."""

    def __init__(self, input_cost_per_mtok: float = 2.50, output_cost_per_mtok: float = 10.00):
        self.input_cost_per_mtok = input_cost_per_mtok
        self.output_cost_per_mtok = output_cost_per_mtok
        self.snapshots: List[StepBudgetSnapshot] = []

    def measure_prompt(
        self,
        step: int,
        system_prompt: str,
        active_tools: List[ToolDefinition],
        messages: List[ChatMessage],
    ) -> StepBudgetSnapshot:
        """Compute exact component-level token breakdown before a model call."""
        sys_tok = estimate_text_tokens(system_prompt)
        tools_json = json.dumps([t.model_dump() for t in active_tools], ensure_ascii=False)
        tool_tok = estimate_text_tokens(tools_json) if active_tools else 0

        hist_tok = 0
        res_tok = 0
        for msg in messages:
            if msg.role == "tool":
                res_tok += estimate_text_tokens(msg.content)
            else:
                hist_tok += estimate_text_tokens(msg.content)
                if msg.tool_calls:
                    hist_tok += estimate_text_tokens(
                        json.dumps([tc.model_dump(exclude_none=True) for tc in msg.tool_calls])
                    )

        return StepBudgetSnapshot(
            step=step,
            system_tokens=sys_tok,
            tool_defs_tokens=tool_tok,
            history_tokens=hist_tok,
            tool_results_tokens=res_tok,
            estimated_total_prompt_tokens=sys_tok + tool_tok + hist_tok + res_tok,
            active_tool_count=len(active_tools),
        )

    def record_step(
        self,
        snapshot: StepBudgetSnapshot,
        actual_input_tokens: int,
        actual_output_tokens: int,
        cached_tokens: int,
        cost_usd: float,
        compaction_triggered: bool = False,
    ) -> StepBudgetSnapshot:
        """Attach actual provider usage, caching savings, and compaction flag."""
        snapshot.actual_input_tokens = actual_input_tokens or snapshot.estimated_total_prompt_tokens
        snapshot.actual_output_tokens = actual_output_tokens
        snapshot.cached_tokens = cached_tokens
        snapshot.cost_usd = cost_usd
        snapshot.compaction_triggered = compaction_triggered

        # Compute uncached equivalent cost for accurate savings measurement
        in_rate = self.input_cost_per_mtok / 1_000_000.0
        out_rate = self.output_cost_per_mtok / 1_000_000.0
        snapshot.uncached_equivalent_cost_usd = (
            snapshot.actual_input_tokens * in_rate + snapshot.actual_output_tokens * out_rate
        )
        # If provider didn't override cost (e.g. mock), compute discounted cost using 50% cache rate
        if snapshot.cost_usd == 0.0 and snapshot.actual_input_tokens > 0:
            uncached_in = max(0, snapshot.actual_input_tokens - cached_tokens)
            snapshot.cost_usd = (uncached_in * in_rate) + (cached_tokens * in_rate * 0.5) + (snapshot.actual_output_tokens * out_rate)

        self.snapshots.append(snapshot)
        return snapshot

    def build_before_after_comparison(
        self,
        naive_all_tools_tokens: int = 11377,
        avg_naive_raw_tool_result_tokens: int = 650,
    ) -> Dict[str, Any]:
        """Compare Challenge 8 Naive Unbounded Context vs Challenge 9 Engineered Context."""
        if not self.snapshots:
            return {"steps": 0}

        in_rate = self.input_cost_per_mtok / 1_000_000.0
        out_rate = self.output_cost_per_mtok / 1_000_000.0

        actual_total_in = sum(s.actual_input_tokens for s in self.snapshots)
        actual_total_out = sum(s.actual_output_tokens for s in self.snapshots)
        actual_total_cached = sum(s.cached_tokens for s in self.snapshots)
        actual_cost = sum(s.cost_usd for s in self.snapshots)

        # Simulate Naive Baseline (Challenge 8: all 50+ tools loaded + unbounded linear growth of history & raw results)
        naive_step_tokens: List[int] = []
        naive_cost = 0.0
        for idx, snap in enumerate(self.snapshots, 1):
            growing_history = snap.system_tokens + naive_all_tools_tokens + (idx * avg_naive_raw_tool_result_tokens)
            naive_step_tokens.append(growing_history)
            naive_cost += (growing_history * in_rate) + (snap.actual_output_tokens * out_rate)

        step1_actual = self.snapshots[0].actual_input_tokens
        mid_idx = min(len(self.snapshots) - 1, 24)
        step50_idx = min(len(self.snapshots) - 1, 49)
        last_idx = len(self.snapshots) - 1

        return {
            "steps": len(self.snapshots),
            "naive_total_input_tokens": sum(naive_step_tokens),
            "engineered_total_input_tokens": actual_total_in,
            "total_cached_tokens": actual_total_cached,
            "naive_total_cost_usd": round(naive_cost, 6),
            "engineered_total_cost_usd": round(actual_cost, 6),
            "cost_reduction_pct": round(((naive_cost - actual_cost) / naive_cost) * 100.0, 2) if naive_cost > 0 else 0.0,
            "naive_step_1_tokens": naive_step_tokens[0],
            "naive_step_mid_tokens": naive_step_tokens[mid_idx],
            "naive_step_50_tokens": naive_step_tokens[step50_idx],
            "naive_last_tokens": naive_step_tokens[last_idx],
            "engineered_step_1_tokens": step1_actual,
            "engineered_step_mid_tokens": self.snapshots[mid_idx].actual_input_tokens,
            "engineered_step_50_tokens": self.snapshots[step50_idx].actual_input_tokens,
            "engineered_last_tokens": self.snapshots[last_idx].actual_input_tokens,
        }

    def format_breakdown_table(self) -> str:
        """Render a concise per-step budget breakdown table (sampling long runs cleanly)."""
        lines = [
            "| Step | System | Tool Defs | History | Tool Results | Est Total | Actual In | Cached | Compaction |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        n = len(self.snapshots)
        for idx, s in enumerate(self.snapshots):
            # If long run (> 15 steps), print first 3, compaction points, step 25, step 50, and last 3
            if n > 15 and not (
                idx < 3
                or idx >= n - 2
                or s.compaction_triggered
                or s.step in (10, 20, 25, 30, 40, 50, 60)
            ):
                continue
            comp_mark = "YES" if s.compaction_triggered else "-"
            lines.append(
                f"| {s.step} | {s.system_tokens} | {s.tool_defs_tokens} | {s.history_tokens} | "
                f"{s.tool_results_tokens} | {s.estimated_total_prompt_tokens} | {s.actual_input_tokens} | "
                f"{s.cached_tokens} | {comp_mark} |"
            )
        return "\n".join(lines)

    def format_before_after_table(self, comparison: Dict[str, Any]) -> str:
        """Render the Before/After Cost & Token Comparison table."""
        steps = comparison.get("steps", 0)
        mid_label = f"Step {min(steps, 25)} Prompt Tokens"
        end_label = "Step 50 Prompt Tokens" if steps >= 50 else f"Final Step ({steps}) Prompt Tokens"
        mid_val_before = comparison.get("naive_step_mid_tokens", 0)
        mid_val_after = comparison.get("engineered_step_mid_tokens", 0)
        end_val_before = comparison.get("naive_step_50_tokens", 0) if steps >= 50 else comparison.get("naive_last_tokens", 0)
        end_val_after = comparison.get("engineered_step_50_tokens", 0) if steps >= 50 else comparison.get("engineered_last_tokens", 0)

        lines = [
            f"| Metric ({steps}-Step Run) | Before (Unbounded Ch8) | After (Engineered Ch9) | Improvement |",
            "| :--- | :--- | :--- | :--- |",
            f"| **Step 1 Prompt Tokens** | {comparison['naive_step_1_tokens']:,} | {comparison['engineered_step_1_tokens']:,} | -{(1 - comparison['engineered_step_1_tokens']/max(1, comparison['naive_step_1_tokens']))*100:.1f}% |",
            f"| **{mid_label}** | {mid_val_before:,} | {mid_val_after:,} | -{(1 - mid_val_after/max(1, mid_val_before))*100:.1f}% |",
            f"| **{end_label}** | {end_val_before:,} | {end_val_after:,} | -{(1 - end_val_after/max(1, end_val_before))*100:.1f}% |",
            f"| **Total Input Tokens** | {comparison['naive_total_input_tokens']:,} | {comparison['engineered_total_input_tokens']:,} | -{(1 - comparison['engineered_total_input_tokens']/max(1, comparison['naive_total_input_tokens']))*100:.1f}% |",
            f"| **Prompt Cached Tokens** | 0 | {comparison['total_cached_tokens']:,} | Active prefix cached |",
            f"| **Estimated Total Cost (USD)** | ${comparison['naive_total_cost_usd']:.4f} | ${comparison['engineered_total_cost_usd']:.4f} | **-{comparison['cost_reduction_pct']:.1f}%** |",
        ]
        return "\n".join(lines)
