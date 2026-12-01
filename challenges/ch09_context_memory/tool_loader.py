"""Tools-on-Demand Loader (`search_tools`) & Context Toolset for Challenge 9.

Prevents loading 25-50+ tool JSON schemas up front on every single model call.
Instead:
- Only small core context tools (`search_tools`, `read_artifact`, `write_scratchpad`,
  `read_scratchpad`, `read_customer_memory`, `write_customer_memory`, `update_customer_memory`)
  are loaded initially (stable prompt prefix!).
- Calling `search_tools(query)` dynamically discovers and activates matching business tools
  into the active tool pool for subsequent turns.
"""

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set
from pydantic import BaseModel, Field

from challenges.ch07_agent_loop.tools import AgentToolRegistry
from challenges.ch09_context_memory.compactor import (
    ReadScratchpadArgs,
    SessionScratchpad,
    WriteScratchpadArgs,
)
from challenges.ch09_context_memory.hygiene import ReadArtifactArgs, ToolResultHygiene
from challenges.ch09_context_memory.memory_store import (
    CustomerMemoryStore,
    ReadCustomerMemoryArgs,
    UpdateCustomerMemoryArgs,
    WriteCustomerMemoryArgs,
)
from models.base_client import ToolCall, ToolDefinition


class SearchToolsArgs(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Keywords describing the capability needed (e.g., 'order status', 'stock price', 'calculate discount', 'shipping policy', 'draft email').",
    )
    max_results: int = Field(default=4, ge=1, le=10, description="Maximum matching tools to activate.")


class DynamicToolManager:
    """Manages core context tools + on-demand activation of full business/MCP tools."""

    def __init__(
        self,
        business_registry: Optional[AgentToolRegistry] = None,
        hygiene: Optional[ToolResultHygiene] = None,
        scratchpad: Optional[SessionScratchpad] = None,
        memory_store: Optional[CustomerMemoryStore] = None,
        extra_simulated_tools: Optional[List[ToolDefinition]] = None,
    ):
        self.business_registry = business_registry or AgentToolRegistry()
        self.hygiene = hygiene or ToolResultHygiene()
        self.scratchpad = scratchpad or SessionScratchpad(session_id="default")
        self.memory_store = memory_store or CustomerMemoryStore()

        # Full catalog of deferred tools (business tools + any extra/third-party schemas)
        self._deferred_defs: Dict[str, ToolDefinition] = {
            td.name: td for td in self.business_registry.get_tool_definitions()
        }
        for td in extra_simulated_tools or []:
            self._deferred_defs[td.name] = td

        # Activated deferred tool names (starts EMPTY until search_tools is called!)
        self.activated_tools: Set[str] = set()

        # Core always-loaded context & memory tools (kept minimal & stable for prompt caching)
        self._core_specs: Dict[str, Dict[str, Any]] = {
            "search_tools": {
                "schema": SearchToolsArgs,
                "description": (
                    "Search and activate specialized business tools on demand (orders, catalog, stock, "
                    "calculator, policy RAG, outbox email drafting). Call this BEFORE attempting to call "
                    "a domain tool not yet active."
                ),
                "handler": self._run_search_tools,
            },
            "read_artifact": {
                "schema": ReadArtifactArgs,
                "description": "Paginate through a large tool output saved to an artifact handle (offset, limit).",
                "handler": lambda a: self.hygiene.read_artifact(a),
            },
            "write_scratchpad": {
                "schema": WriteScratchpadArgs,
                "description": "Write progress notes, Step-1 instructions, or key IDs into persistent notes.md.",
                "handler": lambda a: self.scratchpad.write(a.note, a.mode),
            },
            "read_scratchpad": {
                "schema": ReadScratchpadArgs,
                "description": "Read working progress notes from notes.md.",
                "handler": lambda _a: self.scratchpad.read(),
            },
            "read_customer_memory": {
                "schema": ReadCustomerMemoryArgs,
                "description": "Read persistent cross-session preferences/facts stored for a specific customer.",
                "handler": lambda a: self.memory_store.read_memory(a.customer),
            },
            "write_customer_memory": {
                "schema": WriteCustomerMemoryArgs,
                "description": "Store a durable non-sensitive customer preference (e.g., preferred courier). Never store passwords, keys, cards, or SSNs.",
                "handler": lambda a: self.memory_store.write_memory(a.customer, a.key, a.value),
            },
            "update_customer_memory": {
                "schema": UpdateCustomerMemoryArgs,
                "description": "Update an existing customer preference in long-term memory.",
                "handler": lambda a: self.memory_store.update_memory(a.customer, a.key, a.value),
            },
        }

    def get_core_definitions(self) -> List[ToolDefinition]:
        return [
            ToolDefinition(
                name=name,
                description=spec["description"],
                parameters=spec["schema"].model_json_schema(),
            )
            for name, spec in self._core_specs.items()
        ]

    def get_active_tool_definitions(self) -> List[ToolDefinition]:
        """Return stable core prefix followed by dynamically activated deferred tools."""
        active = self.get_core_definitions()
        for name in sorted(self.activated_tools):
            if name in self._deferred_defs:
                active.append(self._deferred_defs[name])
        return active

    def get_all_deferred_count(self) -> int:
        return len(self._deferred_defs)

    def _run_search_tools(self, args: SearchToolsArgs) -> Dict[str, Any]:
        terms = [t.strip() for t in args.query.lower().split() if t.strip()]
        scored = []
        for name, td in self._deferred_defs.items():
            haystack = f"{name} {td.description}".lower()
            score = sum(1 for t in terms if t in haystack)
            if any(t in name.lower() for t in terms):
                score += 3
            if score > 0:
                scored.append((score, name, td))

        scored.sort(key=lambda x: (-x[0], x[1]))
        matched = scored[: args.max_results]

        newly_activated: List[Dict[str, str]] = []
        for _, name, td in matched:
            self.activated_tools.add(name)
            newly_activated.append({
                "name": name,
                "description": td.description[:140],
            })

        return {
            "ok": True,
            "query": args.query,
            "activated_tools": newly_activated,
            "total_available_catalog_tools": len(self._deferred_defs),
            "currently_active_count": len(self.get_active_tool_definitions()),
        }

    def execute_tool_call(self, tool_call: ToolCall, apply_hygiene: bool = True):
        """Execute either a core context tool or a deferred business tool with output hygiene."""
        from challenges.ch06_tool_calling.tools import ToolExecutionLog
        import time

        if tool_call.name in self._core_specs:
            start = time.perf_counter()
            spec = self._core_specs[tool_call.name]
            try:
                args_obj = spec["schema"].model_validate(tool_call.arguments)
                payload = spec["handler"](args_obj)
                is_ok = bool(payload.get("ok", True))
                err = None if is_ok else str(payload.get("error", "Tool failed"))
                raw_json = json.dumps(payload, ensure_ascii=False)
                # Note: do NOT truncate read_artifact or read_scratchpad cleanly unless huge
                final_json = (
                    self.hygiene.process_output(tool_call.name, raw_json)
                    if (apply_hygiene and tool_call.name != "read_artifact")
                    else raw_json
                )
                return ToolExecutionLog(
                    call_id=tool_call.id,
                    tool_name=tool_call.name,
                    arguments=tool_call.arguments,
                    validated=True,
                    ok=is_ok,
                    duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    result_json=final_json,
                    error=err,
                )
            except Exception as exc:
                err_msg = f"Context tool error: {exc}"
                return ToolExecutionLog(
                    call_id=tool_call.id,
                    tool_name=tool_call.name,
                    arguments=tool_call.arguments,
                    validated=False,
                    ok=False,
                    duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    result_json=json.dumps({"ok": False, "error": err_msg}),
                    error=err_msg,
                )

        # Otherwise route to business registry (also auto-activate if called directly)
        if tool_call.name in self._deferred_defs:
            self.activated_tools.add(tool_call.name)
        log = self.business_registry.execute_tool_call(tool_call)
        if apply_hygiene and log.ok:
            cleaned = self.hygiene.process_output(tool_call.name, log.result_json)
            log.result_json = cleaned
        return log
