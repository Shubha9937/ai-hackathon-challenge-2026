"""Config-driven MCP client manager for Challenge 8.

Uses the official MCP SDK's `ClientSessionGroup` to connect dynamically to N servers
over stdio or stateless Streamable HTTP (with Bearer authentication) and discover
tools, resources, and prompts with zero hard-coded business tools inside the agent.
"""

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Literal, Optional, Tuple

from mcp.client.session import ClientSession
from mcp.client.session_group import (
    ClientSessionGroup,
    StdioServerParameters,
    StreamableHttpParameters,
)
from pydantic import BaseModel, Field

from challenges.ch06_tool_calling.tools import ToolExecutionLog
from models.base_client import ToolCall, ToolDefinition

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "mcp_servers.json"


class MCPServerConfig(BaseModel):
    """Configuration entry for a single MCP server."""
    transport: Literal["stdio", "streamable_http"] = "stdio"
    command: Optional[str] = None
    args: List[str] = Field(default_factory=list)
    env: Optional[Dict[str, str]] = None
    url: Optional[str] = None
    token: Optional[str] = None
    token_env: Optional[str] = None
    enabled: bool = True
    description: str = ""


@dataclass
class DiscoveredServerInfo:
    """Metadata discovered from a connected MCP server."""
    name: str
    transport: str
    tools: List[str] = field(default_factory=list)
    resources: List[str] = field(default_factory=list)
    prompts: List[str] = field(default_factory=list)


def load_mcp_config(config_path: Optional[Path] = None) -> Dict[str, MCPServerConfig]:
    """Load server definitions from JSON config file."""
    path = config_path or DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"MCP server config not found at {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    servers_raw = raw.get("mcpServers", {})
    return {
        name: MCPServerConfig.model_validate(cfg)
        for name, cfg in servers_raw.items()
        if cfg.get("enabled", True)
    }


def _resolve_command(cmd: str) -> str:
    """Resolve 'python' or global node binaries cleanly."""
    if cmd in ("python", "python3"):
        return sys.executable
    found = shutil.which(cmd)
    if found:
        return found
    nvm_bin = Path("/home/sp/.nvm/versions/node/v24.12.0/bin") / cmd
    if nvm_bin.exists():
        return str(nvm_bin)
    return cmd


class MCPAgentToolManager:
    """Manages connections to N MCP servers and routes tool/resource/prompt calls dynamically."""

    def __init__(self, server_configs: Dict[str, MCPServerConfig]):
        self.server_configs = server_configs
        self._group = ClientSessionGroup()
        self.sessions: Dict[str, ClientSession] = {}
        self.server_infos: Dict[str, DiscoveredServerInfo] = {}
        self.tool_definitions: List[ToolDefinition] = []
        # Maps exposed LLM tool name -> (server_name, mcp_tool_name)
        self._tool_routing: Dict[str, Tuple[str, str]] = {}

    @classmethod
    def from_config_file(cls, config_path: Optional[Path] = None) -> "MCPAgentToolManager":
        return cls(load_mcp_config(config_path))

    async def __aenter__(self) -> "MCPAgentToolManager":
        await self._group.__aenter__()
        try:
            await self.connect_all()
        except Exception:
            await self._group.__aexit__(None, None, None)
            raise
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self._group.__aexit__(exc_type, exc, tb)

    async def connect_all(self) -> None:
        """Connect to every configured MCP server via ClientSessionGroup and record capabilities."""
        for name, cfg in self.server_configs.items():
            if not cfg.enabled:
                continue

            if cfg.transport == "stdio":
                if not cfg.command:
                    raise ValueError(f"MCP server '{name}' missing 'command' for stdio transport")
                resolved_cmd = _resolve_command(cfg.command)
                server_env = None
                if cfg.env:
                    from mcp.client.stdio import get_default_environment
                    server_env = {**get_default_environment(), **cfg.env}
                params = StdioServerParameters(
                    command=resolved_cmd,
                    args=cfg.args,
                    env=server_env,
                )
            elif cfg.transport == "streamable_http":
                if not cfg.url:
                    raise ValueError(f"MCP server '{name}' missing 'url' for streamable_http transport")
                token = cfg.token or (os.getenv(cfg.token_env) if cfg.token_env else None)
                headers = {"Authorization": f"Bearer {token}"} if token else None
                params = StreamableHttpParameters(url=cfg.url, headers=headers)
            else:
                raise ValueError(f"Unsupported transport '{cfg.transport}' for server '{name}'")

            session = await self._group.connect_to_server(params)
            self.sessions[name] = session

            comp_names = self._group._sessions.get(session)
            discovered_tools: List[str] = sorted(comp_names.tools) if comp_names else []
            discovered_resources: List[str] = sorted(comp_names.resources) if comp_names else []
            discovered_prompts: List[str] = sorted(comp_names.prompts) if comp_names else []

            for t_name in discovered_tools:
                mcp_tool = self._group.tools[t_name]
                exposed_name = t_name
                if exposed_name in self._tool_routing:
                    exposed_name = f"{name}__{t_name}"
                self._tool_routing[exposed_name] = (name, t_name)

                raw_schema = getattr(mcp_tool, "input_schema", None) or getattr(mcp_tool, "inputSchema", None)
                schema = dict(raw_schema or {"type": "object", "properties": {}})
                schema.pop("$schema", None)
                schema.setdefault("type", "object")
                desc = mcp_tool.description or f"MCP tool '{t_name}' from server '{name}'."
                self.tool_definitions.append(
                    ToolDefinition(
                        name=exposed_name,
                        description=f"[via MCP server: {name}] {desc}",
                        parameters=schema,
                    )
                )

            self.server_infos[name] = DiscoveredServerInfo(
                name=name,
                transport=cfg.transport,
                tools=discovered_tools,
                resources=discovered_resources,
                prompts=discovered_prompts,
            )

    def get_tool_definitions(self) -> List[ToolDefinition]:
        return list(self.tool_definitions)

    def get_server_for_tool(self, tool_name: str) -> Optional[str]:
        route = self._tool_routing.get(tool_name)
        return route[0] if route else None

    async def execute_tool_call(self, tool_call: ToolCall) -> ToolExecutionLog:
        """Route a ToolCall dynamically to the owning MCP server session."""
        start = time.perf_counter()

        def _finish(ok: bool, result_str: str, validated: bool, err: Optional[str] = None) -> ToolExecutionLog:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return ToolExecutionLog(
                call_id=tool_call.id,
                tool_name=tool_call.name,
                arguments=tool_call.arguments,
                validated=validated,
                ok=ok,
                duration_ms=duration_ms,
                result_json=result_str,
                error=err,
            )

        if tool_call.parse_error:
            msg = f"Argument JSON parsing failed: {tool_call.parse_error}"
            return _finish(False, json.dumps({"ok": False, "error": msg}), False, msg)

        route = self._tool_routing.get(tool_call.name)
        if not route:
            msg = f"Unknown MCP tool '{tool_call.name}'. Available: {sorted(self._tool_routing)}"
            return _finish(False, json.dumps({"ok": False, "error": msg}), False, msg)

        server_name, mcp_tool_name = route
        session = self.sessions[server_name]

        try:
            call_res = await session.call_tool(mcp_tool_name, arguments=tool_call.arguments)
            is_error = bool(getattr(call_res, "is_error", False) or getattr(call_res, "isError", False))
            text_parts: List[str] = []
            for block in getattr(call_res, "content", None) or []:
                text_val = getattr(block, "text", None)
                if text_val is not None:
                    text_parts.append(text_val)
                else:
                    text_parts.append(str(block))

            raw_output = "\n".join(text_parts).strip()
            structured = getattr(call_res, "structured_content", None) or getattr(call_res, "structuredContent", None)
            if not raw_output and structured is not None:
                raw_output = json.dumps(structured, ensure_ascii=False)

            if is_error:
                err_payload = json.dumps({"ok": False, "error": raw_output or "MCP tool error"})
                return _finish(False, err_payload, True, raw_output or "MCP tool error")

            return _finish(True, raw_output or json.dumps({"ok": True}), True, None)
        except Exception as exc:
            msg = f"MCP call error on '{server_name}.{mcp_tool_name}': {exc}"
            return _finish(False, json.dumps({"ok": False, "error": msg}), True, msg)

    async def read_resource(self, server_name: str, uri: str) -> str:
        """Read an MCP resource URI from the specified server."""
        session = self.sessions[server_name]
        res = await session.read_resource(uri)
        texts = [getattr(c, "text", str(c)) for c in res.contents]
        return "\n".join(texts)

    async def get_prompt(self, server_name: str, prompt_name: str, arguments: Optional[Dict[str, str]] = None) -> List[str]:
        """Fetch rendered prompt messages from an MCP server."""
        session = self.sessions[server_name]
        res = await session.get_prompt(prompt_name, arguments=arguments or {})
        out: List[str] = []
        for msg in res.messages:
            content = getattr(msg.content, "text", str(msg.content))
            out.append(f"{msg.role}: {content}")
        return out
