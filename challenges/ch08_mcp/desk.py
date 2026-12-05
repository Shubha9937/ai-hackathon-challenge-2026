"""Challenge 8 CLI – MCP Server Discovery, Server Hosting & Agent Client."""

import argparse
import asyncio
import logging
from pathlib import Path
import sys
from typing import Optional

from challenges.ch07_agent_loop.agent import AgentConfig
from challenges.ch07_agent_loop.desk import format_run_output
from challenges.ch08_mcp.agent import run_mcp_agent_loop
from challenges.ch08_mcp.load_balancer import run_mcp_lb
from challenges.ch08_mcp.mcp_client import MCPAgentToolManager
from challenges.ch08_mcp.meridian_ops_server import main as server_main
from config.settings import ConfigurationError
from models import ModelClientError


async def _discover_and_print(config_path: Optional[Path] = None) -> int:
    async with MCPAgentToolManager.from_config_file(config_path) as mgr:
        print("\n" + "=" * 65)
        print("  Desk MCP Discovery Report")
        print("=" * 65)
        for name, info in mgr.server_infos.items():
            print(f"Server:    {name} (transport={info.transport})")
            print(f"  Tools ({len(info.tools)}):     {', '.join(info.tools)}")
            print(f"  Resources ({len(info.resources)}): {', '.join(info.resources) or 'none'}")
            print(f"  Prompts ({len(info.prompts)}):   {', '.join(info.prompts) or 'none'}")
            print("-" * 65)
        print(f"Total Unified Tools Exposed to LLM: {len(mgr.tool_definitions)}")
        print("=" * 65 + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m challenges.ch08_mcp.desk",
        description="Desk Assistant - Challenge 8: Model Context Protocol (MCP)",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Subcommand to execute")

    # discover
    disc_p = subparsers.add_parser("discover", help="Connect to configured MCP servers and list capabilities")
    disc_p.add_argument("--config", type=str, default=None, help="Path to mcp_servers.json")

    # serve
    serve_p = subparsers.add_parser("serve", help="Run the meridian-ops MCP server")
    serve_p.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8765)

    # serve-lb
    lb_p = subparsers.add_parser("serve-lb", help="Run health-checked load balancer over multiple MCP instances")
    lb_p.add_argument("--host", default="127.0.0.1")
    lb_p.add_argument("--port", type=int, default=8760)
    lb_p.add_argument(
        "--backends",
        default="http://127.0.0.1:8765,http://127.0.0.1:8766",
        help="Comma-separated upstream MCP instance URLs",
    )

    # run / ask
    for cmd in ("run", "ask"):
        run_p = subparsers.add_parser(cmd, help="Run Desk MCP client agent on a task")
        run_p.add_argument("task", type=str, help="Task or question for Desk")
        run_p.add_argument("--config", type=str, default=None, help="Path to mcp_servers.json")
        run_p.add_argument("--provider", "-p", type=str, choices=["gpt", "claude"], default=None)
        run_p.add_argument("--max-steps", type=int, default=10)
        run_p.add_argument("--max-tokens-budget", type=int, default=35000)
        run_p.add_argument("--max-cost", type=float, default=0.25)
        run_p.add_argument("--timeout", type=float, default=90.0)
        run_p.add_argument("--max-output-tokens", type=int, default=1500)
        run_p.add_argument("--no-trace", action="store_true", default=False)

    return parser


def main(args: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = build_parser()
    parsed = parser.parse_args(args)

    if parsed.subcommand == "discover":
        cfg_path = Path(parsed.config) if parsed.config else None
        return asyncio.run(_discover_and_print(cfg_path))

    elif parsed.subcommand == "serve":
        return server_main(["--transport", parsed.transport, "--host", parsed.host, "--port", str(parsed.port)])

    elif parsed.subcommand == "serve-lb":
        backend_urls = [u.strip() for u in parsed.backends.split(",") if u.strip()]
        run_mcp_lb(host=parsed.host, port=parsed.port, backend_urls=backend_urls)
        return 0

    elif parsed.subcommand in ("run", "ask"):
        task = parsed.task.strip()
        if not task:
            print("Error: Task cannot be empty.", file=sys.stderr)
            return 1
        cfg_path = Path(parsed.config) if parsed.config else None
        agent_cfg = AgentConfig(
            max_steps=parsed.max_steps,
            max_tokens_budget=parsed.max_tokens_budget,
            max_cost_usd=parsed.max_cost,
            timeout_seconds=parsed.timeout,
            max_output_tokens=parsed.max_output_tokens,
        )
        try:
            result = run_mcp_agent_loop(
                task=task,
                config_path=cfg_path,
                provider=parsed.provider,
                config=agent_cfg,
            )
            print(format_run_output(result, show_trace=not parsed.no_trace))
            return 0
        except ConfigurationError as e:
            print(f"\nConfiguration Error: {e}", file=sys.stderr)
            return 2
        except ModelClientError as e:
            print(f"\nModel Call Failed: {e}", file=sys.stderr)
            return 3
        except Exception as e:
            print(f"\nUnexpected Error: {e}", file=sys.stderr)
            return 4
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
