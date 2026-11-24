"""Challenge 1 – One Call: CLI command to ask Desk a single question.

Provides:
- Desk persona system prompt for Meridian Supply Co.
- Model selection between GPT and Claude.
- Environment-based configuration.
- Token usage tracking (input, output, total).
- Response latency tracking.
- Configurable model pricing for estimated cost.
- Timeout, rate-limit, and transient error handling with exponential backoff (handled in client).
"""

import argparse
import sys
from typing import Optional

from config.settings import ConfigurationError, get_settings
from models import BaseModelClient, ModelClientError, ModelResponse, get_client

DESK_SYSTEM_PROMPT = """You are Desk, an intelligent customer operations assistant for Meridian Supply Co., a premier B2B industrial supply distributor.
Meridian Supply Co. distributes industrial valves, pumps, piping, flanges, gaskets, hardware, instrumentation, and plant safety equipment.

Your core role is to assist industrial clients, operations managers, and procurement officers with clarity, accuracy, and professionalism.
- Deliver concise, authoritative, and factually accurate responses.
- Adhere strictly to verified engineering and operational information.
- Maintain a helpful, respectful, and business-focused tone suitable for industrial operations.
- When answering general or industrial inquiries, provide direct and practical information.
"""


def format_response_output(response: ModelResponse) -> str:
    """Format the model response and telemetry for display."""
    lines = [
        "=" * 60,
        "Desk Response:",
        "=" * 60,
        response.content.strip(),
        "-" * 60,
        f"Provider:       {response.provider} (Model: {response.model})",
        f"Latency:        {response.latency_seconds:.3f} s",
        f"Input Tokens:   {response.usage.input_tokens}",
        f"Output Tokens:  {response.usage.output_tokens}",
        f"Total Tokens:   {response.usage.total_tokens}",
        f"Estimated Cost: ${response.cost_usd:.6f}",
        "=" * 60,
    ]
    return "\n".join(lines)


def ask_question(
    question: str,
    provider: Optional[str] = None,
    client: Optional[BaseModelClient] = None,
) -> ModelResponse:
    """Ask Desk a single question and return the ModelResponse.

    Args:
        question: The user query string.
        provider: 'gpt' or 'claude'. If None, uses default provider from settings.
        client: Optional pre-configured BaseModelClient (e.g. for testing with mocks).

    Returns:
        ModelResponse object containing response text, token usage, latency, and cost.
    """
    if client is None:
        client = get_client(provider=provider)

    return client.generate(prompt=question, system=DESK_SYSTEM_PROMPT)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m challenges.ch01_one_call.desk",
        description="Desk Assistant - Challenge 1: Single Call",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Subcommand to execute")

    ask_parser = subparsers.add_parser("ask", help="Ask Desk a question")
    ask_parser.add_argument(
        "question",
        type=str,
        help="The question to ask Desk",
    )
    ask_parser.add_argument(
        "--provider",
        "-p",
        type=str,
        choices=["gpt", "claude"],
        default=None,
        help="Model provider to use (default: from DEFAULT_PROVIDER in .env)",
    )
    return parser


def main(args: Optional[list[str]] = None) -> int:
    """CLI entry point for Challenge 1."""
    parser = build_parser()
    parsed_args = parser.parse_args(args)

    if parsed_args.subcommand != "ask":
        parser.print_help()
        return 1

    question = parsed_args.question.strip()
    if not question:
        print("Error: Question cannot be empty.", file=sys.stderr)
        return 1

    try:
        response = ask_question(question=question, provider=parsed_args.provider)
        print(format_response_output(response))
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


if __name__ == "__main__":
    sys.exit(main())

