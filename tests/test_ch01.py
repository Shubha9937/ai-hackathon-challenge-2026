"""Acceptance tests for Challenge 1: One Call."""

from unittest.mock import MagicMock, patch
import pytest

from challenges.ch01_one_call.desk import DESK_SYSTEM_PROMPT, ask_question, format_response_output, main
from models.base_client import ModelResponse, TokenUsage


def test_desk_system_prompt_content():
    assert "Meridian Supply Co." in DESK_SYSTEM_PROMPT
    assert "Desk" in DESK_SYSTEM_PROMPT
    assert "valves" in DESK_SYSTEM_PROMPT.lower()


def test_ask_question_with_mock_client():
    mock_client = MagicMock()
    mock_client.generate.return_value = ModelResponse(
        content="Paris is the capital of France.",
        usage=TokenUsage(input_tokens=50, output_tokens=10, total_tokens=60),
        latency_seconds=0.45,
        model="gpt-6.2-sol",
        provider="gpt",
        cost_usd=0.000225,
    )

    response = ask_question("What is the capital of France?", client=mock_client)
    assert response.content == "Paris is the capital of France."
    assert response.usage.total_tokens == 60
    assert response.latency_seconds == 0.45

    mock_client.generate.assert_called_once_with(
        prompt="What is the capital of France?",
        system=DESK_SYSTEM_PROMPT,
    )


def test_format_response_output():
    resp = ModelResponse(
        content="Testing output format.",
        usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
        latency_seconds=1.234,
        model="gpt-6.2-sol",
        provider="gpt",
        cost_usd=0.00045,
    )
    formatted = format_response_output(resp)
    assert "Desk Response:" in formatted
    assert "Testing output format." in formatted
    assert "Provider:       gpt (Model: gpt-6.2-sol)" in formatted
    assert "Latency:        1.234 s" in formatted
    assert "Total Tokens:   120" in formatted
    assert "Estimated Cost: $0.000450" in formatted


def test_cli_ask_command():
    mock_response = ModelResponse(
        content="2-inch valves operate at 300 ANSI rating.",
        usage=TokenUsage(input_tokens=80, output_tokens=15, total_tokens=95),
        latency_seconds=0.62,
        model="gpt-6.2-sol",
        provider="gpt",
        cost_usd=0.00035,
    )

    with patch("challenges.ch01_one_call.desk.ask_question", return_value=mock_response) as mock_ask:
        exit_code = main(["ask", "What is the ANSI rating of the 2-inch valve?"])
        assert exit_code == 0
        mock_ask.assert_called_once_with(
            question="What is the ANSI rating of the 2-inch valve?",
            provider=None,
        )


def test_cli_ask_with_provider_flag():
    mock_response = ModelResponse(
        content="Claude response.",
        usage=TokenUsage(input_tokens=40, output_tokens=5, total_tokens=45),
        latency_seconds=0.35,
        model="claude-sonnet-5-5",
        provider="claude",
        cost_usd=0.000195,
    )

    with patch("challenges.ch01_one_call.desk.ask_question", return_value=mock_response) as mock_ask:
        exit_code = main(["ask", "--provider", "claude", "Check status."])
        assert exit_code == 0
        mock_ask.assert_called_once_with(
            question="Check status.",
            provider="claude",
        )


def test_cli_empty_question():
    exit_code = main(["ask", "   "])
    assert exit_code == 1

