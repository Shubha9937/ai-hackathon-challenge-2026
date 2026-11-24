"""Unit tests for models and configuration."""

from unittest.mock import MagicMock, patch
import pytest

from config.settings import ConfigurationError, Settings
from models import (
    BaseModelClient,
    ChatMessage,
    ClaudeClient,
    GPTClient,
    ModelAuthenticationError,
    ModelRateLimitError,
    ModelResponse,
    ModelTimeoutError,
    ModelTransientError,
    TokenUsage,
    UnsupportedCapabilityError,
    get_client,
)
import openai
import anthropic


def test_settings_pricing_and_defaults():
    settings = Settings(
        gpt_input_cost_per_mtok=2.50,
        gpt_output_cost_per_mtok=10.00,
        claude_input_cost_per_mtok=3.00,
        claude_output_cost_per_mtok=15.00,
    )
    # 1,000,000 input tokens at $2.50 + 500,000 output tokens at $10.00 = $2.50 + $5.00 = $7.50
    cost_gpt = settings.calculate_cost("gpt", 1_000_000, 500_000)
    assert cost_gpt == pytest.approx(7.50, rel=1e-4)

    # 100,000 input tokens at $3.00/M + 20,000 output tokens at $15.00/M = 0.30 + 0.30 = 0.60
    cost_claude = settings.calculate_cost("claude", 100_000, 20_000)
    assert cost_claude == pytest.approx(0.60, rel=1e-4)


def test_missing_env_variables_validation():
    settings = Settings(gpt_endpoint=None, gpt_api_key=None, claude_endpoint=None, claude_api_key=None)

    with pytest.raises(ConfigurationError) as exc_info:
        settings.validate_for_provider("gpt")
    assert "GPT_ENDPOINT" in str(exc_info.value)

    with pytest.raises(ConfigurationError) as exc_info:
        settings.validate_for_provider("claude")
    assert "CLAUDE_ENDPOINT" in str(exc_info.value)

    with pytest.raises(ConfigurationError):
        settings.validate_for_provider("invalid_provider")


def test_get_client_factory():
    settings = Settings(
        gpt_endpoint="https://mock.gpt",
        gpt_api_key="mock_key",
        claude_endpoint="https://mock.claude",
        claude_api_key="mock_key",
    )

    client_gpt = get_client("gpt", settings=settings)
    assert isinstance(client_gpt, GPTClient)
    assert client_gpt.provider_name == "gpt"

    client_claude = get_client("claude", settings=settings)
    assert isinstance(client_claude, ClaudeClient)
    assert client_claude.provider_name == "claude"

    with pytest.raises(ValueError):
        get_client("unknown_vendor", settings=settings)


def test_gpt_client_mock_generate():
    mock_openai = MagicMock()
    mock_response = MagicMock()
    mock_response.output_text = "The capital of France is Paris."
    mock_response.usage.input_tokens = 25
    mock_response.usage.output_tokens = 8
    mock_response.usage.total_tokens = 33
    mock_openai.responses.create.return_value = mock_response

    settings = Settings(
        gpt_endpoint="https://mock.gpt",
        gpt_api_key="mock_key",
        gpt_model="gpt-6.2-sol",
    )
    client = GPTClient(settings=settings, client=mock_openai)
    result = client.generate(prompt="What is the capital of France?", system="You are Desk.")

    assert result.content == "The capital of France is Paris."
    assert result.usage.input_tokens == 25
    assert result.usage.output_tokens == 8
    assert result.usage.total_tokens == 33
    assert result.model == "gpt-6.2-sol"
    assert result.provider == "gpt"
    assert result.cost_usd > 0
    mock_openai.responses.create.assert_called_once()


def test_gpt_client_exponential_backoff_retry():
    mock_openai = MagicMock()
    mock_response = MagicMock()
    mock_response.output_text = "Success on attempt 3"
    mock_response.usage.input_tokens = 10
    mock_response.usage.output_tokens = 5
    mock_response.usage.total_tokens = 15

    # Simulate rate limits on attempts 1 and 2, then success on attempt 3
    fake_req = MagicMock()
    rate_err = openai.RateLimitError("Rate limit exceeded", response=MagicMock(status_code=429), body=None)

    mock_openai.responses.create.side_effect = [rate_err, rate_err, mock_response]

    settings = Settings(
        gpt_endpoint="https://mock.gpt",
        gpt_api_key="mock_key",
        max_retries=3,
    )
    client = GPTClient(settings=settings, client=mock_openai)

    with patch("time.sleep") as mock_sleep:
        resp = client.generate(prompt="Hello")
        assert resp.content == "Success on attempt 3"
        assert mock_openai.responses.create.call_count == 3
        # Should have slept 2 times with exponential backoff (1.0s, 2.0s)
        assert mock_sleep.call_count == 2
        mock_sleep.assert_any_call(1.0)
        mock_sleep.assert_any_call(2.0)


def test_gpt_client_timeout_handling():
    mock_openai = MagicMock()
    timeout_err = openai.APITimeoutError(request=MagicMock())
    mock_openai.responses.create.side_effect = timeout_err

    settings = Settings(
        gpt_endpoint="https://mock.gpt",
        gpt_api_key="mock_key",
        max_retries=2,
    )
    client = GPTClient(settings=settings, client=mock_openai)

    with patch("time.sleep"):
        with pytest.raises(ModelTimeoutError):
            client.generate(prompt="Test timeout")
    assert mock_openai.responses.create.call_count == 2


def test_claude_client_mock_generate():
    mock_anthropic = MagicMock()
    mock_msg = MagicMock()
    mock_block = MagicMock()
    mock_block.type = "text"
    mock_block.text = "Desk assistance ready."
    mock_msg.content = [mock_block]
    mock_msg.usage.input_tokens = 30
    mock_msg.usage.output_tokens = 10
    mock_anthropic.messages.create.return_value = mock_msg

    settings = Settings(
        claude_endpoint="https://mock.claude",
        claude_api_key="mock_key",
        claude_model="claude-sonnet-5-5",
    )
    client = ClaudeClient(settings=settings, client=mock_anthropic)
    result = client.generate(prompt="Hello Desk", system="You are Desk.")

    assert result.content == "Desk assistance ready."
    assert result.usage.input_tokens == 30
    assert result.usage.output_tokens == 10
    assert result.usage.total_tokens == 40
    assert result.provider == "claude"
    assert result.model == "claude-sonnet-5-5"


def test_claude_client_unsupported_capability():
    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.side_effect = Exception("Unknown parameter: output_config is not supported")

    settings = Settings(
        claude_endpoint="https://mock.claude",
        claude_api_key="mock_key",
        max_retries=1,
    )
    client = ClaudeClient(settings=settings, client=mock_anthropic)

    from pydantic import BaseModel

    class DummySchema(BaseModel):
        field: str

    with pytest.raises(UnsupportedCapabilityError) as exc_info:
        client.generate_structured("prompt", schema=DummySchema)
    assert "not supported" in str(exc_info.value).lower()

