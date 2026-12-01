"""Models module exporting clients and factory function."""

from typing import Optional
from config.settings import Settings, get_settings
from models.base_client import (
    BaseModelClient,
    ChatMessage,
    ModelAuthenticationError,
    ModelClientError,
    ModelRateLimitError,
    ModelResponse,
    ModelTimeoutError,
    ModelTransientError,
    StreamChunk,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    UnsupportedCapabilityError,
)
from models.gpt_client import GPTClient
from models.claude_client import ClaudeClient


def get_client(provider: Optional[str] = None, settings: Optional[Settings] = None) -> BaseModelClient:
    """Factory function to instantiate the configured model client.

    Args:
        provider: 'gpt' or 'claude'. If None, defaults to DEFAULT_PROVIDER from settings.
        settings: Optional custom Settings instance.

    Returns:
        BaseModelClient instance (GPTClient or ClaudeClient).
    """
    cfg = settings or get_settings()
    active_provider = (provider or cfg.default_provider).lower().strip()

    if active_provider == "gpt":
        return GPTClient(settings=cfg)
    elif active_provider == "claude":
        return ClaudeClient(settings=cfg)
    else:
        raise ValueError(
            f"Unknown provider '{active_provider}'. Supported providers are 'gpt' and 'claude'."
        )


__all__ = [
    "BaseModelClient",
    "ChatMessage",
    "TokenUsage",
    "ToolCall",
    "ToolDefinition",
    "ModelResponse",
    "StreamChunk",
    "ModelClientError",
    "ModelTimeoutError",
    "ModelRateLimitError",
    "ModelTransientError",
    "ModelAuthenticationError",
    "UnsupportedCapabilityError",
    "GPTClient",
    "ClaudeClient",
    "get_client",
]

