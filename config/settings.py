"""Settings and environment configuration for Desk."""

import os
from functools import lru_cache
from typing import Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load .env if present
load_dotenv()


class ConfigurationError(Exception):
    """Raised when required configuration or credentials are missing or invalid."""
    pass


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

    # GPT Deployment (OpenAI SDK, Responses API)
    gpt_endpoint: Optional[str] = Field(
        default_factory=lambda: os.getenv("GPT_ENDPOINT")
    )
    gpt_api_key: Optional[str] = Field(
        default_factory=lambda: os.getenv("GPT_API_KEY")
    )
    gpt_model: str = Field(
        default_factory=lambda: os.getenv("GPT_MODEL", "gpt-6.2-sol")
    )
    gpt_fast_model: str = Field(
        default_factory=lambda: os.getenv("GPT_FAST_MODEL", "gpt-5-mini")
    )

    # Claude Deployment (AnthropicFoundry SDK, Messages API)
    claude_endpoint: Optional[str] = Field(
        default_factory=lambda: os.getenv("CLAUDE_ENDPOINT")
    )
    claude_api_key: Optional[str] = Field(
        default_factory=lambda: os.getenv("CLAUDE_API_KEY")
    )
    claude_model: str = Field(
        default_factory=lambda: os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
    )
    claude_fast_model: str = Field(
        default_factory=lambda: os.getenv("CLAUDE_FAST_MODEL", "claude-haiku-4-5")
    )

    # Active Provider
    default_provider: str = Field(
        default_factory=lambda: os.getenv("DEFAULT_PROVIDER", "gpt").lower()
    )

    # Configurable Pricing (USD per 1M tokens)
    gpt_input_cost_per_mtok: float = Field(
        default_factory=lambda: float(os.getenv("GPT_INPUT_COST_PER_MTOK", "2.50"))
    )
    gpt_output_cost_per_mtok: float = Field(
        default_factory=lambda: float(os.getenv("GPT_OUTPUT_COST_PER_MTOK", "10.00"))
    )
    gpt_fast_input_cost_per_mtok: float = Field(
        default_factory=lambda: float(os.getenv("GPT_FAST_INPUT_COST_PER_MTOK", "0.40"))
    )
    gpt_fast_output_cost_per_mtok: float = Field(
        default_factory=lambda: float(os.getenv("GPT_FAST_OUTPUT_COST_PER_MTOK", "1.60"))
    )
    claude_input_cost_per_mtok: float = Field(
        default_factory=lambda: float(os.getenv("CLAUDE_INPUT_COST_PER_MTOK", "3.00"))
    )
    claude_output_cost_per_mtok: float = Field(
        default_factory=lambda: float(os.getenv("CLAUDE_OUTPUT_COST_PER_MTOK", "15.00"))
    )
    claude_fast_input_cost_per_mtok: float = Field(
        default_factory=lambda: float(os.getenv("CLAUDE_FAST_INPUT_COST_PER_MTOK", "0.80"))
    )
    claude_fast_output_cost_per_mtok: float = Field(
        default_factory=lambda: float(os.getenv("CLAUDE_FAST_OUTPUT_COST_PER_MTOK", "4.00"))
    )

    # Conversation & Operational Settings
    max_context_tokens: int = Field(
        default_factory=lambda: int(os.getenv("MAX_CONTEXT_TOKENS", "4000"))
    )
    request_timeout: float = Field(
        default_factory=lambda: float(os.getenv("REQUEST_TIMEOUT_SECONDS", "30.0"))
    )
    max_retries: int = Field(
        default_factory=lambda: int(os.getenv("MAX_RETRIES", "3"))
    )
    max_session_turns: int = Field(
        default_factory=lambda: int(os.getenv("MAX_SESSION_TURNS", "25"))
    )
    batch_delay_seconds: float = Field(
        default_factory=lambda: float(os.getenv("BATCH_DELAY_SECONDS", "0.5"))
    )

    def validate_for_provider(self, provider: str) -> None:
        """Validate that the necessary endpoint and API key exist for the given provider."""
        normalized = provider.lower().strip()
        if normalized == "gpt":
            missing = []
            if not self.gpt_endpoint:
                missing.append("GPT_ENDPOINT")
            if not self.gpt_api_key:
                missing.append("GPT_API_KEY")
            if missing:
                raise ConfigurationError(
                    f"Missing required environment variables for GPT provider: {', '.join(missing)}. "
                    f"Please check your .env file or environment."
                )
        elif normalized == "claude":
            missing = []
            if not self.claude_endpoint:
                missing.append("CLAUDE_ENDPOINT")
            if not self.claude_api_key:
                missing.append("CLAUDE_API_KEY")
            if missing:
                raise ConfigurationError(
                    f"Missing required environment variables for Claude provider: {', '.join(missing)}. "
                    f"Please check your .env file or environment."
                )
        else:
            raise ConfigurationError(
                f"Unsupported model provider: '{provider}'. Allowed providers are 'gpt' and 'claude'."
            )

    def calculate_cost(
        self,
        provider: str,
        input_tokens: int,
        output_tokens: int,
        model_name: Optional[str] = None,
    ) -> float:
        """Calculate estimated cost in USD based on configurable pricing per million tokens."""
        normalized = provider.lower().strip()
        m_low = (model_name or "").lower().strip()
        is_fast = bool(m_low and ("mini" in m_low or "haiku" in m_low or m_low in {self.gpt_fast_model.lower(), self.claude_fast_model.lower()}))
        if normalized == "gpt":
            if is_fast and self.gpt_fast_model.lower() != self.gpt_model.lower():
                input_rate = self.gpt_fast_input_cost_per_mtok / 1_000_000.0
                output_rate = self.gpt_fast_output_cost_per_mtok / 1_000_000.0
            else:
                input_rate = self.gpt_input_cost_per_mtok / 1_000_000.0
                output_rate = self.gpt_output_cost_per_mtok / 1_000_000.0
        elif normalized == "claude":
            if is_fast and self.claude_fast_model.lower() != self.claude_model.lower():
                input_rate = self.claude_fast_input_cost_per_mtok / 1_000_000.0
                output_rate = self.claude_fast_output_cost_per_mtok / 1_000_000.0
            else:
                input_rate = self.claude_input_cost_per_mtok / 1_000_000.0
                output_rate = self.claude_output_cost_per_mtok / 1_000_000.0
        else:
            return 0.0

        return (input_tokens * input_rate) + (output_tokens * output_rate)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings singleton."""
    return Settings()

