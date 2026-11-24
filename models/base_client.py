"""Base model client interfaces, data structures, and exceptions."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, List, Optional, Type
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Unified message format across providers."""
    role: str = Field(description="Role of the author: system, user, or assistant")
    content: str = Field(description="Textual content of the message")


class TokenUsage(BaseModel):
    """Token usage details for a model request."""
    input_tokens: int = Field(default=0, description="Tokens in prompt/input")
    output_tokens: int = Field(default=0, description="Tokens generated in output")
    total_tokens: int = Field(default=0, description="Sum of input and output tokens")


class ModelResponse(BaseModel):
    """Standardized response object returned by all model clients."""
    content: str = Field(description="Generated textual response")
    usage: TokenUsage = Field(default_factory=TokenUsage, description="Token usage statistics")
    latency_seconds: float = Field(default=0.0, description="Elapsed time in seconds")
    model: str = Field(description="Model identifier used for the call")
    provider: str = Field(description="Provider name (gpt or claude)")
    cost_usd: float = Field(default=0.0, description="Estimated cost in USD")
    raw_response: Optional[Any] = Field(default=None, description="Underlying provider response object")


class StreamChunk(BaseModel):
    """A streaming text delta event."""
    delta: str = Field(description="Incremental text chunk")
    is_final: bool = Field(default=False, description="True if this is the final chunk")
    usage: Optional[TokenUsage] = Field(default=None, description="Final token usage if available")


# Exceptions
class ModelClientError(Exception):
    """Base exception for model client failures."""
    pass


class ModelTimeoutError(ModelClientError):
    """Raised when an API request times out."""
    pass


class ModelRateLimitError(ModelClientError):
    """Raised when request is throttled or rate limited."""
    pass


class ModelTransientError(ModelClientError):
    """Raised for 5xx transient server errors and network connection failures."""
    pass


class ModelAuthenticationError(ModelClientError):
    """Raised for 401/403 authentication and permission failures."""
    pass


class UnsupportedCapabilityError(ModelClientError):
    """Raised when an operation is not supported by the provider/deployment."""
    pass


class BaseModelClient(ABC):
    """Abstract base class defining the provider-agnostic model client interface."""

    def __init__(self, provider_name: str, model_name: str):
        self.provider_name = provider_name
        self.model_name = model_name

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ModelResponse:
        """Send a standard prompt (with optional system prompt) and return complete response."""
        pass

    @abstractmethod
    def chat(
        self,
        messages: List[ChatMessage],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ModelResponse:
        """Send conversation history and return model response."""
        pass

    @abstractmethod
    def stream(
        self,
        messages: List[ChatMessage],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Iterator[str]:
        """Stream response tokens as an iterator of string chunks."""
        pass

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        schema: Type[BaseModel],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> ModelResponse:
        """Generate response constrained by or adhering to a Pydantic schema."""
        pass

    @abstractmethod
    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate estimated cost for the given token counts."""
        pass

