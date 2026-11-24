"""GPT client implementation using OpenAI Python SDK and Responses API."""

import json
import logging
import time
from typing import Any, Callable, Iterator, List, Optional, Type
import openai
from openai.types.responses.response_text_delta_event import ResponseTextDeltaEvent
from openai.types.responses.response_completed_event import ResponseCompletedEvent
from pydantic import BaseModel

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
    TokenUsage,
    UnsupportedCapabilityError,
)

logger = logging.getLogger(__name__)


class GPTClient(BaseModelClient):
    """Client for GPT deployment via OpenAI Python SDK Responses API."""

    def __init__(self, settings: Optional[Settings] = None, client: Optional[openai.OpenAI] = None):
        self.settings = settings or get_settings()
        super().__init__(provider_name="gpt", model_name=self.settings.gpt_model)

        if client is not None:
            self._client = client
        else:
            self.settings.validate_for_provider("gpt")
            endpoint = (self.settings.gpt_endpoint or "").strip().rstrip("/")
            if endpoint.endswith("/responses"):
                endpoint = endpoint[:-len("/responses")]

            self._client = openai.OpenAI(
                base_url=endpoint,
                api_key=self.settings.gpt_api_key,
                timeout=self.settings.request_timeout,
                max_retries=0,  # We handle exponential backoff explicitly in _execute_with_retry
            )

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate estimated USD cost."""
        return self.settings.calculate_cost("gpt", input_tokens, output_tokens)

    def _execute_with_retry(self, operation_name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute an API call with exponential backoff on rate limits and transient errors."""
        max_attempts = max(1, self.settings.max_retries)
        last_exception = None

        for attempt in range(1, max_attempts + 1):
            try:
                return fn(*args, **kwargs)
            except openai.AuthenticationError as e:
                raise ModelAuthenticationError(f"GPT Authentication failed: {e}") from e
            except openai.RateLimitError as e:
                last_exception = ModelRateLimitError(f"GPT Rate limit encountered (attempt {attempt}/{max_attempts}): {e}")
                if attempt == max_attempts:
                    raise last_exception from e
            except (openai.APITimeoutError, TimeoutError) as e:
                last_exception = ModelTimeoutError(f"GPT Request timed out (attempt {attempt}/{max_attempts}): {e}")
                if attempt == max_attempts:
                    raise last_exception from e
            except (openai.APIConnectionError, openai.InternalServerError) as e:
                last_exception = ModelTransientError(f"GPT Transient server/connection error (attempt {attempt}/{max_attempts}): {e}")
                if attempt == max_attempts:
                    raise last_exception from e
            except openai.APIStatusError as e:
                if e.status_code and e.status_code >= 500:
                    last_exception = ModelTransientError(f"GPT Server error {e.status_code} (attempt {attempt}/{max_attempts}): {e}")
                    if attempt == max_attempts:
                        raise last_exception from e
                else:
                    raise ModelClientError(f"GPT API error ({e.status_code}): {e}") from e
            except Exception as e:
                raise ModelClientError(f"Unexpected error calling GPT: {e}") from e

            # Exponential backoff: 2^(attempt - 1) seconds (1s, 2s, 4s...)
            sleep_time = 2.0 ** (attempt - 1)
            logger.warning(
                f"Retrying GPT call '{operation_name}' after {sleep_time:.1f}s backoff due to: {last_exception}"
            )
            time.sleep(sleep_time)

        if last_exception:
            raise last_exception
        raise ModelClientError(f"Exhausted retries for GPT operation '{operation_name}'")

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ModelResponse:
        """Single turn call via Responses API."""
        start_time = time.perf_counter()

        def _call() -> Any:
            params: dict[str, Any] = {
                "model": self.model_name,
                "input": prompt,
            }
            if system:
                params["instructions"] = system
            if max_tokens is not None:
                params["max_output_tokens"] = max_tokens
            if temperature is not None:
                params["temperature"] = temperature
            return self._client.responses.create(**params)

        response = self._execute_with_retry("generate", _call)
        latency = time.perf_counter() - start_time

        # Extract content
        content = getattr(response, "output_text", "") or ""

        # Extract usage
        usage_obj = getattr(response, "usage", None)
        in_tok = getattr(usage_obj, "input_tokens", 0) if usage_obj else 0
        out_tok = getattr(usage_obj, "output_tokens", 0) if usage_obj else 0
        tot_tok = getattr(usage_obj, "total_tokens", in_tok + out_tok) if usage_obj else (in_tok + out_tok)
        usage = TokenUsage(input_tokens=in_tok, output_tokens=out_tok, total_tokens=tot_tok)

        cost = self.calculate_cost(usage.input_tokens, usage.output_tokens)

        return ModelResponse(
            content=content,
            usage=usage,
            latency_seconds=latency,
            model=self.model_name,
            provider=self.provider_name,
            cost_usd=cost,
            raw_response=response,
        )

    def chat(
        self,
        messages: List[ChatMessage],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ModelResponse:
        """Multi-turn conversation call via Responses API."""
        start_time = time.perf_counter()

        # Format input messages
        formatted_input = [{"role": msg.role, "content": msg.content} for msg in messages]

        def _call() -> Any:
            params: dict[str, Any] = {
                "model": self.model_name,
                "input": formatted_input,
            }
            if system:
                params["instructions"] = system
            if max_tokens is not None:
                params["max_output_tokens"] = max_tokens
            if temperature is not None:
                params["temperature"] = temperature
            return self._client.responses.create(**params)

        response = self._execute_with_retry("chat", _call)
        latency = time.perf_counter() - start_time

        content = getattr(response, "output_text", "") or ""

        usage_obj = getattr(response, "usage", None)
        in_tok = getattr(usage_obj, "input_tokens", 0) if usage_obj else 0
        out_tok = getattr(usage_obj, "output_tokens", 0) if usage_obj else 0
        tot_tok = getattr(usage_obj, "total_tokens", in_tok + out_tok) if usage_obj else (in_tok + out_tok)
        usage = TokenUsage(input_tokens=in_tok, output_tokens=out_tok, total_tokens=tot_tok)

        cost = self.calculate_cost(usage.input_tokens, usage.output_tokens)

        return ModelResponse(
            content=content,
            usage=usage,
            latency_seconds=latency,
            model=self.model_name,
            provider=self.provider_name,
            cost_usd=cost,
            raw_response=response,
        )

    def stream(
        self,
        messages: List[ChatMessage],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Iterator[str]:
        """Stream response text tokens."""
        formatted_input = [{"role": msg.role, "content": msg.content} for msg in messages]

        def _start_stream() -> Any:
            params: dict[str, Any] = {
                "model": self.model_name,
                "input": formatted_input,
                "stream": True,
            }
            if system:
                params["instructions"] = system
            if max_tokens is not None:
                params["max_output_tokens"] = max_tokens
            if temperature is not None:
                params["temperature"] = temperature
            return self._client.responses.create(**params)

        event_stream = self._execute_with_retry("stream", _start_stream)
        for event in event_stream:
            if isinstance(event, ResponseTextDeltaEvent):
                if event.delta:
                    yield event.delta
            elif hasattr(event, "delta") and isinstance(getattr(event, "delta"), str):
                yield event.delta

    def generate_structured(
        self,
        prompt: str,
        schema: Type[BaseModel],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> ModelResponse:
        """Generate structured JSON adhering to Pydantic schema using Responses API json_schema format."""
        start_time = time.perf_counter()

        def _call() -> Any:
            params: dict[str, Any] = {
                "model": self.model_name,
                "input": prompt,
                "text": {
                    "format": {
                        "type": "json_object"
                    }
                }
            }
            # Append schema guide in instructions
            schema_json = json.dumps(schema.model_json_schema(), indent=2)
            schema_instruction = (
                f"\n\nYou MUST respond with valid JSON strictly conforming to the following JSON Schema:\n{schema_json}"
            )
            params["instructions"] = (system or "") + schema_instruction
            if max_tokens is not None:
                params["max_output_tokens"] = max_tokens
            return self._client.responses.create(**params)

        try:
            response = self._execute_with_retry("generate_structured", _call)
        except Exception as e:
            if "not supported" in str(e).lower() or "unsupported" in str(e).lower():
                raise UnsupportedCapabilityError(f"Structured output not supported on this GPT deployment: {e}") from e
            raise

        latency = time.perf_counter() - start_time
        content = getattr(response, "output_text", "") or ""

        usage_obj = getattr(response, "usage", None)
        in_tok = getattr(usage_obj, "input_tokens", 0) if usage_obj else 0
        out_tok = getattr(usage_obj, "output_tokens", 0) if usage_obj else 0
        tot_tok = getattr(usage_obj, "total_tokens", in_tok + out_tok) if usage_obj else (in_tok + out_tok)
        usage = TokenUsage(input_tokens=in_tok, output_tokens=out_tok, total_tokens=tot_tok)

        cost = self.calculate_cost(usage.input_tokens, usage.output_tokens)

        return ModelResponse(
            content=content,
            usage=usage,
            latency_seconds=latency,
            model=self.model_name,
            provider=self.provider_name,
            cost_usd=cost,
            raw_response=response,
        )

