"""GPT client implementation using OpenAI Python SDK and Responses API."""

import json
import logging
import time
from typing import Any, Callable, Iterator, List, Optional, Type
import openai
from openai.types.responses.response_text_delta_event import ResponseTextDeltaEvent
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
    ToolCall,
    ToolDefinition,
    UnsupportedCapabilityError,
)

logger = logging.getLogger(__name__)


class GPTClient(BaseModelClient):
    """Client for GPT deployment via OpenAI Python SDK Responses API."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        client: Optional[openai.OpenAI] = None,
        model_name: Optional[str] = None,
    ):
        self.settings = settings or get_settings()
        super().__init__(provider_name="gpt", model_name=model_name or self.settings.gpt_model)
        self.last_stream_usage: Optional[TokenUsage] = None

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
        return self.settings.calculate_cost("gpt", input_tokens, output_tokens, model_name=self.model_name)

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
        prompt: str | List[ChatMessage],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ModelResponse:
        """Single turn call via Responses API (delegates to chat() if given ChatMessage list)."""
        if isinstance(prompt, list):
            return self.chat(
                messages=prompt,
                system=system,
                max_tokens=max_tokens,
                temperature=temperature,
            )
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

        self.last_stream_usage = None
        event_stream = self._execute_with_retry("stream", _start_stream)
        for event in event_stream:
            if isinstance(event, ResponseTextDeltaEvent):
                if event.delta:
                    yield event.delta
            elif hasattr(event, "delta") and isinstance(getattr(event, "delta"), str):
                yield event.delta
            resp_obj = getattr(event, "response", None)
            if resp_obj is not None and getattr(resp_obj, "usage", None) is not None:
                u = resp_obj.usage
                in_tok = int(getattr(u, "input_tokens", 0) or 0)
                out_tok = int(getattr(u, "output_tokens", 0) or 0)
                self.last_stream_usage = TokenUsage(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=int(getattr(u, "total_tokens", in_tok + out_tok) or (in_tok + out_tok)),
                )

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

    def chat_with_tools(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDefinition],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ModelResponse:
        """Send messages and tool schemas via Responses API, parsing function calls."""
        start_time = time.perf_counter()

        formatted_input: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role in ("user", "system"):
                formatted_input.append({"role": msg.role, "content": msg.content})
            elif msg.role == "assistant":
                if msg.content:
                    formatted_input.append({"role": "assistant", "content": msg.content})
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        formatted_input.append({
                            "type": "function_call",
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": (
                                tc.raw_arguments
                                if tc.raw_arguments is not None
                                else json.dumps(tc.arguments)
                            ),
                        })
            elif msg.role == "tool":
                formatted_input.append({
                    "type": "function_call_output",
                    "call_id": msg.tool_call_id,
                    "output": msg.content,
                })

        formatted_tools = [
            {
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in tools
        ]

        def _call() -> Any:
            params: dict[str, Any] = {
                "model": self.model_name,
                "input": formatted_input,
                "tools": formatted_tools,
            }
            if system:
                params["instructions"] = system
            if max_tokens is not None:
                params["max_output_tokens"] = max_tokens
            if temperature is not None:
                params["temperature"] = temperature
            return self._client.responses.create(**params)

        response = self._execute_with_retry("chat_with_tools", _call)
        latency = time.perf_counter() - start_time

        content = getattr(response, "output_text", "") or ""
        parsed_tool_calls: List[ToolCall] = []

        for item in getattr(response, "output", None) or []:
            item_type = getattr(item, "type", None)
            if item_type == "function_call":
                raw_args = getattr(item, "arguments", "{}") or "{}"
                parse_error: Optional[str] = None
                parsed_args: dict[str, Any] = {}
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                    else:
                        parse_error = f"Expected JSON object arguments, got {type(loaded).__name__}"
                except json.JSONDecodeError as err:
                    parse_error = f"Invalid JSON arguments: {err}"

                parsed_tool_calls.append(
                    ToolCall(
                        id=getattr(item, "call_id", None) or getattr(item, "id", ""),
                        name=getattr(item, "name", ""),
                        arguments=parsed_args,
                        raw_arguments=raw_args,
                        parse_error=parse_error,
                    )
                )

        usage_obj = getattr(response, "usage", None)
        in_tok = getattr(usage_obj, "input_tokens", 0) if usage_obj else 0
        out_tok = getattr(usage_obj, "output_tokens", 0) if usage_obj else 0
        tot_tok = getattr(usage_obj, "total_tokens", in_tok + out_tok) if usage_obj else (in_tok + out_tok)
        details = getattr(usage_obj, "input_tokens_details", None) if usage_obj else None
        raw_cached = getattr(details, "cached_tokens", 0) if details else 0
        cached_tok = raw_cached if isinstance(raw_cached, int) else 0
        usage = TokenUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            cached_tokens=cached_tok,
        )
        # Cached prompt tokens in OpenAI cost 50% of normal input rate (discounted savings)
        uncached_in = max(0, usage.input_tokens - cached_tok)
        cost = self.calculate_cost(uncached_in, usage.output_tokens) + (
            self.calculate_cost(cached_tok, 0) * 0.5
        )

        stop_reason = "tool_calls" if parsed_tool_calls else getattr(response, "status", "completed")

        return ModelResponse(
            content=content,
            usage=usage,
            latency_seconds=latency,
            model=self.model_name,
            provider=self.provider_name,
            cost_usd=cost,
            tool_calls=parsed_tool_calls,
            stop_reason=stop_reason,
            raw_response=response,
        )

