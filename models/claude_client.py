"""Claude client implementation using Anthropic Python SDK (AnthropicFoundry) and Messages API."""

import json
import logging
import time
from typing import Any, Callable, Iterator, List, Optional, Type
import anthropic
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


class ClaudeClient(BaseModelClient):
    """Client for Claude deployment via AnthropicFoundry SDK Messages API."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        client: Optional[anthropic.AnthropicFoundry] = None,
        model_name: Optional[str] = None,
    ):
        self.settings = settings or get_settings()
        super().__init__(provider_name="claude", model_name=model_name or self.settings.claude_model)
        self.last_stream_usage: Optional[TokenUsage] = None

        if client is not None:
            self._client = client
        else:
            self.settings.validate_for_provider("claude")
            endpoint = (self.settings.claude_endpoint or "").strip().rstrip("/")
            if endpoint.endswith("/v1/messages"):
                endpoint = endpoint[:-len("/v1/messages")]
            elif endpoint.endswith("/messages"):
                endpoint = endpoint[:-len("/messages")]

            self._client = anthropic.AnthropicFoundry(
                base_url=endpoint,
                api_key=self.settings.claude_api_key,
                timeout=self.settings.request_timeout,
                max_retries=0,  # We handle retries with backoff explicitly in _execute_with_retry
            )

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate estimated USD cost."""
        return self.settings.calculate_cost("claude", input_tokens, output_tokens, model_name=self.model_name)

    def _execute_with_retry(self, operation_name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute an API call with exponential backoff on rate limits and transient errors."""
        max_attempts = max(1, self.settings.max_retries)
        last_exception = None

        for attempt in range(1, max_attempts + 1):
            try:
                return fn(*args, **kwargs)
            except anthropic.AuthenticationError as e:
                raise ModelAuthenticationError(f"Claude Authentication failed: {e}") from e
            except anthropic.RateLimitError as e:
                last_exception = ModelRateLimitError(f"Claude Rate limit encountered (attempt {attempt}/{max_attempts}): {e}")
                if attempt == max_attempts:
                    raise last_exception from e
            except (anthropic.APITimeoutError, TimeoutError) as e:
                last_exception = ModelTimeoutError(f"Claude Request timed out (attempt {attempt}/{max_attempts}): {e}")
                if attempt == max_attempts:
                    raise last_exception from e
            except (anthropic.APIConnectionError, anthropic.InternalServerError) as e:
                last_exception = ModelTransientError(f"Claude Transient server/connection error (attempt {attempt}/{max_attempts}): {e}")
                if attempt == max_attempts:
                    raise last_exception from e
            except anthropic.APIStatusError as e:
                if e.status_code and e.status_code >= 500:
                    last_exception = ModelTransientError(f"Claude Server error {e.status_code} (attempt {attempt}/{max_attempts}): {e}")
                    if attempt == max_attempts:
                        raise last_exception from e
                else:
                    raise ModelClientError(f"Claude API error ({e.status_code}): {e}") from e
            except Exception as e:
                raise ModelClientError(f"Unexpected error calling Claude: {e}") from e

            sleep_time = 2.0 ** (attempt - 1)
            logger.warning(
                f"Retrying Claude call '{operation_name}' after {sleep_time:.1f}s backoff due to: {last_exception}"
            )
            time.sleep(sleep_time)

        if last_exception:
            raise last_exception
        raise ModelClientError(f"Exhausted retries for Claude operation '{operation_name}'")

    def generate(
        self,
        prompt: str | List[ChatMessage],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ModelResponse:
        """Single turn call via Messages API (delegates to chat() if given ChatMessage list)."""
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
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens or 4096,
            }
            if system:
                params["system"] = system
            if temperature is not None:
                params["temperature"] = temperature
            return self._client.messages.create(**params)

        message = self._execute_with_retry("generate", _call)
        latency = time.perf_counter() - start_time

        content = ""
        if hasattr(message, "content") and message.content:
            text_blocks = [block.text for block in message.content if getattr(block, "type", None) == "text" or hasattr(block, "text")]
            content = "".join(text_blocks)

        usage_obj = getattr(message, "usage", None)
        in_tok = getattr(usage_obj, "input_tokens", 0) if usage_obj else 0
        out_tok = getattr(usage_obj, "output_tokens", 0) if usage_obj else 0
        raw_cache_read = getattr(usage_obj, "cache_read_input_tokens", 0) if usage_obj else 0
        raw_cache_create = getattr(usage_obj, "cache_creation_input_tokens", 0) if usage_obj else 0
        cached_tok = raw_cache_read if isinstance(raw_cache_read, int) else 0
        cache_create_tok = raw_cache_create if isinstance(raw_cache_create, int) else 0
        usage = TokenUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            cached_tokens=cached_tok,
            cache_creation_tokens=cache_create_tok,
        )
        cost = self.calculate_cost(usage.input_tokens, usage.output_tokens) + (
            self.calculate_cost(cached_tok, 0) * 0.1
        )

        return ModelResponse(
            content=content,
            usage=usage,
            latency_seconds=latency,
            model=self.model_name,
            provider=self.provider_name,
            cost_usd=cost,
            raw_response=message,
        )

    def chat(
        self,
        messages: List[ChatMessage],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ModelResponse:
        """Multi-turn conversation call via Messages API."""
        start_time = time.perf_counter()

        formatted_messages = []
        for msg in messages:
            # Claude requires 'user' or 'assistant' in messages
            if msg.role in ("user", "assistant"):
                formatted_messages.append({"role": msg.role, "content": msg.content})

        def _call() -> Any:
            params: dict[str, Any] = {
                "model": self.model_name,
                "messages": formatted_messages,
                "max_tokens": max_tokens or 4096,
            }
            if system:
                params["system"] = system
            if temperature is not None:
                params["temperature"] = temperature
            return self._client.messages.create(**params)

        message = self._execute_with_retry("chat", _call)
        latency = time.perf_counter() - start_time

        content = ""
        if hasattr(message, "content") and message.content:
            text_blocks = [block.text for block in message.content if getattr(block, "type", None) == "text" or hasattr(block, "text")]
            content = "".join(text_blocks)

        usage_obj = getattr(message, "usage", None)
        in_tok = getattr(usage_obj, "input_tokens", 0) if usage_obj else 0
        out_tok = getattr(usage_obj, "output_tokens", 0) if usage_obj else 0
        raw_cache_read = getattr(usage_obj, "cache_read_input_tokens", 0) if usage_obj else 0
        raw_cache_create = getattr(usage_obj, "cache_creation_input_tokens", 0) if usage_obj else 0
        cached_tok = raw_cache_read if isinstance(raw_cache_read, int) else 0
        cache_create_tok = raw_cache_create if isinstance(raw_cache_create, int) else 0
        usage = TokenUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            cached_tokens=cached_tok,
            cache_creation_tokens=cache_create_tok,
        )
        cost = self.calculate_cost(usage.input_tokens, usage.output_tokens) + (
            self.calculate_cost(cached_tok, 0) * 0.1
        )

        return ModelResponse(
            content=content,
            usage=usage,
            latency_seconds=latency,
            model=self.model_name,
            provider=self.provider_name,
            cost_usd=cost,
            raw_response=message,
        )

    def stream(
        self,
        messages: List[ChatMessage],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Iterator[str]:
        """Stream response tokens using AnthropicFoundry streaming context."""
        formatted_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in messages
            if msg.role in ("user", "assistant")
        ]

        params: dict[str, Any] = {
            "model": self.model_name,
            "messages": formatted_messages,
            "max_tokens": max_tokens or 4096,
        }
        if system:
            params["system"] = system
        if temperature is not None:
            params["temperature"] = temperature

        def _get_stream():
            return self._client.messages.stream(**params)

        self.last_stream_usage = None
        stream_ctx = self._execute_with_retry("stream", _get_stream)
        with stream_ctx as stream:
            for text in stream.text_stream:
                yield text
            try:
                final_msg = stream.get_final_message()
                u = getattr(final_msg, "usage", None)
                if u is not None:
                    in_tok = int(getattr(u, "input_tokens", 0) or 0)
                    out_tok = int(getattr(u, "output_tokens", 0) or 0)
                    cached_tok = int(getattr(u, "cache_read_input_tokens", 0) or 0)
                    self.last_stream_usage = TokenUsage(
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        total_tokens=in_tok + out_tok,
                        cached_tokens=cached_tok,
                    )
            except Exception:
                pass

    def generate_structured(
        self,
        prompt: str,
        schema: Type[BaseModel],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> ModelResponse:
        """Generate structured response. Tries native output_config or structured prompt."""
        start_time = time.perf_counter()
        schema_json = json.dumps(schema.model_json_schema(), indent=2)

        def _call_native() -> Any:
            params: dict[str, Any] = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens or 4096,
                "output_config": {
                    "format": {
                        "type": "json_schema",
                        "schema": schema.model_json_schema()
                    }
                }
            }
            if system:
                params["system"] = system
            return self._client.messages.create(**params)

        try:
            message = self._execute_with_retry("generate_structured", _call_native)
        except Exception as e:
            # Check if output_config or json_schema is unsupported by this deployment
            err_msg = str(e).lower()
            if "output_config" in err_msg or "json_schema" in err_msg or "unknown parameter" in err_msg:
                # Provide clear error for unsupported capability as required by Section 5
                raise UnsupportedCapabilityError(
                    f"Native json_schema structured output is not supported by this Claude deployment: {e}"
                ) from e
            raise

        latency = time.perf_counter() - start_time
        content = ""
        if hasattr(message, "content") and message.content:
            text_blocks = [block.text for block in message.content if getattr(block, "type", None) == "text" or hasattr(block, "text")]
            content = "".join(text_blocks)

        usage_obj = getattr(message, "usage", None)
        in_tok = getattr(usage_obj, "input_tokens", 0) if usage_obj else 0
        out_tok = getattr(usage_obj, "output_tokens", 0) if usage_obj else 0
        raw_cache_read = getattr(usage_obj, "cache_read_input_tokens", 0) if usage_obj else 0
        raw_cache_create = getattr(usage_obj, "cache_creation_input_tokens", 0) if usage_obj else 0
        cached_tok = raw_cache_read if isinstance(raw_cache_read, int) else 0
        cache_create_tok = raw_cache_create if isinstance(raw_cache_create, int) else 0
        usage = TokenUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            cached_tokens=cached_tok,
            cache_creation_tokens=cache_create_tok,
        )
        cost = self.calculate_cost(usage.input_tokens, usage.output_tokens) + (
            self.calculate_cost(cached_tok, 0) * 0.1
        )

        return ModelResponse(
            content=content,
            usage=usage,
            latency_seconds=latency,
            model=self.model_name,
            provider=self.provider_name,
            cost_usd=cost,
            raw_response=message,
        )

    def chat_with_tools(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDefinition],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ModelResponse:
        """Send messages and tool schemas via Messages API, parsing tool_use blocks."""
        start_time = time.perf_counter()

        formatted_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "user":
                formatted_messages.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        blocks.append({
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        })
                formatted_messages.append({"role": "assistant", "content": blocks or msg.content})
            elif msg.role == "tool":
                tr_block = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id,
                    "content": msg.content,
                    "is_error": msg.is_error,
                }
                if (
                    formatted_messages
                    and formatted_messages[-1]["role"] == "user"
                    and isinstance(formatted_messages[-1]["content"], list)
                ):
                    formatted_messages[-1]["content"].append(tr_block)
                else:
                    formatted_messages.append({"role": "user", "content": [tr_block]})

        formatted_tools = [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            }
            for t in tools
        ]

        def _call() -> Any:
            params: dict[str, Any] = {
                "model": self.model_name,
                "messages": formatted_messages,
                "tools": formatted_tools,
                "max_tokens": max_tokens or 4096,
            }
            if system:
                params["system"] = system
            if temperature is not None:
                params["temperature"] = temperature
            return self._client.messages.create(**params)

        message = self._execute_with_retry("chat_with_tools", _call)
        latency = time.perf_counter() - start_time

        text_parts: List[str] = []
        parsed_tool_calls: List[ToolCall] = []

        for block in getattr(message, "content", None) or []:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                text_parts.append(getattr(block, "text", ""))
            elif block_type == "tool_use":
                raw_input = getattr(block, "input", {})
                parse_error: Optional[str] = None
                if isinstance(raw_input, dict):
                    args = raw_input
                else:
                    args = {}
                    parse_error = f"Expected dict tool input, got {type(raw_input).__name__}"
                parsed_tool_calls.append(
                    ToolCall(
                        id=getattr(block, "id", ""),
                        name=getattr(block, "name", ""),
                        arguments=args,
                        parse_error=parse_error,
                    )
                )

        usage_obj = getattr(message, "usage", None)
        in_tok = getattr(usage_obj, "input_tokens", 0) if usage_obj else 0
        out_tok = getattr(usage_obj, "output_tokens", 0) if usage_obj else 0
        raw_cache_read = getattr(usage_obj, "cache_read_input_tokens", 0) if usage_obj else 0
        raw_cache_create = getattr(usage_obj, "cache_creation_input_tokens", 0) if usage_obj else 0
        cached_tok = raw_cache_read if isinstance(raw_cache_read, int) else 0
        cache_create_tok = raw_cache_create if isinstance(raw_cache_create, int) else 0
        usage = TokenUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            cached_tokens=cached_tok,
            cache_creation_tokens=cache_create_tok,
        )
        cost = self.calculate_cost(usage.input_tokens, usage.output_tokens) + (
            self.calculate_cost(cached_tok, 0) * 0.1
        )

        return ModelResponse(
            content="".join(text_parts),
            usage=usage,
            latency_seconds=latency,
            model=self.model_name,
            provider=self.provider_name,
            cost_usd=cost,
            tool_calls=parsed_tool_calls,
            stop_reason=getattr(message, "stop_reason", None),
            raw_response=message,
        )

