"""Provider abstraction, OpenAI-compatible transport, and bounded client retries."""

from __future__ import annotations

import json
import os
import socket
import time
from collections import deque
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Mapping, Protocol, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .contracts import ChatMessage, ChatRequest, ChatResponse, ProviderUsage, ToolCall
from .usage import UsageTracker


class LLMError(RuntimeError):
    """Base class for explicit provider and orchestration failures."""


class AgentConfigurationError(LLMError, ValueError):
    pass


class MissingCredentialsError(LLMError):
    pass


class ProviderResponseError(LLMError):
    pass


class StructuredResponseError(LLMError):
    pass


class TransientProviderError(LLMError):
    pass


class ProviderTimeoutError(TransientProviderError):
    pass


class ProviderRateLimitError(TransientProviderError):
    pass


class ProviderUnavailableError(TransientProviderError):
    pass


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    provider: str
    model: str
    base_url: str
    api_key_env: str
    timeout_seconds: float = 30.0
    max_retries: int = 2
    retry_backoff_seconds: float = 0.0
    max_tokens: int = 2048
    estimate_missing_tokens: bool = True
    input_price_per_million: Decimal | None = None
    output_price_per_million: Decimal | None = None

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise AgentConfigurationError("A provider identifier must be configured.")
        if not self.model.strip():
            raise AgentConfigurationError("A model name must be configured.")
        if not self.base_url.startswith(("http://", "https://")):
            raise AgentConfigurationError("The provider base URL must use HTTP or HTTPS.")
        if not self.api_key_env.isidentifier():
            raise AgentConfigurationError("The API-key environment variable name is invalid.")
        if not 0 < self.timeout_seconds <= 300:
            raise AgentConfigurationError("Timeout must be greater than 0 and at most 300 seconds.")
        if not 0 <= self.max_retries <= 5:
            raise AgentConfigurationError("Retries must be between 0 and 5.")
        if not 0 <= self.retry_backoff_seconds <= 5:
            raise AgentConfigurationError("Retry backoff must be between 0 and 5 seconds.")
        if not 1 <= self.max_tokens <= 1_000_000:
            raise AgentConfigurationError("The token limit must be between 1 and 1,000,000.")
        for price in (self.input_price_per_million, self.output_price_per_million):
            if price is not None and price < 0:
                raise AgentConfigurationError("Configured token prices cannot be negative.")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> ProviderConfig:
        values = os.environ if environ is None else environ
        try:
            model = values.get("LLM_MODEL", "")
            return cls(
                provider=values.get("LLM_PROVIDER", "openai-compatible"),
                model=model,
                base_url=values.get(
                    "OPENAI_BASE_URL",
                    "https://api.openai.com/v1",
                ).rstrip("/"),
                api_key_env=values.get("LLM_API_KEY_ENV", "OPENAI_API_KEY"),
                timeout_seconds=float(values.get("LLM_TIMEOUT_SECONDS", "30")),
                max_retries=int(values.get("LLM_MAX_RETRIES", "2")),
                retry_backoff_seconds=float(
                    values.get("LLM_RETRY_BACKOFF_SECONDS", "0")
                ),
                max_tokens=int(values.get("LLM_MAX_TOKENS", "2048")),
                estimate_missing_tokens=_parse_bool(
                    values.get("LLM_ESTIMATE_MISSING_TOKENS", "true")
                ),
                input_price_per_million=_optional_decimal(
                    values.get("LLM_INPUT_PRICE_PER_MILLION")
                ),
                output_price_per_million=_optional_decimal(
                    values.get("LLM_OUTPUT_PRICE_PER_MILLION")
                ),
            )
        except (ValueError, InvalidOperation) as error:
            raise AgentConfigurationError(
                "LLM environment configuration contains an invalid value."
            ) from error


@dataclass(frozen=True, slots=True)
class ProviderAttempt:
    attempt: int
    succeeded: bool
    latency_ms: int
    error_type: str | None = None


class LLMProvider(Protocol):
    name: str

    def complete(self, request: ChatRequest, *, timeout_seconds: float) -> ChatResponse: ...


class OpenAICompatibleProvider:
    name = "openai-compatible"

    def __init__(
        self,
        config: ProviderConfig,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        if config.provider != self.name:
            raise AgentConfigurationError(
                "OpenAICompatibleProvider requires provider='openai-compatible'."
            )
        self.config = config
        self.environ = os.environ if environ is None else environ

    def complete(
        self,
        request: ChatRequest,
        *,
        timeout_seconds: float,
    ) -> ChatResponse:
        api_key = self.environ.get(self.config.api_key_env)
        if not api_key:
            raise MissingCredentialsError(
                f"Missing API credentials in environment variable {self.config.api_key_env}."
            )
        payload = _request_payload(request)
        http_request = Request(
            f"{self.config.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(http_request, timeout=timeout_seconds) as response:
                raw_response = response.read()
        except HTTPError as error:
            if error.code == 429:
                raise ProviderRateLimitError("The provider rate limit was reached.") from error
            if error.code >= 500:
                raise ProviderUnavailableError(
                    f"The provider returned HTTP {error.code}."
                ) from error
            raise ProviderResponseError(
                f"The provider rejected the request with HTTP {error.code}."
            ) from error
        except (TimeoutError, socket.timeout) as error:
            raise ProviderTimeoutError("The provider request timed out.") from error
        except URLError as error:
            if isinstance(error.reason, (TimeoutError, socket.timeout)):
                raise ProviderTimeoutError("The provider request timed out.") from error
            raise ProviderUnavailableError("The provider could not be reached.") from error
        try:
            parsed = json.loads(raw_response)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ProviderResponseError("The provider returned invalid JSON.") from error
        return _parse_response(parsed)


class MockProvider:
    """Deterministic provider double; queue exceptions to exercise retry paths."""

    name = "mock"

    def __init__(self, responses: Sequence[ChatResponse | Exception]) -> None:
        self._responses = deque(responses)
        self.requests: list[ChatRequest] = []
        self.timeouts: list[float] = []

    def complete(
        self,
        request: ChatRequest,
        *,
        timeout_seconds: float,
    ) -> ChatResponse:
        self.requests.append(request)
        self.timeouts.append(timeout_seconds)
        if not self._responses:
            raise ProviderResponseError("Mock provider has no queued response.")
        result = self._responses.popleft()
        if isinstance(result, Exception):
            raise result
        return result


class LLMClient:
    def __init__(
        self,
        provider: LLMProvider,
        config: ProviderConfig,
        usage_tracker: UsageTracker,
        *,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.provider = provider
        self.config = config
        self.usage_tracker = usage_tracker
        self._sleeper = sleeper

    def complete(
        self,
        case_id: str,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[dict[str, Any]] = (),
        response_format: dict[str, Any] | None = None,
        on_attempt: Callable[[ProviderAttempt], None] | None = None,
    ) -> ChatResponse:
        request = ChatRequest(
            model=self.config.model,
            messages=tuple(messages),
            tools=tuple(tools),
            response_format=response_format,
            max_tokens=self.config.max_tokens,
        )
        for attempt_index in range(self.config.max_retries + 1):
            started = time.perf_counter()
            try:
                response = self.provider.complete(
                    request,
                    timeout_seconds=self.config.timeout_seconds,
                )
            except TransientProviderError as error:
                latency_ms = _elapsed_ms(started)
                self._record_attempt(
                    case_id,
                    request,
                    None,
                    None,
                    latency_ms,
                    succeeded=False,
                    is_retry=attempt_index > 0,
                )
                if on_attempt is not None:
                    on_attempt(
                        ProviderAttempt(
                            attempt=attempt_index + 1,
                            succeeded=False,
                            latency_ms=latency_ms,
                            error_type=type(error).__name__,
                        )
                    )
                if attempt_index >= self.config.max_retries:
                    raise
                delay = min(
                    self.config.retry_backoff_seconds * (2**attempt_index),
                    5.0,
                )
                if delay:
                    self._sleeper(delay)
            except LLMError:
                latency_ms = _elapsed_ms(started)
                self._record_attempt(
                    case_id,
                    request,
                    None,
                    None,
                    latency_ms,
                    succeeded=False,
                    is_retry=attempt_index > 0,
                )
                if on_attempt is not None:
                    on_attempt(
                        ProviderAttempt(
                            attempt=attempt_index + 1,
                            succeeded=False,
                            latency_ms=latency_ms,
                            error_type="LLMError",
                        )
                    )
                raise
            else:
                latency_ms = _elapsed_ms(started)
                estimated_input, estimated_output = self._estimates(request, response)
                self._record_attempt(
                    case_id,
                    request,
                    response.usage,
                    (estimated_input, estimated_output),
                    latency_ms,
                    succeeded=True,
                    is_retry=attempt_index > 0,
                )
                if on_attempt is not None:
                    on_attempt(
                        ProviderAttempt(
                            attempt=attempt_index + 1,
                            succeeded=True,
                            latency_ms=latency_ms,
                        )
                    )
                return response
        raise AssertionError("Bounded provider retry loop exited unexpectedly.")

    def _record_attempt(
        self,
        case_id: str,
        request: ChatRequest,
        usage: ProviderUsage | None,
        estimates: tuple[int | None, int | None] | None,
        latency_ms: int,
        *,
        succeeded: bool,
        is_retry: bool,
    ) -> None:
        estimated_input, estimated_output = estimates or (None, None)
        if not self.config.estimate_missing_tokens:
            estimated_input = None
            estimated_output = None
        self.usage_tracker.record_attempt(
            case_id,
            self.provider.name,
            request.model,
            usage,
            estimated_input_tokens=estimated_input,
            estimated_output_tokens=estimated_output,
            latency_ms=latency_ms,
            succeeded=succeeded,
            is_retry=is_retry,
        )

    def _estimates(
        self,
        request: ChatRequest,
        response: ChatResponse,
    ) -> tuple[int | None, int]:
        input_estimate = None
        if not any(
            isinstance(message.content, list)
            and any(
                isinstance(item, dict) and item.get("type") == "image_url"
                for item in message.content
            )
            for message in request.messages
        ):
            input_text = json.dumps(_request_payload(request), ensure_ascii=False)
            input_estimate = _estimate_token_count(input_text)
        output_text = response.content or ""
        if response.tool_calls:
            output_text += json.dumps(
                [
                    {
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                    for call in response.tool_calls
                ],
                ensure_ascii=False,
            )
        return input_estimate, _estimate_token_count(output_text)


def _request_payload(request: ChatRequest) -> dict[str, Any]:
    messages = []
    for message in request.messages:
        item: dict[str, Any] = {"role": message.role}
        if message.content is not None:
            item["content"] = message.content
        if message.name is not None:
            item["name"] = message.name
        if message.tool_call_id is not None:
            item["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            item["tool_calls"] = [
                {
                    "id": tool_call.call_id,
                    "type": "function",
                    "function": {
                        "name": tool_call.name,
                        "arguments": json.dumps(tool_call.arguments, ensure_ascii=False),
                    },
                }
                for tool_call in message.tool_calls
            ]
        messages.append(item)
    payload: dict[str, Any] = {
        "model": request.model,
        "messages": messages,
    }
    if request.tools:
        payload["tools"] = list(request.tools)
    if request.response_format is not None:
        payload["response_format"] = request.response_format
    if request.max_tokens is not None:
        payload["max_tokens"] = request.max_tokens
    return payload


def _parse_response(payload: Any) -> ChatResponse:
    if not isinstance(payload, dict):
        raise ProviderResponseError("The provider response has an invalid shape.")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ProviderResponseError("The provider response has no message choice.")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ProviderResponseError("The provider response message is missing.")
    content = _content_text(message.get("content"))
    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise ProviderResponseError("The provider returned invalid tool calls.")
    tool_calls = tuple(_parse_tool_call(raw) for raw in raw_calls)
    raw_usage = payload.get("usage")
    usage = _parse_usage(raw_usage)
    model = payload.get("model")
    return ChatResponse(
        content=content,
        tool_calls=tool_calls,
        usage=usage,
        model=model if isinstance(model, str) else None,
    )


def _parse_tool_call(value: Any) -> ToolCall:
    if not isinstance(value, dict):
        raise ProviderResponseError("The provider returned a malformed tool call.")
    function = value.get("function")
    if not isinstance(function, dict):
        raise ProviderResponseError("The provider tool call has no function.")
    call_id = value.get("id")
    name = function.get("name")
    raw_arguments = function.get("arguments")
    if not isinstance(call_id, str) or not isinstance(name, str):
        raise ProviderResponseError("The provider tool call is missing its ID or name.")
    try:
        arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
    except json.JSONDecodeError as error:
        raise ProviderResponseError("The provider tool-call arguments are not valid JSON.") from error
    if not isinstance(arguments, dict) or not all(
        isinstance(key, str) for key in arguments
    ):
        raise ProviderResponseError("The provider tool-call arguments must be a JSON object.")
    return ToolCall(call_id=call_id, name=name, arguments=arguments)


def _parse_usage(value: Any) -> ProviderUsage | None:
    if not isinstance(value, dict):
        return None
    return ProviderUsage(
        input_tokens=_nonnegative_int(value.get("prompt_tokens")),
        output_tokens=_nonnegative_int(value.get("completion_tokens")),
    )


def _content_text(value: Any) -> str | None:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, list):
        text_parts = [
            item["text"]
            for item in value
            if isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
        ]
        return "".join(text_parts) if text_parts else None
    raise ProviderResponseError("The provider message content has an unsupported shape.")


def _nonnegative_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _estimate_token_count(text: str) -> int:
    encoded_length = len(text.encode("utf-8"))
    return (encoded_length + 3) // 4


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _optional_decimal(value: str | None) -> Decimal | None:
    return Decimal(value) if value and value.strip() else None


def _parse_bool(value: str) -> bool:
    normalized = value.casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError("Boolean setting must be true or false.")


def create_llm_client(
    config: ProviderConfig | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> LLMClient:
    selected_config = config or ProviderConfig.from_env(environ)
    if selected_config.provider != "openai-compatible":
        raise AgentConfigurationError(
            f"No built-in transport is configured for {selected_config.provider!r}."
        )
    provider = OpenAICompatibleProvider(selected_config, environ=environ)
    tracker = UsageTracker(
        input_price_per_million=selected_config.input_price_per_million,
        output_price_per_million=selected_config.output_price_per_million,
    )
    return LLMClient(provider, selected_config, tracker, sleeper=sleeper)
