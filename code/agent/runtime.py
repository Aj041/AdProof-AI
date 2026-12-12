"""Bounded provider/tool-call execution without embedding decision reasoning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from .contracts import ChatMessage, ChatResponse
from .provider import (
    LLMClient,
    LLMError,
    ProviderAttempt,
    StructuredResponseError,
)
from .registry import ToolArgumentError, ToolError, ToolRegistry
from .trace import TraceWriter
from .usage import UsageSnapshot


class ToolLoopLimitError(LLMError):
    pass


@dataclass(frozen=True, slots=True)
class ToolCallRecord:
    call_id: str
    name: str
    arguments: dict[str, Any]
    succeeded: bool
    source_ids: tuple[str, ...] = ()
    error_type: str | None = None
    initiated_by: Literal["model", "orchestrator"] = "model"


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    response: ChatResponse
    messages: tuple[ChatMessage, ...]
    tool_call_count: int
    tool_error_count: int
    usage: UsageSnapshot
    structured_response: Any = None
    tool_calls: tuple[ToolCallRecord, ...] = ()
    source_ids: tuple[str, ...] = ()


class ToolCallingAgent:
    """Run provider tool calls with strict round limits and a bound registry."""

    def __init__(
        self,
        client: LLMClient,
        *,
        max_tool_rounds: int = 8,
        max_tool_calls_per_response: int = 16,
        trace_writer: TraceWriter | None = None,
    ) -> None:
        if not 0 <= max_tool_rounds <= 16:
            raise ValueError("Tool rounds must be between 0 and 16.")
        if not 1 <= max_tool_calls_per_response <= 32:
            raise ValueError("Tool calls per response must be between 1 and 32.")
        self.client = client
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_calls_per_response = max_tool_calls_per_response
        self.trace_writer = trace_writer

    def run(
        self,
        case_id: str,
        registry: ToolRegistry,
        messages: Sequence[ChatMessage],
        *,
        response_format: dict[str, Any] | None = None,
        allowed_tool_names: frozenset[str] | None = None,
    ) -> AgentRunResult:
        if registry.case_id != case_id:
            raise ValueError("The tool registry is bound to a different case.")
        if allowed_tool_names is not None:
            unknown = allowed_tool_names - {
                definition.name for definition in registry.definitions
            }
            if unknown:
                raise ValueError(
                    f"Unknown tool name(s): {', '.join(sorted(unknown))}."
                )
        conversation = list(messages)
        tool_call_count = 0
        tool_error_count = 0
        retrieved_source_ids: set[str] = set()
        tool_records: list[ToolCallRecord] = []
        model_identifier = f"{self.client.provider.name}/{self.client.config.model}"
        try:
            for round_index in range(self.max_tool_rounds + 1):
                response = self.client.complete(
                    case_id,
                    conversation,
                    tools=registry.provider_tools(allowed_tool_names),
                    response_format=response_format,
                    on_attempt=lambda attempt: self._trace_attempt(
                        case_id,
                        registry,
                        attempt,
                    ),
                )
                conversation.append(
                    ChatMessage(
                        role="assistant",
                        content=response.content,
                        tool_calls=response.tool_calls,
                    )
                )
                if not response.tool_calls:
                    structured = None
                    if response_format is not None:
                        try:
                            structured = response.parse_structured()
                        except ValueError as error:
                            raise StructuredResponseError(
                                "The provider did not return valid structured JSON."
                            ) from error
                    return self._finish(
                        case_id,
                        model_identifier,
                        registry,
                        response,
                        conversation,
                        tool_call_count,
                        tool_error_count,
                        retrieved_source_ids,
                        tool_records,
                        structured,
                    )
                if round_index >= self.max_tool_rounds:
                    raise ToolLoopLimitError(
                        "The provider exceeded the configured tool-call round limit."
                    )
                if len(response.tool_calls) > self.max_tool_calls_per_response:
                    raise ToolLoopLimitError(
                        "The provider exceeded the configured tool-call count per response."
                    )
                for tool_call in response.tool_calls:
                    tool_call_count += 1
                    try:
                        if (
                            allowed_tool_names is not None
                            and tool_call.name not in allowed_tool_names
                        ):
                            raise ToolArgumentError(
                                f"Tool {tool_call.name!r} is not available in this run."
                            )
                        execution = registry.execute(
                            tool_call.name,
                            tool_call.arguments,
                        )
                    except ToolError as error:
                        tool_error_count += 1
                        tool_records.append(
                            ToolCallRecord(
                                call_id=tool_call.call_id,
                                name=tool_call.name,
                                arguments={},
                                succeeded=False,
                                error_type=type(error).__name__,
                            )
                        )
                        safe_error = {
                            "error_type": type(error).__name__,
                            "detail": str(error),
                        }
                        self._write_trace(
                            case_id,
                            registry,
                            event_type="tool_call_rejected",
                            tool_name=tool_call.name,
                            arguments={
                                "validated": False,
                                "values": tool_call.arguments,
                            },
                            error=safe_error,
                            retries=self._usage_retry_count(case_id),
                        )
                        conversation.append(
                            ChatMessage(
                                role="tool",
                                tool_call_id=tool_call.call_id,
                                content=json.dumps(safe_error, ensure_ascii=False),
                            )
                        )
                    else:
                        retrieved_source_ids.update(execution.source_ids)
                        tool_records.append(
                            ToolCallRecord(
                                call_id=tool_call.call_id,
                                name=execution.name,
                                arguments=execution.arguments,
                                succeeded=True,
                                source_ids=execution.source_ids,
                            )
                        )
                        self._write_trace(
                            case_id,
                            registry,
                            event_type="tool_call_completed",
                            tool_name=execution.name,
                            arguments={
                                "validated": True,
                                "values": execution.arguments,
                            },
                            result_summary=execution.summary,
                            source_ids=execution.source_ids,
                            retries=self._usage_retry_count(case_id),
                        )
                        conversation.append(
                            ChatMessage(
                                role="tool",
                                tool_call_id=tool_call.call_id,
                                content=execution.to_model_json(),
                            )
                        )
            raise AssertionError("Bounded tool loop exited unexpectedly.")
        except LLMError as error:
            self._write_trace(
                case_id,
                registry,
                event_type="run_failed",
                error={"error_type": type(error).__name__, "detail": str(error)},
                source_ids=tuple(sorted(retrieved_source_ids)),
                retries=self._usage_retry_count(case_id),
            )
            raise

    def _finish(
        self,
        case_id: str,
        model_identifier: str,
        registry: ToolRegistry,
        response: ChatResponse,
        messages: list[ChatMessage],
        tool_call_count: int,
        tool_error_count: int,
        source_ids: set[str],
        tool_records: list[ToolCallRecord],
        structured: Any,
    ) -> AgentRunResult:
        usage = self.client.usage_tracker.snapshot(case_id)
        decision = registry.decision_summary()
        validation = _validation_summary(decision)
        if self.trace_writer is not None:
            self.trace_writer.write(
                case_id=case_id,
                model_identifier=model_identifier,
                event_type="run_completed",
                result_summary={
                    "tool_call_count": tool_call_count,
                    "tool_error_count": tool_error_count,
                    "structured_response": structured is not None,
                },
                source_ids=tuple(sorted(source_ids)),
                decision_summary=decision,
                validation=validation,
                retries=usage.retries,
                usage=usage,
                latency_ms=usage.latency_ms,
            )
        return AgentRunResult(
            response=response,
            messages=tuple(messages),
            tool_call_count=tool_call_count,
            tool_error_count=tool_error_count,
            usage=usage,
            structured_response=structured,
            tool_calls=tuple(tool_records),
            source_ids=tuple(sorted(source_ids)),
        )

    def _trace_attempt(
        self,
        case_id: str,
        registry: ToolRegistry,
        attempt: ProviderAttempt,
    ) -> None:
        self._write_trace(
            case_id,
            registry,
            event_type="provider_attempt",
            attempt=attempt.attempt,
            latency_ms=attempt.latency_ms,
            error=(
                {"error_type": attempt.error_type}
                if attempt.error_type is not None
                else None
            ),
            retries=max(0, attempt.attempt - 1),
            result_summary={"succeeded": attempt.succeeded},
        )

    def _write_trace(
        self,
        case_id: str,
        registry: ToolRegistry,
        *,
        event_type: str,
        tool_name: str | None = None,
        arguments: Any = None,
        result_summary: Any = None,
        source_ids: tuple[str, ...] = (),
        error: Any = None,
        retries: int = 0,
        latency_ms: int | None = None,
        attempt: int | None = None,
    ) -> None:
        if self.trace_writer is None:
            return
        decision = registry.decision_summary()
        self.trace_writer.write(
            case_id=case_id,
            model_identifier=f"{self.client.provider.name}/{self.client.config.model}",
            event_type=event_type,
            tool_name=tool_name,
            arguments=arguments,
            result_summary=result_summary,
            source_ids=source_ids,
            decision_summary=decision,
            validation=_validation_summary(decision),
            error=error,
            retries=retries,
            usage=self._safe_usage_snapshot(case_id),
            latency_ms=latency_ms,
            attempt=attempt,
        )

    def _safe_usage_snapshot(self, case_id: str) -> Any:
        try:
            return self.client.usage_tracker.snapshot(case_id)
        except KeyError:
            return None

    def _usage_retry_count(self, case_id: str) -> int:
        try:
            return self.client.usage_tracker.snapshot(case_id).retries
        except KeyError:
            return 0


def _validation_summary(decision: dict[str, Any] | None) -> Any:
    if decision is None:
        return None
    return {
        "valid": decision.get("validation_valid"),
        "violation_count": decision.get("validation_violation_count"),
        "violation_codes": decision.get("validation_violation_codes", ()),
    }
