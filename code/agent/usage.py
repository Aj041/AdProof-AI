"""Per-case model usage accounting with explicit token provenance."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from threading import RLock

from .contracts import ProviderUsage


@dataclass(frozen=True, slots=True)
class TokenTotal:
    provider_reported: int = 0
    estimated: int = 0
    provider_reported_calls: int = 0
    estimated_calls: int = 0
    unavailable_calls: int = 0

    @property
    def complete_total(self) -> int | None:
        if self.unavailable_calls:
            return None
        return self.provider_reported + self.estimated

    @property
    def provenance(self) -> str:
        sources = []
        if self.provider_reported_calls:
            sources.append("provider_reported")
        if self.estimated_calls:
            sources.append("estimated")
        if self.unavailable_calls:
            sources.append("unavailable")
        return "+".join(sources) if sources else "unavailable"


@dataclass(frozen=True, slots=True)
class UsageSnapshot:
    case_id: str
    provider: str
    model: str
    model_calls: int
    input_tokens: TokenTotal
    output_tokens: TokenTotal
    estimated_cost_usd: Decimal | None
    cost_status: str
    latency_ms: int
    retries: int
    failures: int
    cache_hits: int
    cache_misses: int


@dataclass(slots=True)
class _MutableUsage:
    provider: str
    model: str
    model_calls: int = 0
    input_reported: int = 0
    input_estimated: int = 0
    input_reported_calls: int = 0
    input_estimated_calls: int = 0
    input_unavailable: int = 0
    output_reported: int = 0
    output_estimated: int = 0
    output_reported_calls: int = 0
    output_estimated_calls: int = 0
    output_unavailable: int = 0
    latency_ms: int = 0
    retries: int = 0
    failures: int = 0
    cache_hits: int = 0
    cache_misses: int = 0


class UsageTracker:
    def __init__(
        self,
        *,
        input_price_per_million: Decimal | None = None,
        output_price_per_million: Decimal | None = None,
    ) -> None:
        for price in (input_price_per_million, output_price_per_million):
            if price is not None and price < 0:
                raise ValueError("Token prices cannot be negative.")
        self.input_price_per_million = input_price_per_million
        self.output_price_per_million = output_price_per_million
        self._cases: dict[str, _MutableUsage] = {}
        self._lock = RLock()

    def record_attempt(
        self,
        case_id: str,
        provider: str,
        model: str,
        usage: ProviderUsage | None,
        *,
        estimated_input_tokens: int | None,
        estimated_output_tokens: int | None,
        latency_ms: int,
        succeeded: bool,
        is_retry: bool,
    ) -> None:
        if latency_ms < 0:
            raise ValueError("Latency cannot be negative.")
        input_value = usage.input_tokens if usage is not None else None
        output_value = usage.output_tokens if usage is not None else None
        with self._lock:
            state = self._cases.setdefault(
                case_id,
                _MutableUsage(provider=provider, model=model),
            )
            if state.provider != provider or state.model != model:
                raise ValueError("One case usage tracker cannot mix providers or models.")
            state.model_calls += 1
            state.latency_ms += latency_ms
            state.retries += int(is_retry)
            state.failures += int(not succeeded)
            self._add_token_count(
                state,
                "input",
                input_value,
                estimated_input_tokens,
            )
            self._add_token_count(
                state,
                "output",
                output_value,
                estimated_output_tokens,
            )

    def record_cache_hit(self, case_id: str, provider: str, model: str) -> None:
        self._record_cache(case_id, provider, model, hit=True)

    def record_cache_miss(self, case_id: str, provider: str, model: str) -> None:
        self._record_cache(case_id, provider, model, hit=False)

    def snapshot(self, case_id: str) -> UsageSnapshot:
        with self._lock:
            state = self._cases.get(case_id)
            if state is None:
                raise KeyError(f"No usage has been recorded for {case_id}.")
            input_tokens = TokenTotal(
                state.input_reported,
                state.input_estimated,
                state.input_reported_calls,
                state.input_estimated_calls,
                state.input_unavailable,
            )
            output_tokens = TokenTotal(
                state.output_reported,
                state.output_estimated,
                state.output_reported_calls,
                state.output_estimated_calls,
                state.output_unavailable,
            )
            cost = self._estimate_cost(input_tokens, output_tokens)
            return UsageSnapshot(
                case_id=case_id,
                provider=state.provider,
                model=state.model,
                model_calls=state.model_calls,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                estimated_cost_usd=cost,
                cost_status="estimated" if cost is not None else "unavailable",
                latency_ms=state.latency_ms,
                retries=state.retries,
                failures=state.failures,
                cache_hits=state.cache_hits,
                cache_misses=state.cache_misses,
            )

    @staticmethod
    def _add_token_count(
        state: _MutableUsage,
        direction: str,
        provider_value: int | None,
        estimated_value: int | None,
    ) -> None:
        if provider_value is not None and provider_value >= 0:
            setattr(
                state,
                f"{direction}_reported",
                getattr(state, f"{direction}_reported") + provider_value,
            )
            reported_calls_name = f"{direction}_reported_calls"
            setattr(
                state,
                reported_calls_name,
                getattr(state, reported_calls_name) + 1,
            )
        elif estimated_value is not None and estimated_value >= 0:
            setattr(
                state,
                f"{direction}_estimated",
                getattr(state, f"{direction}_estimated") + estimated_value,
            )
            estimated_calls_name = f"{direction}_estimated_calls"
            setattr(
                state,
                estimated_calls_name,
                getattr(state, estimated_calls_name) + 1,
            )
        else:
            field_name = f"{direction}_unavailable"
            setattr(state, field_name, getattr(state, field_name) + 1)

    def _record_cache(self, case_id: str, provider: str, model: str, *, hit: bool) -> None:
        with self._lock:
            state = self._cases.setdefault(
                case_id,
                _MutableUsage(provider=provider, model=model),
            )
            if state.provider != provider or state.model != model:
                raise ValueError("One case usage tracker cannot mix providers or models.")
            if hit:
                state.cache_hits += 1
            else:
                state.cache_misses += 1

    def _estimate_cost(
        self,
        input_tokens: TokenTotal,
        output_tokens: TokenTotal,
    ) -> Decimal | None:
        input_total = input_tokens.complete_total
        output_total = output_tokens.complete_total
        if (
            input_total is None
            or output_total is None
            or self.input_price_per_million is None
            or self.output_price_per_million is None
        ):
            return None
        return (
            Decimal(input_total) * self.input_price_per_million
            + Decimal(output_total) * self.output_price_per_million
        ) / Decimal(1_000_000)
