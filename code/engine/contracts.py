"""Typed contracts for deterministic decision plans and metric calculations."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any


class MetricStatus(StrEnum):
    CONFIRMED = "confirmed"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"
    PARTIAL_WINDOW = "partial_window"
    PROJECTED = "projected"


@dataclass(frozen=True, slots=True, order=True)
class CandidateKey:
    ad_id: str
    scope_id: str


@dataclass(frozen=True, slots=True)
class Metric:
    name: str
    value: Decimal | None
    unit: str
    status: MetricStatus
    numerator: Decimal | None = None
    denominator: Decimal | None = None
    window_days: int | None = None
    definitions: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    excluded_source_ids: tuple[str, ...] = ()
    detail: str = ""


@dataclass(frozen=True, slots=True)
class CandidateMetrics:
    primary: Metric
    spend: Metric
    qualifying_outcomes: Metric
    cost_per_outcome: Metric
    outcome_efficiency: Metric
    funnel: tuple[Metric, ...]
    secondary: tuple[Metric, ...]
    unit_contribution: Metric
    net_value: Metric


@dataclass(frozen=True, slots=True)
class UnresolvedCondition:
    code: str
    detail: str
    source_ids: tuple[str, ...] = ()
    blocking: bool = True


@dataclass(frozen=True, slots=True)
class CandidateDecision:
    key: CandidateKey
    ad_source: str
    scope_eligibility: bool | None
    can_allocate: bool
    reasons: tuple[str, ...]
    unresolved_conditions: tuple[UnresolvedCondition, ...]
    metrics: CandidateMetrics
    maximum_spend_usd: Decimal | None
    remaining_capacity: int | None
    supporting_source_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PlanAllocation:
    ad_id: str
    scope_id: str
    allocation_usd: Decimal
    projected_outcomes: Decimal | None
    status: MetricStatus
    source_ids: tuple[str, ...]
    booking_option_id: str | None = None
    projected_secondary: Metric | None = None


@dataclass(frozen=True, slots=True)
class ConstraintCheck:
    name: str
    passed: bool
    observed: Decimal | None
    limit: Decimal | None
    source_ids: tuple[str, ...] = ()
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ValidationViolation:
    code: str
    detail: str
    source_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ValidationResult:
    valid: bool
    violations: tuple[ValidationViolation, ...]


@dataclass(frozen=True, slots=True)
class DecisionPlan:
    case_id: str
    objective: str
    budget_usd: Decimal
    allocations: tuple[PlanAllocation, ...]
    unallocated_budget_usd: Decimal
    candidates: tuple[CandidateDecision, ...]
    constraint_checks: tuple[ConstraintCheck, ...]
    unresolved_conditions: tuple[UnresolvedCondition, ...]
    validation: ValidationResult

    def to_dict(self) -> dict[str, Any]:
        return _serialize(self)


def _serialize(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _serialize(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, (tuple, list)):
        return [_serialize(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _serialize(item) for key, item in value.items()}
    if isinstance(value, (date,)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, StrEnum):
        return value.value
    return value
