"""Immutable contracts mirroring the request CSV and SQLite schemas."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any


class EvidenceStatus(StrEnum):
    CONFIRMED = "confirmed"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class MarketingRequest:
    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: date
    budget_usd: Decimal
    objective: str
    success_event: str
    outcome_value_usd: Decimal | None
    incentive_cost_usd: Decimal | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: Decimal


@dataclass(frozen=True, slots=True)
class CampaignBrief:
    campaign_id: str
    title: str
    content: str
    source_path: Path


@dataclass(frozen=True, slots=True)
class Scope:
    scope_id: str
    case_id: str | None
    country: str
    region: str | None
    audience: str
    platform: str
    channel: str
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    eligible: bool | None
    max_spend_usd: Decimal | None


@dataclass(frozen=True, slots=True)
class Ad:
    ad_id: str
    campaign_id: str
    ad_copy: str | None
    cta: str | None
    media_path: str
    ad_source: str
    brand: str


@dataclass(frozen=True, slots=True)
class Delivery:
    delivery_id: str
    scope_id: str
    delivery_date: date
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    spend_usd: Decimal
    ad_id: str


@dataclass(frozen=True, slots=True)
class OutcomeReport:
    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: int | None
    reported_on: date
    settles_on: date | None
    measurement_definition: str | None


@dataclass(frozen=True, slots=True)
class SecondaryReport:
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int
    reported_on: date
    settles_on: date | None


@dataclass(frozen=True, slots=True)
class AdLimit:
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Decimal | None
    remaining_capacity: int | None
    effective_on: date
    reported_on: date
    reason: str


@dataclass(frozen=True, slots=True)
class ABTestArm:
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: date

    @property
    def source_id(self) -> str:
        return f"{self.comparison_id}:{self.arm_id}:{self.delivery_id}"


@dataclass(frozen=True, slots=True)
class VideoSegment:
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None
    reported_on: date


@dataclass(frozen=True, slots=True)
class EvidenceReference:
    source_id: str
    source_type: str
    detail: str


@dataclass(frozen=True, slots=True)
class OutcomeEvidence:
    report: OutcomeReport
    status: EvidenceStatus


@dataclass(frozen=True, slots=True)
class SecondaryEvidence:
    report: SecondaryReport
    status: EvidenceStatus


@dataclass(frozen=True, slots=True)
class EvidenceGap:
    source_type: str
    delivery_id: str
    expected_metric: str
    status: EvidenceStatus
    detail: str


@dataclass(frozen=True, slots=True)
class EvidencePartition:
    scopes: tuple[Scope, ...]
    ads: tuple[Ad, ...]
    deliveries: tuple[Delivery, ...]
    outcomes: tuple[OutcomeEvidence, ...]
    secondary_reports: tuple[SecondaryEvidence, ...]
    video_segments: tuple[VideoSegment, ...]


@dataclass(frozen=True, slots=True)
class ComparisonEvidence:
    comparison_id: str
    arms: tuple[ABTestArm, ...]
    client: EvidencePartition
    peers: EvidencePartition
    unclassified_delivery_ids: tuple[str, ...]
    complete: bool


@dataclass(frozen=True, slots=True)
class ApplicableLimits:
    scopes: tuple[Scope, ...]
    ad_limits: tuple[AdLimit, ...]


@dataclass(frozen=True, slots=True)
class CreativeMetadata:
    ad: Ad
    resolved_media_paths: tuple[Path, ...]
    missing_media_paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EvidenceBundle:
    request: MarketingRequest
    campaign_brief: CampaignBrief
    scopes: tuple[Scope, ...]
    peer_scopes: tuple[Scope, ...]
    client: EvidencePartition
    peers: EvidencePartition
    unclassified_deliveries: tuple[Delivery, ...]
    ad_limits: tuple[AdLimit, ...]
    comparisons: tuple[ComparisonEvidence, ...]
    evidence_gaps: tuple[EvidenceGap, ...]
    evidence_refs: tuple[EvidenceReference, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible values while retaining numeric money values."""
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
