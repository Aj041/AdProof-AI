"""Deterministic, provenance-preserving metric reconstruction."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

from code.models import (
    Delivery,
    EvidenceBundle,
    EvidencePartition,
    EvidenceStatus,
    OutcomeEvidence,
    SecondaryEvidence,
)
from code.tools.evidence import outcome_status, secondary_status

from .contracts import CandidateKey, CandidateMetrics, Metric, MetricStatus, UnresolvedCondition
from .constraints import ConstraintSpec


_ZERO = Decimal(0)
_ONE_HUNDRED = Decimal(100)


class MetricsEngine:
    def calculate(
        self,
        bundle: EvidenceBundle,
        key: CandidateKey,
        constraints: ConstraintSpec,
        *,
        peers: bool = False,
    ) -> tuple[CandidateMetrics, tuple[UnresolvedCondition, ...]]:
        partition = bundle.peers if peers else bundle.client
        deliveries = tuple(
            delivery
            for delivery in partition.deliveries
            if delivery.ad_id == key.ad_id
            and delivery.scope_id == key.scope_id
            and delivery.delivery_date <= bundle.request.as_of
        )
        spend = self._spend(deliveries)
        outcomes, outcome_unresolved = self._qualifying_outcomes(bundle, partition, deliveries)
        secondary = self._secondary(bundle, partition, deliveries)
        funnel = self._funnel(deliveries, outcomes)
        cost = self._cost_per_outcome(spend, outcomes)
        efficiency = self._outcome_efficiency(spend, outcomes)
        contribution, contribution_unresolved = self._contribution(bundle, key, constraints)
        net_value = self._net_value(bundle, spend, outcomes, contribution)
        primary = {
            "cost_per_outcome": cost,
            "net_value": net_value,
            "max_confirmed_outcomes": outcomes,
        }.get(bundle.request.objective, outcomes)
        unresolved = outcome_unresolved + contribution_unresolved
        return (
            CandidateMetrics(
                primary=primary,
                spend=spend,
                qualifying_outcomes=outcomes,
                cost_per_outcome=cost,
                outcome_efficiency=efficiency,
                funnel=funnel,
                secondary=secondary,
                unit_contribution=contribution,
                net_value=net_value,
            ),
            unresolved,
        )

    @staticmethod
    def _spend(deliveries: tuple[Delivery, ...]) -> Metric:
        if not deliveries:
            return Metric(
                "spend",
                None,
                "USD",
                MetricStatus.UNAVAILABLE,
                detail="No cutoff-visible delivery records exist for this ad/scope.",
            )
        spend = sum((delivery.spend_usd for delivery in deliveries), _ZERO)
        return Metric(
            "spend",
            spend,
            "USD",
            MetricStatus.CONFIRMED,
            numerator=spend,
            source_ids=tuple(sorted(delivery.delivery_id for delivery in deliveries)),
            detail="Historical spend pooled for the same ad and scope.",
        )

    @staticmethod
    def _qualifying_outcomes(
        bundle: EvidenceBundle,
        partition: EvidencePartition,
        deliveries: tuple[Delivery, ...],
    ) -> tuple[Metric, tuple[UnresolvedCondition, ...]]:
        delivery_ids = {delivery.delivery_id for delivery in deliveries}
        matching = tuple(
            item
            for item in partition.outcomes
            if item.report.delivery_id in delivery_ids
            and item.report.event == bundle.request.success_event
            and item.report.stage.casefold() == "outcome"
            and item.report.reported_on <= bundle.request.as_of
        )
        selected: list[OutcomeEvidence] = []
        excluded: list[str] = []
        unresolved: list[UnresolvedCondition] = []
        matched_deliveries: set[str] = set()

        by_delivery: dict[str, list[OutcomeEvidence]] = defaultdict(list)
        for item in matching:
            by_delivery[item.report.delivery_id].append(item)

        for delivery_id in sorted(delivery_ids):
            reports = by_delivery.get(delivery_id, [])
            if not reports:
                continue
            valid = [
                item
                for item in reports
                if not _is_dashboard_contaminant(item.report.measurement_definition)
            ]
            excluded.extend(
                item.report.report_id
                for item in reports
                if item not in valid
            )
            replacements = [
                item
                for item in valid
                if _is_explicit_replacement(item.report.measurement_definition)
            ]
            final_unique = [
                item
                for item in valid
                if _is_final_unique(item.report.measurement_definition)
            ]
            preferred = replacements if replacements else final_unique
            if len(preferred) == 1:
                selected.append(preferred[0])
                matched_deliveries.add(delivery_id)
                excluded.extend(
                    item.report.report_id for item in valid if item is not preferred[0]
                )
                continue
            definitions = {
                item.report.measurement_definition
                for item in valid
            }
            if len(valid) == 1 or len(definitions) == 1:
                latest = max(
                    valid,
                    key=lambda item: (item.report.reported_on, item.report.report_id),
                )
                selected.append(latest)
                matched_deliveries.add(delivery_id)
                excluded.extend(
                    item.report.report_id for item in valid if item is not latest
                )
                continue
            if len(valid) > 1:
                unresolved.append(
                    UnresolvedCondition(
                        code="outcome_definitions_conflict",
                        detail=(
                            f"Delivery {delivery_id} has conflicting qualifying-outcome "
                            "definitions without a unique replacement/final record."
                        ),
                        source_ids=tuple(sorted(item.report.report_id for item in valid)),
                    )
                )

        rechecked = [
            (item, outcome_status(item.report, bundle.request.as_of))
            for item in selected
        ]
        confirmed_items = [
            item
            for item, status in rechecked
            if status is EvidenceStatus.CONFIRMED and item.report.count is not None
        ]
        pending_items = [
            item
            for item, status in rechecked
            if status is EvidenceStatus.PENDING
        ]
        unavailable_items = [
            item
            for item, status in rechecked
            if status is EvidenceStatus.UNAVAILABLE
        ]
        total = sum((Decimal(item.report.count or 0) for item in confirmed_items), _ZERO)
        reported_items = [
            item for item, _status in rechecked if item.report.count is not None
        ]
        reported_total = sum(
            (Decimal(item.report.count or 0) for item in reported_items),
            _ZERO,
        )
        missing_deliveries = delivery_ids - matched_deliveries
        partial = bool(missing_deliveries or unavailable_items or unresolved)
        if pending_items and not confirmed_items:
            status = MetricStatus.PENDING
            value: Decimal | None = reported_total if reported_items else None
        elif pending_items:
            status = MetricStatus.PENDING
            value = reported_total
        elif not selected or (not confirmed_items and (unavailable_items or partial)):
            status = MetricStatus.UNAVAILABLE
            value = None
        elif partial:
            status = MetricStatus.PARTIAL_WINDOW
            value = total
        else:
            status = MetricStatus.CONFIRMED
            value = total
        definitions = tuple(
            sorted(
                {
                    item.report.measurement_definition
                    for item in confirmed_items + pending_items
                    if item.report.measurement_definition
                }
            )
        )
        metric = Metric(
            name=bundle.request.success_event,
            value=value,
            unit="outcomes",
            status=status,
            numerator=(
                total
                if confirmed_items
                else reported_total
                if pending_items and reported_items
                else None
            ),
            definitions=definitions,
            source_ids=tuple(sorted(item.report.report_id for item in selected)),
            excluded_source_ids=tuple(sorted(set(excluded))),
            detail=(
                "Selected compatible point-in-time reports; outcome snapshots were not summed."
                if value is not None
                else "No complete, unambiguous qualifying-outcome count is available."
            ),
        )
        return metric, tuple(unresolved)

    @staticmethod
    def _secondary(
        bundle: EvidenceBundle,
        partition: EvidencePartition,
        deliveries: tuple[Delivery, ...],
    ) -> tuple[Metric, ...]:
        delivery_ids = {delivery.delivery_id for delivery in deliveries}
        reports = tuple(
            item
            for item in partition.secondary_reports
            if item.report.delivery_id in delivery_ids
            and item.report.reported_on <= bundle.request.as_of
        )
        grouped: dict[tuple[str, int], list[SecondaryEvidence]] = defaultdict(list)
        for item in reports:
            grouped[(item.report.metric, item.report.window_days)].append(item)
        result: list[Metric] = []
        for (metric_name, window_days), items in sorted(grouped.items()):
            checked = [
                (item, secondary_status(item.report, bundle.request.as_of))
                for item in items
            ]
            confirmed = [
                item
                for item, status in checked
                if status is EvidenceStatus.CONFIRMED
                and item.report.numerator is not None
                and item.report.denominator is not None
                and item.report.denominator > 0
            ]
            pending = [item for item, status in checked if status is EvidenceStatus.PENDING]
            unavailable = [
                item for item, status in checked if status is EvidenceStatus.UNAVAILABLE
            ]
            usable = [
                item
                for item, status in checked
                if status is not EvidenceStatus.UNAVAILABLE
                and item.report.numerator is not None
                and item.report.denominator is not None
                and item.report.denominator > 0
            ]
            numerator = sum((item.report.numerator or 0 for item in usable), 0)
            denominator = sum((item.report.denominator or 0 for item in usable), 0)
            missing = len(usable) < len(deliveries)
            if pending and not confirmed:
                status = MetricStatus.PENDING
                value = (
                    Decimal(numerator) / Decimal(denominator) * _ONE_HUNDRED
                    if denominator
                    else None
                )
            elif pending:
                status = MetricStatus.PENDING
                value = (
                    Decimal(numerator) / Decimal(denominator) * _ONE_HUNDRED
                    if denominator
                    else None
                )
            elif not confirmed:
                status = MetricStatus.UNAVAILABLE
                value = None
            elif missing or unavailable:
                status = MetricStatus.PARTIAL_WINDOW
                value = Decimal(numerator) / Decimal(denominator) * _ONE_HUNDRED
            else:
                status = MetricStatus.CONFIRMED
                value = Decimal(numerator) / Decimal(denominator) * _ONE_HUNDRED
            result.append(
                Metric(
                    name=metric_name,
                    value=value,
                    unit="percent",
                    status=status,
                    numerator=Decimal(numerator) if usable else None,
                    denominator=Decimal(denominator) if usable else None,
                    window_days=window_days,
                    source_ids=tuple(sorted(item.report.report_id for item in items)),
                    detail=(
                        "Pooled underlying counts for one metric and observation window."
                        if value is not None
                        else "No usable numerator and positive denominator are available."
                    ),
                )
            )
        return tuple(result)

    @staticmethod
    def _funnel(deliveries: tuple[Delivery, ...], outcomes: Metric) -> tuple[Metric, ...]:
        if not deliveries:
            return ()
        impressions = sum(delivery.impressions for delivery in deliveries)
        clicks = sum(delivery.clicks for delivery in deliveries)
        source_ids = tuple(sorted(delivery.delivery_id for delivery in deliveries))
        metrics = [
            _rate("click_through_rate", clicks, impressions, source_ids, "percent"),
            _delivery_rate(
                deliveries,
                tuple(delivery.interactions for delivery in deliveries),
                "interaction_rate",
            ),
        ]
        if any(delivery.video_starts is not None for delivery in deliveries):
            metrics.append(
                _delivery_rate(
                    deliveries,
                    tuple(delivery.video_starts for delivery in deliveries),
                    "video_start_rate",
                )
            )
        if outcomes.value is not None:
            metrics.append(
                _rate(
                    "qualifying_outcomes_per_click",
                    outcomes.value,
                    clicks,
                    tuple(sorted(set(source_ids) | set(outcomes.source_ids))),
                    "outcomes_per_click",
                    status=outcomes.status,
                )
            )
        return tuple(metrics)

    @staticmethod
    def _cost_per_outcome(spend: Metric, outcomes: Metric) -> Metric:
        if spend.value is None or outcomes.value is None:
            return Metric(
                "cost_per_outcome",
                None,
                "USD/outcome",
                _metric_status(spend.status, outcomes.status),
                numerator=spend.value,
                denominator=outcomes.value,
                source_ids=tuple(sorted(set(spend.source_ids) | set(outcomes.source_ids))),
                detail="Cost per outcome requires usable spend and outcome counts.",
            )
        if outcomes.value == 0:
            return Metric(
                "cost_per_outcome",
                None,
                "USD/outcome",
                outcomes.status,
                numerator=spend.value,
                denominator=Decimal(0),
                source_ids=tuple(sorted(set(spend.source_ids) | set(outcomes.source_ids))),
                detail="Measured zero outcomes make unit cost undefined.",
            )
        return Metric(
            "cost_per_outcome",
            spend.value / outcomes.value,
            "USD/outcome",
            outcomes.status,
            numerator=spend.value,
            denominator=outcomes.value,
            source_ids=tuple(sorted(set(spend.source_ids) | set(outcomes.source_ids))),
        )

    @staticmethod
    def _outcome_efficiency(spend: Metric, outcomes: Metric) -> Metric:
        if spend.value is None or outcomes.value is None or spend.value <= 0:
            return Metric(
                "outcome_efficiency",
                None,
                "outcomes/USD",
                _metric_status(spend.status, outcomes.status),
                numerator=outcomes.value,
                denominator=spend.value,
                source_ids=tuple(sorted(set(spend.source_ids) | set(outcomes.source_ids))),
                detail="Outcome efficiency requires positive historical spend.",
            )
        return Metric(
            "outcome_efficiency",
            outcomes.value / spend.value,
            "outcomes/USD",
            outcomes.status,
            numerator=outcomes.value,
            denominator=spend.value,
            source_ids=tuple(sorted(set(spend.source_ids) | set(outcomes.source_ids))),
        )

    @staticmethod
    def _contribution(
        bundle: EvidenceBundle,
        key: CandidateKey,
        constraints: ConstraintSpec,
    ) -> tuple[Metric, tuple[UnresolvedCondition, ...]]:
        matching = [
            item
            for item in constraints.unit_contributions
            if item.ad_id == key.ad_id
            and (item.scope_id == key.scope_id or item.scope_id is None)
        ]
        scoped = [item for item in matching if item.scope_id == key.scope_id]
        candidates = scoped or [item for item in matching if item.scope_id is None]
        source_ids = tuple(sorted({item.source_id for item in candidates}))
        if candidates:
            values = {(item.amount_usd, item.before_incentive) for item in candidates}
            if len(values) != 1:
                unresolved = UnresolvedCondition(
                    code="contribution_terms_conflict",
                    detail=f"Conflicting signed unit contributions apply to {key}.",
                    source_ids=source_ids,
                )
                return (
                    Metric(
                        "unit_contribution",
                        None,
                        "USD/outcome",
                        MetricStatus.UNAVAILABLE,
                        source_ids=source_ids,
                        detail=unresolved.detail,
                    ),
                    (unresolved,),
                )
            amount, before_incentive = next(iter(values))
            if (
                bundle.request.incentive_cost_usd is not None
                and before_incentive is None
            ):
                unresolved = UnresolvedCondition(
                    code="incentive_inclusion_ambiguous",
                    detail="It is unclear whether the per-outcome incentive is included.",
                    source_ids=source_ids,
                )
                return (
                    Metric(
                        "unit_contribution",
                        None,
                        "USD/outcome",
                        MetricStatus.UNAVAILABLE,
                        source_ids=source_ids,
                        detail=unresolved.detail,
                    ),
                    (unresolved,),
                )
            return (
                Metric(
                    "unit_contribution",
                    amount,
                    "USD/outcome",
                    MetricStatus.CONFIRMED,
                    source_ids=source_ids,
                    detail=(
                        "Signed contribution before incentive."
                        if before_incentive
                        else "Signed contribution as stated."
                    ),
                ),
                (),
            )
        if bundle.request.outcome_value_usd is not None:
            return (
                Metric(
                    "unit_contribution",
                    bundle.request.outcome_value_usd,
                    "USD/outcome",
                    MetricStatus.CONFIRMED,
                    source_ids=(bundle.request.case_id,),
                    detail="Structured request value per qualifying outcome.",
                ),
                (),
            )
        return (
            Metric(
                "unit_contribution",
                None,
                "USD/outcome",
                MetricStatus.UNAVAILABLE,
                detail="No applicable contribution term is available for this ad/scope.",
            ),
            (),
        )

    @staticmethod
    def _net_value(
        bundle: EvidenceBundle,
        spend: Metric,
        outcomes: Metric,
        contribution: Metric,
    ) -> Metric:
        source_ids = tuple(
            sorted(set(spend.source_ids) | set(outcomes.source_ids) | set(contribution.source_ids))
        )
        if spend.value is None or outcomes.value is None or contribution.value is None:
            status = _metric_status(spend.status, outcomes.status, contribution.status)
            return Metric(
                "net_value",
                None,
                "USD",
                status,
                source_ids=source_ids,
                detail="Net value requires spend, qualifying outcomes, and signed unit value.",
            )
        incentive = bundle.request.incentive_cost_usd or _ZERO
        is_request_value = (
            bundle.request.outcome_value_usd is not None
            and bundle.request.case_id in contribution.source_ids
        )
        is_before = is_request_value or "before incentive" in contribution.detail.casefold()
        unit_value = contribution.value - incentive if is_before else contribution.value
        value = unit_value * outcomes.value - spend.value
        return Metric(
            "net_value",
            value,
            "USD",
            outcomes.status,
            numerator=value,
            source_ids=source_ids,
            detail="Qualifying outcomes × net signed contribution, less media spend.",
        )


def _rate(
    name: str,
    numerator: int | Decimal,
    denominator: int,
    source_ids: tuple[str, ...],
    unit: str,
    *,
    status: MetricStatus = MetricStatus.CONFIRMED,
) -> Metric:
    if denominator <= 0:
        return Metric(
            name,
            None,
            unit,
            MetricStatus.UNAVAILABLE,
            numerator=Decimal(numerator),
            denominator=Decimal(denominator),
            source_ids=source_ids,
            detail="Rate is undefined because its denominator is zero.",
        )
    multiplier = _ONE_HUNDRED if unit == "percent" else Decimal(1)
    return Metric(
        name,
        Decimal(numerator) / Decimal(denominator) * multiplier,
        unit,
        status,
        numerator=Decimal(numerator),
        denominator=Decimal(denominator),
        source_ids=source_ids,
    )


def _delivery_rate(
    deliveries: tuple[Delivery, ...],
    values: tuple[int | None, ...],
    metric_name: str,
) -> Metric:
    measured = tuple(
        (delivery, value)
        for delivery, value in zip(deliveries, values, strict=True)
        if value is not None
    )
    if not measured:
        return Metric(
            metric_name,
            None,
            "percent",
            MetricStatus.UNAVAILABLE,
            detail="No delivery records report this funnel count.",
        )
    numerator = sum(value for _delivery, value in measured if value is not None)
    denominator = sum(delivery.impressions for delivery, _value in measured)
    status = (
        MetricStatus.PARTIAL_WINDOW
        if len(measured) != len(deliveries)
        else MetricStatus.CONFIRMED
    )
    return _rate(
        metric_name,
        numerator,
        denominator,
        tuple(sorted(delivery.delivery_id for delivery, _value in measured)),
        "percent",
        status=status,
    )


def _metric_status(*statuses: MetricStatus) -> MetricStatus:
    for status in (
        MetricStatus.PENDING,
        MetricStatus.PARTIAL_WINDOW,
        MetricStatus.UNAVAILABLE,
    ):
        if status in statuses:
            return status
    return MetricStatus.CONFIRMED


def _is_dashboard_contaminant(definition: str | None) -> bool:
    if not definition:
        return False
    text = definition.casefold()
    return (
        "dashboard" in text
        or "rolling 14-day" in text
        or "includes repeated" in text
        or "pending submission" in text
    )


def _is_explicit_replacement(definition: str | None) -> bool:
    if not definition:
        return False
    text = definition.casefold()
    return any(
        marker in text
        for marker in (
            "replacing cumulative",
            "replacement for",
            "supersedes",
            "signed return reconciliation",
        )
    )


def _is_final_unique(definition: str | None) -> bool:
    if not definition:
        return False
    text = definition.casefold()
    return "final unique" in text or "final reconciled" in text
