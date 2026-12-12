"""Construct explainable rollout candidates from client and peer evidence."""

from __future__ import annotations

from decimal import Decimal

from code.models import EvidenceBundle

from .contracts import (
    CandidateDecision,
    CandidateKey,
    MetricStatus,
    UnresolvedCondition,
)
from .constraints import ConstraintSpec, latest_ad_limits, validate_constraint_spec
from .metrics import MetricsEngine


class CandidateBuilder:
    def __init__(self, metrics: MetricsEngine | None = None) -> None:
        self.metrics = metrics or MetricsEngine()

    def build(
        self,
        bundle: EvidenceBundle,
        constraints: ConstraintSpec,
    ) -> tuple[CandidateDecision, ...]:
        structural_issues = validate_constraint_spec(bundle, constraints)
        limits = {
            CandidateKey(limit.ad_id, limit.scope_id): limit
            for limit in latest_ad_limits(bundle)
        }
        explicit_projection_keys = {
            component.key
            for group in constraints.booking_groups
            for option in group.options
            for component in option.allocation_components
            if component.projected_outcomes is not None
            and component.secondary_numerator is not None
            and component.secondary_denominator is not None
        }
        candidates: list[CandidateDecision] = []
        client_ads = tuple(ad for ad in bundle.client.ads if ad.ad_source == "campaign")
        for ad in client_ads:
            for scope in bundle.scopes:
                key = CandidateKey(ad.ad_id, scope.scope_id)
                metrics, metric_issues = self.metrics.calculate(bundle, key, constraints)
                has_explicit_projection = key in explicit_projection_keys
                limit = limits.get(key)
                max_spend = _minimum_non_null(
                    scope.max_spend_usd,
                    limit.max_spend_usd if limit is not None else None,
                )
                reasons: list[str] = []
                unresolved = list(metric_issues)
                if has_explicit_projection:
                    unresolved = [
                        UnresolvedCondition(
                            code=condition.code,
                            detail=condition.detail,
                            source_ids=condition.source_ids,
                            blocking=False,
                        )
                        for condition in unresolved
                    ]
                if scope.eligible is not True:
                    reasons.append(
                        "scope_ineligible"
                        if scope.eligible is False
                        else "scope_eligibility_unknown"
                    )
                if not has_explicit_projection and not any(
                    delivery.ad_id == ad.ad_id and delivery.scope_id == scope.scope_id
                    for delivery in bundle.client.deliveries
                ):
                    reasons.append("no_historical_delivery")
                if (
                    not has_explicit_projection
                    and (metrics.spend.value is None or metrics.spend.value <= 0)
                ):
                    reasons.append("historical_spend_unavailable")
                if (
                    not has_explicit_projection
                    and metrics.qualifying_outcomes.status is not MetricStatus.CONFIRMED
                ):
                    reasons.append(
                        f"qualifying_outcome_{metrics.qualifying_outcomes.status.value}"
                    )
                elif not has_explicit_projection and metrics.qualifying_outcomes.value is None:
                    reasons.append("qualifying_outcome_count_unavailable")
                elif (
                    not has_explicit_projection
                    and metrics.qualifying_outcomes.value is not None
                    and metrics.qualifying_outcomes.value <= 0
                ):
                    reasons.append("no_confirmed_qualifying_outcomes")
                if not has_explicit_projection and metrics.outcome_efficiency.value is None:
                    reasons.append("outcome_efficiency_unavailable")

                secondary = [
                    metric
                    for metric in metrics.secondary
                    if metric.name == bundle.request.secondary_metric
                ]
                if has_explicit_projection:
                    pass
                elif not secondary:
                    reasons.append("secondary_metric_unavailable")
                elif len(secondary) != 1:
                    unresolved.append(
                        UnresolvedCondition(
                            code="secondary_windows_conflict",
                            detail=(
                                f"{key} has multiple observation windows for "
                                f"{bundle.request.secondary_metric}; they are not pooled."
                            ),
                            source_ids=tuple(
                                source_id
                                for metric in secondary
                                for source_id in metric.source_ids
                            ),
                        )
                    )
                    reasons.append("secondary_observation_window_ambiguous")
                elif secondary[0].status is not MetricStatus.CONFIRMED or secondary[0].value is None:
                    reasons.append(f"secondary_metric_{secondary[0].status.value}")
                elif not _meets_secondary_limit(
                    secondary[0].value,
                    bundle.request.secondary_operator,
                    bundle.request.secondary_limit_pct,
                ):
                    reasons.append("secondary_limit_failed")

                if constraints.minimum_confirmed_outcomes is not None:
                    observed = metrics.qualifying_outcomes.value
                    if (
                        metrics.qualifying_outcomes.status is not MetricStatus.CONFIRMED
                        or observed is None
                        or observed < constraints.minimum_confirmed_outcomes
                    ):
                        reasons.append("minimum_confirmed_outcome_threshold_not_met")
                if limit is not None and limit.remaining_capacity == 0:
                    reasons.append("remaining_fulfillment_capacity_zero")
                if max_spend is not None and max_spend <= 0:
                    reasons.append("spending_cap_zero")
                if bundle.request.objective == "net_value" and metrics.unit_contribution.value is None:
                    reasons.append("net_value_terms_unavailable")
                blocking_conditions = tuple(
                    condition
                    for condition in constraints.unresolved_conditions
                    if condition.blocking
                )
                if blocking_conditions:
                    unresolved.extend(blocking_conditions)
                    reasons.append("blocking_question_constraint_unresolved")
                if structural_issues:
                    unresolved.extend(structural_issues)
                    reasons.append("structured_constraint_validation_failed")

                source_ids = {
                    source_id
                    for metric in (
                        metrics.spend,
                        metrics.qualifying_outcomes,
                        metrics.cost_per_outcome,
                        metrics.outcome_efficiency,
                        metrics.unit_contribution,
                        metrics.net_value,
                        *metrics.funnel,
                        *metrics.secondary,
                    )
                    for source_id in metric.source_ids
                }
                source_ids.add(ad.ad_id)
                source_ids.add(scope.scope_id)
                if limit is not None:
                    source_ids.add(limit.limit_id)
                for group in constraints.booking_groups:
                    for option in group.options:
                        for component in option.allocation_components:
                            if component.key == key:
                                source_ids.update(component.source_ids)
                candidates.append(
                    CandidateDecision(
                        key=key,
                        ad_source="campaign",
                        scope_eligibility=scope.eligible,
                        can_allocate=not reasons,
                        reasons=tuple(dict.fromkeys(reasons)),
                        unresolved_conditions=tuple(_deduplicate_unresolved(unresolved)),
                        metrics=metrics,
                        maximum_spend_usd=max_spend,
                        remaining_capacity=(
                            limit.remaining_capacity if limit is not None else None
                        ),
                        supporting_source_ids=tuple(sorted(source_ids)),
                    )
                )

        candidates.extend(self._peer_benchmarks(bundle, constraints))
        return tuple(sorted(candidates, key=lambda item: (item.ad_source != "campaign", item.key)))

    def _peer_benchmarks(
        self,
        bundle: EvidenceBundle,
        constraints: ConstraintSpec,
    ) -> tuple[CandidateDecision, ...]:
        scope_by_id = {scope.scope_id: scope for scope in bundle.peers.scopes}
        actual_pairs = sorted(
            {
                CandidateKey(delivery.ad_id, delivery.scope_id)
                for delivery in bundle.peers.deliveries
                if delivery.scope_id in scope_by_id
            }
        )
        results: list[CandidateDecision] = []
        for key in actual_pairs:
            metrics, issues = self.metrics.calculate(bundle, key, constraints, peers=True)
            scope = scope_by_id[key.scope_id]
            source_ids = {
                source_id
                for metric in (
                    metrics.spend,
                    metrics.qualifying_outcomes,
                    metrics.unit_contribution,
                    metrics.net_value,
                    *metrics.funnel,
                    *metrics.secondary,
                )
                for source_id in metric.source_ids
            }
            source_ids.update((key.ad_id, key.scope_id))
            results.append(
                CandidateDecision(
                    key=key,
                    ad_source="peer",
                    scope_eligibility=scope.eligible,
                    can_allocate=False,
                    reasons=("peer_benchmark_only",),
                    unresolved_conditions=issues,
                    metrics=metrics,
                    maximum_spend_usd=None,
                    remaining_capacity=None,
                    supporting_source_ids=tuple(sorted(source_ids)),
                )
            )
        return tuple(results)


def _minimum_non_null(*values: Decimal | None) -> Decimal | None:
    present = [value for value in values if value is not None]
    return min(present) if present else None


def _meets_secondary_limit(value: Decimal, operator: str, limit: Decimal) -> bool:
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    return False


def _deduplicate_unresolved(
    conditions: list[UnresolvedCondition],
) -> tuple[UnresolvedCondition, ...]:
    unique: dict[tuple[str, str, tuple[str, ...]], UnresolvedCondition] = {}
    for condition in conditions:
        unique[(condition.code, condition.detail, condition.source_ids)] = condition
    return tuple(unique.values())
