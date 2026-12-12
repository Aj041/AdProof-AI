"""Deterministic, explicitly hypothetical allocation sensitivity scenarios."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

from .allocator import BudgetAllocator
from .constraints import ConstraintSpec
from .contracts import (
    CandidateKey,
    DecisionPlan,
    MetricStatus,
    UnresolvedCondition,
)
from code.models import EvidenceBundle


@dataclass(frozen=True, slots=True)
class ReversalAllocation:
    ad_variant_id: str
    scope_id: str
    allocation_usd: Decimal


@dataclass(frozen=True, slots=True)
class ReversalFinding:
    scenario: str
    assumption: str
    decision_changed: bool | None
    before: tuple[ReversalAllocation, ...]
    after: tuple[ReversalAllocation, ...]
    source_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReversalAnalysis:
    findings: tuple[ReversalFinding, ...]
    unresolved_conditions: tuple[UnresolvedCondition, ...]


_COUNTERFACTUAL = re.compile(
    r"\b(if|what if|scenario|sensitivity|break[- ]even|how many|would)\b",
    re.IGNORECASE,
)


class DecisionReversalEngine:
    """Re-run the deterministic optimizer with one isolated counterfactual change."""

    def analyze(
        self,
        bundle: EvidenceBundle,
        constraints: ConstraintSpec,
        plan: DecisionPlan,
    ) -> ReversalAnalysis:
        question = bundle.request.question
        if not _COUNTERFACTUAL.search(question):
            return ReversalAnalysis((), ())
        requested = _requested_categories(question)
        if not requested:
            return ReversalAnalysis((), ())

        findings: list[ReversalFinding] = []
        unresolved: list[UnresolvedCondition] = []
        for category in requested:
            if category == "pending_outcomes":
                self._pending_outcomes(
                    bundle, constraints, plan, findings, unresolved
                )
            elif category == "secondary_thresholds":
                self._secondary_thresholds(
                    bundle, constraints, plan, findings, unresolved
                )
            elif category == "spending_caps":
                self._spending_caps(
                    bundle, constraints, plan, findings, unresolved
                )
            elif category == "fulfillment_capacity":
                self._fulfillment_capacity(
                    bundle, constraints, plan, findings, unresolved
                )
        return ReversalAnalysis(tuple(findings), tuple(unresolved))

    def _pending_outcomes(
        self,
        bundle: EvidenceBundle,
        constraints: ConstraintSpec,
        plan: DecisionPlan,
        findings: list[ReversalFinding],
        unresolved: list[UnresolvedCondition],
    ) -> None:
        pending = [
            candidate
            for candidate in plan.candidates
            if candidate.ad_source == "campaign"
            and candidate.metrics.qualifying_outcomes.status is MetricStatus.PENDING
            and candidate.metrics.qualifying_outcomes.value is not None
        ]
        if not pending:
            unresolved.append(
                _unresolved(
                    bundle,
                    "reversal_pending_outcomes_unavailable",
                    "The request asks about pending outcomes, but no cutoff-visible pending count is available.",
                )
            )
            return

        candidates = list(plan.candidates)
        pending_keys = {candidate.key for candidate in pending}
        for candidate in pending:
            outcomes = candidate.metrics.qualifying_outcomes
            count = outcomes.value
            if count is None:
                continue
            confirmed = replace(outcomes, status=MetricStatus.CONFIRMED)
            metrics = candidate.metrics
            spend = metrics.spend.value
            efficiency_value = (
                count / spend if spend is not None and spend > 0 else None
            )
            efficiency = replace(
                metrics.outcome_efficiency,
                value=efficiency_value,
                numerator=count,
                denominator=spend,
                status=MetricStatus.CONFIRMED,
            )
            cost = replace(
                metrics.cost_per_outcome,
                value=spend / count
                if spend is not None and spend > 0 and count > 0
                else None,
                numerator=spend,
                denominator=count,
                status=MetricStatus.CONFIRMED,
            )
            primary = metrics.primary
            if primary.name == outcomes.name:
                primary = confirmed
            elif primary.name == metrics.cost_per_outcome.name:
                primary = cost
            else:
                primary = replace(primary, status=MetricStatus.CONFIRMED)
            metrics = replace(
                metrics,
                primary=primary,
                qualifying_outcomes=confirmed,
                cost_per_outcome=cost,
                outcome_efficiency=efficiency,
                net_value=replace(
                    metrics.net_value,
                    status=MetricStatus.CONFIRMED,
                ),
            )
            reasons = [
                reason
                for reason in candidate.reasons
                if reason
                not in {
                    "qualifying_outcome_pending",
                    "qualifying_outcome_partial_window",
                    "qualifying_outcome_unavailable",
                    "qualifying_outcome_count_unavailable",
                    "no_confirmed_qualifying_outcomes",
                }
            ]
            if (
                constraints.minimum_confirmed_outcomes is not None
                and count < constraints.minimum_confirmed_outcomes
            ):
                if "minimum_confirmed_outcome_threshold_not_met" not in reasons:
                    reasons.append("minimum_confirmed_outcome_threshold_not_met")
            else:
                reasons = [
                    reason
                    for reason in reasons
                    if reason != "minimum_confirmed_outcome_threshold_not_met"
                ]
            candidates = [
                replace(
                    item,
                    metrics=metrics,
                    reasons=tuple(reasons),
                    can_allocate=not reasons,
                )
                if item.key == candidate.key
                else item
                for item in candidates
            ]

        scenario_plan = BudgetAllocator().allocate(
            bundle,
            constraints,
            tuple(candidates),
        )
        findings.append(
            _finding(
                "pending_outcomes_confirmed",
                "All currently reported pending qualifying outcomes are hypothetically confirmed; no other evidence, eligibility, or limits change.",
                plan,
                scenario_plan,
                tuple(
                    source_id
                    for candidate in pending
                    if candidate.key in pending_keys
                    for source_id in candidate.metrics.qualifying_outcomes.source_ids
                ),
            )
        )

    def _secondary_thresholds(
        self,
        bundle: EvidenceBundle,
        constraints: ConstraintSpec,
        plan: DecisionPlan,
        findings: list[ReversalFinding],
        unresolved: list[UnresolvedCondition],
    ) -> None:
        allocations = _allocation_map(plan)
        funded = [
            candidate
            for candidate in plan.candidates
            if candidate.key in allocations and candidate.ad_source == "campaign"
        ]
        if not funded:
            unresolved.append(
                _unresolved(
                    bundle,
                    "reversal_secondary_threshold_unavailable",
                    "No funded candidate has a secondary threshold to vary.",
                )
            )
            return

        for candidate in funded:
            matching = [
                metric
                for metric in candidate.metrics.secondary
                if metric.name == bundle.request.secondary_metric
            ]
            if len(matching) != 1:
                unresolved.append(
                    _unresolved(
                        bundle,
                        "reversal_secondary_metric_unavailable",
                        f"One unambiguous {bundle.request.secondary_metric} metric is not available for {candidate.key}.",
                        candidate.supporting_source_ids,
                    )
                )
                continue
            metric = matching[0]
            numerator, denominator = metric.numerator, metric.denominator
            if (
                metric.status is not MetricStatus.CONFIRMED
                or numerator is None
                or denominator is None
                or denominator <= 0
            ):
                unresolved.append(
                    _unresolved(
                        bundle,
                        "reversal_secondary_counts_unavailable",
                        f"Confirmed numerator and denominator counts are unavailable for {candidate.key}.",
                        metric.source_ids,
                    )
                )
                continue

            threshold_count = (
                bundle.request.secondary_limit_pct * denominator / Decimal(100)
            )
            if bundle.request.secondary_operator == "<=":
                events = max(
                    Decimal(0),
                    (threshold_count - numerator).to_integral_value(rounding=ROUND_FLOOR)
                    + 1,
                )
                changed_numerator = numerator + events
            else:
                events = max(
                    Decimal(0),
                    (numerator - threshold_count).to_integral_value(rounding=ROUND_FLOOR)
                    + 1,
                )
                changed_numerator = numerator - events
            changed_metric = replace(
                metric,
                numerator=changed_numerator,
                value=changed_numerator / denominator * Decimal(100),
            )
            changed_secondary = tuple(
                changed_metric if item is metric else item
                for item in candidate.metrics.secondary
            )
            changed_candidate = replace(
                candidate,
                can_allocate=False,
                reasons=tuple(
                    dict.fromkeys(candidate.reasons + ("secondary_limit_failed",))
                ),
                metrics=replace(candidate.metrics, secondary=changed_secondary),
            )
            candidates = tuple(
                changed_candidate if item.key == candidate.key else item
                for item in plan.candidates
            )
            scenario_plan = BudgetAllocator().allocate(
                bundle,
                constraints,
                candidates,
            )
            findings.append(
                _finding(
                    "secondary_threshold_breached",
                    f"{events} additional adverse event(s) hypothetically affect the numerator while the denominator stays fixed, enough to breach {bundle.request.secondary_metric} {bundle.request.secondary_operator} {bundle.request.secondary_limit_pct}%.",
                    plan,
                    scenario_plan,
                    metric.source_ids,
                )
            )

    def _spending_caps(
        self,
        bundle: EvidenceBundle,
        constraints: ConstraintSpec,
        plan: DecisionPlan,
        findings: list[ReversalFinding],
        unresolved: list[UnresolvedCondition],
    ) -> None:
        allocations = _allocation_map(plan)
        candidates = {
            candidate.key: candidate
            for candidate in plan.candidates
            if candidate.ad_source == "campaign"
        }
        found = False
        for key, amount in allocations.items():
            candidate = candidates.get(key)
            if candidate is None or candidate.maximum_spend_usd is None:
                continue
            found = True
            new_cap = max(Decimal(0), amount - Decimal("0.01"))
            adjusted = replace(candidate, maximum_spend_usd=new_cap)
            scenario_candidates = tuple(
                adjusted if item.key == key else item for item in plan.candidates
            )
            scenario_plan = BudgetAllocator().allocate(
                bundle,
                constraints,
                scenario_candidates,
            )
            findings.append(
                _finding(
                    "candidate_spending_cap_reduced",
                    f"The {key} cap is hypothetically reduced to ${new_cap:.2f}, one cent below its current allocation; all other constraints remain fixed.",
                    plan,
                    scenario_plan,
                    candidate.supporting_source_ids,
                )
            )

        for cap in constraints.shared_spend_caps:
            use = sum(
                (
                    amount
                    for key, amount in allocations.items()
                    if key.ad_id in cap.ad_ids
                ),
                Decimal(0),
            )
            if use <= 0:
                continue
            found = True
            lowered = replace(cap, amount_usd=max(Decimal(0), use - Decimal("0.01")))
            adjusted_constraints = replace(
                constraints,
                shared_spend_caps=tuple(
                    lowered if item is cap else item
                    for item in constraints.shared_spend_caps
                ),
            )
            scenario_plan = BudgetAllocator().allocate(
                bundle,
                adjusted_constraints,
                plan.candidates,
            )
            findings.append(
                _finding(
                    "shared_spending_cap_reduced",
                    f"The shared cap on {', '.join(cap.ad_ids)} is hypothetically reduced to ${lowered.amount_usd:.2f}, one cent below current use.",
                    plan,
                    scenario_plan,
                    (cap.source_id,),
                )
            )
        if not found:
            unresolved.append(
                _unresolved(
                    bundle,
                    "reversal_spending_caps_unavailable",
                    "The request asks about spending caps, but no applicable cap constrains a funded candidate.",
                )
            )

    def _fulfillment_capacity(
        self,
        bundle: EvidenceBundle,
        constraints: ConstraintSpec,
        plan: DecisionPlan,
        findings: list[ReversalFinding],
        unresolved: list[UnresolvedCondition],
    ) -> None:
        allocations = _allocation_map(plan)
        candidates = {
            candidate.key: candidate
            for candidate in plan.candidates
            if candidate.ad_source == "campaign"
        }
        found = False
        for key in allocations:
            candidate = candidates.get(key)
            allocation = next(
                item
                for item in plan.allocations
                if item.ad_id == key.ad_id and item.scope_id == key.scope_id
            )
            if (
                candidate is None
                or candidate.remaining_capacity is None
                or allocation.projected_outcomes is None
            ):
                continue
            found = True
            required_capacity = int(
                allocation.projected_outcomes.to_integral_value(
                    rounding=ROUND_CEILING
                )
            )
            new_capacity = max(0, required_capacity - 1)
            adjusted = replace(candidate, remaining_capacity=new_capacity)
            scenario_candidates = tuple(
                adjusted if item.key == key else item for item in plan.candidates
            )
            scenario_plan = BudgetAllocator().allocate(
                bundle,
                constraints,
                scenario_candidates,
            )
            findings.append(
                _finding(
                    "fulfillment_capacity_reduced",
                    f"Capacity for {key} is hypothetically reduced to {new_capacity}, below the {required_capacity} outcome units needed for its current projection.",
                    plan,
                    scenario_plan,
                    candidate.supporting_source_ids,
                )
            )
        if not found:
            unresolved.append(
                _unresolved(
                    bundle,
                    "reversal_fulfillment_capacity_unavailable",
                    "The request asks about fulfillment capacity, but no funded candidate has a known capacity limit and projection.",
                )
            )


def _requested_categories(question: str) -> tuple[str, ...]:
    text = question.casefold()
    markers = {
        "pending_outcomes": ("pending outcome", "pending result", "settle"),
        "secondary_thresholds": (
            "secondary",
            "threshold",
            "return",
            "failure",
            "failures",
        ),
        "spending_caps": ("spending cap", "spend cap", "budget cap"),
        "fulfillment_capacity": ("capacity", "fulfillment"),
    }
    matches = [
        (position, category)
        for category, terms in markers.items()
        if (position := min((text.find(term) for term in terms if term in text), default=-1)) >= 0
    ]
    return tuple(item[1] for item in sorted(matches))


def _allocation_map(plan: DecisionPlan) -> dict[CandidateKey, Decimal]:
    return {
        CandidateKey(item.ad_id, item.scope_id): item.allocation_usd
        for item in plan.allocations
    }


def _finding(
    scenario: str,
    assumption: str,
    before: DecisionPlan,
    after: DecisionPlan,
    source_ids: tuple[str, ...],
) -> ReversalFinding:
    before_map = _allocation_map(before)
    after_map = _allocation_map(after)

    def rows(values: dict[CandidateKey, Decimal]) -> tuple[ReversalAllocation, ...]:
        return tuple(
            ReversalAllocation(key.ad_id, key.scope_id, amount)
            for key, amount in sorted(values.items())
        )

    return ReversalFinding(
        scenario,
        assumption,
        before_map != after_map,
        rows(before_map),
        rows(after_map),
        tuple(sorted(set(source_ids))),
    )


def _unresolved(
    bundle: EvidenceBundle,
    code: str,
    detail: str,
    source_ids: tuple[str, ...] = (),
) -> UnresolvedCondition:
    return UnresolvedCondition(
        code,
        detail,
        tuple(sorted(set(source_ids) | {bundle.request.case_id})),
        blocking=False,
    )
