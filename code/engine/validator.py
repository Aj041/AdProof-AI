"""Independent verification of deterministic allocation plans."""

from __future__ import annotations

from decimal import Decimal, ROUND_DOWN

from code.models import EvidenceBundle

from .contracts import (
    CandidateDecision,
    CandidateKey,
    DecisionPlan,
    Metric,
    MetricStatus,
    PlanAllocation,
    ValidationResult,
    ValidationViolation,
)
from .constraints import (
    BookingComponent,
    BookingOption,
    ConstraintSpec,
    latest_ad_limits,
    validate_constraint_spec,
)
from .metrics import MetricsEngine


class PlanValidator:
    def validate(
        self,
        bundle: EvidenceBundle,
        constraints: ConstraintSpec,
        plan: DecisionPlan,
    ) -> ValidationResult:
        violations: list[ValidationViolation] = []
        if plan.case_id != bundle.request.case_id:
            violations.append(
                _violation(
                    "case_identity_mismatch",
                    f"Plan case {plan.case_id} does not match request {bundle.request.case_id}.",
                    (bundle.request.case_id,),
                )
            )
        if plan.objective != bundle.request.objective:
            violations.append(
                _violation(
                    "objective_mismatch",
                    "Plan objective does not match the request.",
                    (bundle.request.case_id,),
                )
            )
        if plan.budget_usd != bundle.request.budget_usd.quantize(Decimal("0.01")):
            violations.append(
                _violation(
                    "budget_mismatch",
                    "Plan budget does not match the request budget.",
                    (bundle.request.case_id,),
                )
            )
        if any(condition.blocking for condition in plan.unresolved_conditions) and plan.allocations:
            violations.append(
                _violation(
                    "unresolved_condition_with_spend",
                    "Allocations are not allowed while a blocking condition is unresolved.",
                    tuple(
                        source_id
                        for item in plan.unresolved_conditions
                        if item.blocking
                        for source_id in item.source_ids
                    ),
                )
            )
        for issue in validate_constraint_spec(bundle, constraints):
            if plan.allocations:
                violations.append(
                    _violation(
                        "invalid_structured_constraint",
                        issue.detail,
                        issue.source_ids,
                    )
                )

        candidates: dict[CandidateKey, CandidateDecision] = {
            candidate.key: candidate
            for candidate in plan.candidates
            if candidate.ad_source == "campaign"
        }
        client_ads = {
            ad.ad_id: ad
            for ad in bundle.client.ads
            if ad.ad_source == "campaign"
        }
        case_scopes = {
            scope.scope_id: scope
            for scope in bundle.scopes
            if scope.case_id == bundle.request.case_id
        }
        limits = {
            CandidateKey(limit.ad_id, limit.scope_id): limit
            for limit in latest_ad_limits(bundle)
        }
        booking_components = {
            (option.option_id, component.key): (option, component)
            for group in constraints.booking_groups
            for option in group.options
            for component in option.allocation_components
        }
        metric_engine = MetricsEngine()
        evidence_ids = _evidence_ids(bundle)
        allocations_by_key: dict[CandidateKey, PlanAllocation] = {}
        for allocation in plan.allocations:
            key = CandidateKey(allocation.ad_id, allocation.scope_id)
            booking_entry = (
                booking_components.get((allocation.booking_option_id, key))
                if allocation.booking_option_id is not None
                else None
            )
            if allocation.booking_option_id is not None and booking_entry is None:
                violations.append(
                    _violation(
                        "booking_component_unknown",
                        f"Allocation for {key} does not match a component of booking "
                        f"{allocation.booking_option_id}.",
                        allocation.source_ids,
                    )
                )
            if key in allocations_by_key:
                violations.append(
                    _violation(
                        "duplicate_allocation",
                        f"Plan has more than one allocation record for {key}.",
                        allocation.source_ids,
                    )
                )
            allocations_by_key[key] = allocation
            if allocation.allocation_usd < 0:
                violations.append(
                    _violation(
                        "negative_allocation",
                        f"Allocation for {key} is negative.",
                        allocation.source_ids,
                    )
                )
            if allocation.allocation_usd != allocation.allocation_usd.quantize(Decimal("0.01")):
                violations.append(
                    _violation(
                        "currency_precision_invalid",
                        f"Allocation for {key} is not reconciled to cents.",
                        allocation.source_ids,
                    )
                )
            ad = client_ads.get(allocation.ad_id)
            scope = case_scopes.get(allocation.scope_id)
            candidate = candidates.get(key)
            if ad is None or ad.campaign_id != bundle.request.campaign_id:
                violations.append(
                    _violation(
                        "ad_not_client_owned",
                        f"Ad {allocation.ad_id} is not a client ad for this campaign.",
                        (allocation.ad_id,),
                    )
                )
            if scope is None:
                violations.append(
                    _violation(
                        "scope_not_in_case",
                        f"Scope {allocation.scope_id} does not belong to this request.",
                        (allocation.scope_id,),
                    )
                )
            elif scope.eligible is not True:
                violations.append(
                    _violation(
                        "scope_not_eligible",
                        f"Scope {allocation.scope_id} is not explicitly eligible.",
                        (allocation.scope_id,),
                    )
                )
            if candidate is None:
                violations.append(
                    _violation(
                        "candidate_missing",
                        f"No client candidate evidence exists for {key}.",
                        (allocation.ad_id, allocation.scope_id),
                    )
                )
                continue
            if candidate.scope_eligibility is not True:
                violations.append(
                    _violation(
                        "candidate_scope_not_eligible",
                        f"Candidate {key} is not explicitly eligible.",
                        (key.scope_id,),
                    )
                )
            recomputed, recompute_issues = metric_engine.calculate(bundle, key, constraints)
            if recomputed != candidate.metrics:
                violations.append(
                    _violation(
                        "metric_reconstruction_mismatch",
                        f"Candidate {key} metrics do not match recomputed source evidence.",
                        tuple(
                            sorted(
                                set(candidate.metrics.qualifying_outcomes.source_ids)
                                | set(recomputed.qualifying_outcomes.source_ids)
                            )
                        ),
                    )
                )
            is_explicit_booking = (
                booking_entry is not None
                and booking_entry[1].projected_outcomes is not None
                and booking_entry[1].secondary_numerator is not None
                and booking_entry[1].secondary_denominator is not None
            )
            if (
                (recompute_issues and not is_explicit_booking)
                or (
                    any(condition.blocking for condition in candidate.unresolved_conditions)
                    and not is_explicit_booking
                )
            ):
                violations.append(
                    _violation(
                        "candidate_unresolved",
                        f"Candidate {key} has unresolved evidence or rules.",
                        tuple(
                            sorted(
                                {
                                    source_id
                                    for condition in (
                                        tuple(recompute_issues)
                                        + candidate.unresolved_conditions
                                    )
                                    if condition.blocking
                                    for source_id in condition.source_ids
                                }
                            )
                        ),
                    )
                )
            if not is_explicit_booking:
                self._validate_candidate_metrics(
                    bundle,
                    candidate,
                    allocation.source_ids,
                    evidence_ids,
                    violations,
                    check_secondary_limit=not constraints.aggregate_secondary,
                )
            else:
                self._validate_booking_projection(
                    bundle,
                    allocation,
                    booking_entry[0],
                    booking_entry[1],
                    evidence_ids,
                    violations,
                )
            limit = limits.get(key)
            scope_cap = scope.max_spend_usd if scope is not None else None
            limit_cap = limit.max_spend_usd if limit is not None else None
            possible_caps = [
                value for value in (scope_cap, limit_cap) if value is not None
            ]
            max_spend = min(possible_caps) if possible_caps else None
            if max_spend is not None and allocation.allocation_usd > max_spend:
                violations.append(
                    _violation(
                        "ad_scope_spend_cap_exceeded",
                        f"Allocation for {key} exceeds its applicable ad/scope cap.",
                        (limit.limit_id,) if limit else (scope.scope_id if scope else "",),
                    )
                )
            if allocation.status is not MetricStatus.PROJECTED:
                violations.append(
                    _violation(
                        "allocation_status_invalid",
                        f"Allocation for {key} must carry projected status.",
                        allocation.source_ids,
                    )
                )
            if allocation.projected_outcomes is None or allocation.projected_outcomes < 0:
                violations.append(
                    _violation(
                        "projected_outcome_missing",
                        f"Allocation for {key} has no supported nonnegative forecast.",
                        allocation.source_ids,
                    )
                )
            elif not is_explicit_booking:
                efficiency = candidate.metrics.outcome_efficiency.value
                expected_outcomes = (
                    efficiency * allocation.allocation_usd
                    if efficiency is not None
                    else None
                )
                if (
                    booking_entry is not None
                    and booking_entry[0].round_down_outcomes
                    and expected_outcomes is not None
                ):
                    expected_outcomes = expected_outcomes.to_integral_value(
                        rounding=ROUND_DOWN
                    )
                if expected_outcomes is None or allocation.projected_outcomes != expected_outcomes:
                    violations.append(
                        _violation(
                            "projected_outcome_calculation_mismatch",
                            f"Allocation for {key} does not match supported outcome efficiency.",
                            candidate.metrics.outcome_efficiency.source_ids,
                        )
                    )
            if (
                limit is not None
                and limit.remaining_capacity is not None
                and allocation.projected_outcomes is not None
                and allocation.projected_outcomes > limit.remaining_capacity
            ):
                violations.append(
                    _violation(
                        "remaining_capacity_exceeded",
                        f"Allocation for {key} exceeds remaining fulfillment capacity.",
                        (limit.limit_id,),
                    )
                )
            if bundle.request.objective == "net_value":
                self._validate_net_value(candidate, allocation, bundle, violations)

        spent = sum((item.allocation_usd for item in plan.allocations), Decimal(0))
        request_budget = bundle.request.budget_usd.quantize(Decimal("0.01"))
        if spent > request_budget:
            violations.append(
                _violation(
                    "request_budget_exceeded",
                    "Total rollout allocations exceed the request budget.",
                    (bundle.request.case_id,),
                )
            )
        expected_unallocated = request_budget - spent
        if plan.unallocated_budget_usd != expected_unallocated:
            violations.append(
                _violation(
                    "budget_reconciliation_failed",
                    "Unallocated budget does not equal request budget minus rollout allocations.",
                    (bundle.request.case_id,),
                )
            )
        for scope in bundle.scopes:
            if scope.max_spend_usd is None:
                continue
            scope_spend = sum(
                (
                    item.allocation_usd
                    for item in plan.allocations
                    if item.scope_id == scope.scope_id
                ),
                Decimal(0),
            )
            if scope_spend > scope.max_spend_usd:
                violations.append(
                    _violation(
                        "scope_spend_cap_exceeded",
                        f"Scope {scope.scope_id} exceeds its total spend cap.",
                        (scope.scope_id,),
                    )
                )
        if constraints.minimum_confirmed_outcomes is not None:
            for allocation in plan.allocations:
                key = CandidateKey(allocation.ad_id, allocation.scope_id)
                candidate = candidates.get(key)
                if (
                    candidate is None
                    or candidate.metrics.qualifying_outcomes.status is not MetricStatus.CONFIRMED
                    or candidate.metrics.qualifying_outcomes.value is None
                    or candidate.metrics.qualifying_outcomes.value
                    < constraints.minimum_confirmed_outcomes
                ):
                    violations.append(
                        _violation(
                            "minimum_confirmed_outcomes_not_met",
                            f"Candidate {key} does not meet the minimum confirmed-outcome threshold.",
                            candidate.metrics.qualifying_outcomes.source_ids
                            if candidate is not None
                            else (bundle.request.case_id,),
                        )
                    )
        for cap in constraints.shared_spend_caps:
            shared_spend = sum(
                (
                    item.allocation_usd
                    for item in plan.allocations
                    if item.ad_id in cap.ad_ids
                ),
                Decimal(0),
            )
            if shared_spend > cap.amount_usd:
                violations.append(
                    _violation(
                        "shared_spend_cap_exceeded",
                        f"Ad set {cap.ad_ids} exceeds its shared spend cap.",
                        (cap.source_id,),
                    )
                )
            if cap.effective_on > bundle.request.as_of:
                violations.append(
                    _violation(
                        "shared_cap_outside_cutoff",
                        "Shared cap is not effective at the request cutoff.",
                        (cap.source_id,),
                    )
                )
        self._validate_minimums(plan, constraints, violations)
        self._validate_bookings(plan, constraints, allocations_by_key, violations)
        self._validate_secondary_constraints(
            bundle,
            constraints,
            plan.allocations,
            candidates,
            violations,
        )
        self._validate_secondary_operator(bundle, violations)

        return ValidationResult(
            valid=not violations,
            violations=tuple(violations),
        )

    @staticmethod
    def _validate_candidate_metrics(
        bundle: EvidenceBundle,
        candidate: CandidateDecision,
        allocation_source_ids: tuple[str, ...],
        evidence_ids: set[str],
        violations: list[ValidationViolation],
        *,
        check_secondary_limit: bool = True,
    ) -> None:
        metrics = candidate.metrics
        outcome = metrics.qualifying_outcomes
        if outcome.status is not MetricStatus.CONFIRMED or outcome.value is None or outcome.value <= 0:
            violations.append(
                _violation(
                    "qualifying_outcome_not_confirmed",
                    f"Candidate {candidate.key} lacks confirmed positive qualifying outcomes.",
                    outcome.source_ids,
                )
            )
        requested_secondary = [
            item
            for item in metrics.secondary
            if item.name == bundle.request.secondary_metric
        ]
        if len(requested_secondary) != 1:
            violations.append(
                _violation(
                    "secondary_metric_ambiguous",
                    f"Candidate {candidate.key} lacks one compatible secondary metric.",
                    tuple(source_id for item in requested_secondary for source_id in item.source_ids),
                )
            )
        elif (
            requested_secondary[0].status is not MetricStatus.CONFIRMED
            or requested_secondary[0].value is None
        ):
            violations.append(
                _violation(
                    "secondary_metric_not_confirmed",
                    f"Candidate {candidate.key} secondary metric is not confirmed.",
                    requested_secondary[0].source_ids,
                )
            )
        elif check_secondary_limit and not _secondary_passes(
            requested_secondary[0].value,
            bundle.request.secondary_operator,
            bundle.request.secondary_limit_pct,
        ):
            violations.append(
                _violation(
                    "secondary_limit_failed",
                    f"Candidate {candidate.key} violates the request secondary limit.",
                    requested_secondary[0].source_ids,
                )
            )
        required_sources = set(outcome.source_ids)
        required_sources.update(metrics.spend.source_ids)
        if requested_secondary:
            required_sources.update(requested_secondary[0].source_ids)
        if not required_sources.issubset(set(allocation_source_ids)):
            violations.append(
                _violation(
                    "allocation_provenance_incomplete",
                    f"Allocation for {candidate.key} omits supporting metric source IDs.",
                    tuple(sorted(required_sources - set(allocation_source_ids))),
                )
            )
        unknown_sources = set(allocation_source_ids) - evidence_ids
        if unknown_sources:
            violations.append(
                _violation(
                    "allocation_source_unknown",
                    f"Allocation for {candidate.key} cites unknown evidence IDs.",
                    tuple(sorted(unknown_sources)),
                )
            )
        for source_id in outcome.source_ids:
            report = next(
                (
                    item.report
                    for item in bundle.client.outcomes
                    if item.report.report_id == source_id
                ),
                None,
            )
            if report is None or report.reported_on > bundle.request.as_of:
                violations.append(
                    _violation(
                        "outcome_evidence_after_cutoff",
                        f"Outcome source {source_id} is not available by the cutoff.",
                        (source_id,),
                    )
                )
            elif report.settles_on is not None and report.settles_on > bundle.request.as_of:
                violations.append(
                    _violation(
                        "outcome_not_settled",
                        f"Outcome source {source_id} is unsettled at the cutoff.",
                        (source_id,),
                    )
                )
        for item in requested_secondary:
            for source_id in item.source_ids:
                report = next(
                    (
                        evidence.report
                        for evidence in bundle.client.secondary_reports
                        if evidence.report.report_id == source_id
                    ),
                    None,
                )
                if (
                    report is None
                    or report.reported_on > bundle.request.as_of
                    or (
                        report.settles_on is not None
                        and report.settles_on > bundle.request.as_of
                    )
                ):
                    violations.append(
                        _violation(
                            "secondary_evidence_after_cutoff",
                            f"Secondary source {source_id} is not settled and available by cutoff.",
                            (source_id,),
                        )
                    )

    @staticmethod
    def _validate_net_value(
        candidate: CandidateDecision,
        allocation: PlanAllocation,
        bundle: EvidenceBundle,
        violations: list[ValidationViolation],
    ) -> None:
        contribution = candidate.metrics.unit_contribution.value
        outcomes = allocation.projected_outcomes
        if contribution is None or outcomes is None:
            violations.append(
                _violation(
                    "net_value_unavailable",
                    f"Candidate {candidate.key} has no calculable signed net value.",
                    candidate.metrics.unit_contribution.source_ids,
                )
            )
            return
        incentive = bundle.request.incentive_cost_usd or Decimal(0)
        before = (
            "before incentive"
            in candidate.metrics.unit_contribution.detail.casefold()
            or (
                bundle.request.outcome_value_usd is not None
                and bundle.request.case_id
                in candidate.metrics.unit_contribution.source_ids
            )
        )
        net = (contribution - incentive if before else contribution) * outcomes
        net -= allocation.allocation_usd
        if net <= 0:
            violations.append(
                _violation(
                    "nonpositive_net_value",
                    f"Candidate {candidate.key} does not have positive projected net value.",
                    tuple(
                        sorted(
                            set(candidate.metrics.unit_contribution.source_ids)
                            | set(candidate.metrics.qualifying_outcomes.source_ids)
                        )
                    ),
                )
            )

    @staticmethod
    def _validate_minimums(
        plan: DecisionPlan,
        constraints: ConstraintSpec,
        violations: list[ValidationViolation],
    ) -> None:
        allocations = {
            CandidateKey(item.ad_id, item.scope_id): item
            for item in plan.allocations
        }
        for minimum in constraints.minimum_allocations:
            allocation = allocations.get(minimum.key)
            if allocation is not None and allocation.allocation_usd < minimum.amount_usd:
                violations.append(
                    _violation(
                        "minimum_allocation_not_met",
                        f"Candidate {minimum.key} is below its required minimum allocation.",
                        (minimum.source_id,),
                    )
                )

    @staticmethod
    def _validate_bookings(
        plan: DecisionPlan,
        constraints: ConstraintSpec,
        allocations: dict[CandidateKey, PlanAllocation],
        violations: list[ValidationViolation],
    ) -> None:
        for group in constraints.booking_groups:
            options = {option.option_id: option for option in group.options}
            selected_ids = {
                allocation.booking_option_id
                for allocation in allocations.values()
                if allocation.booking_option_id in options
            }
            for option_id in selected_ids:
                option = options[option_id]
                components = {
                    component.key: component
                    for component in option.allocation_components
                }
                for component in option.allocation_components:
                    allocation = allocations.get(component.key)
                    if (
                        allocation is None
                        or allocation.booking_option_id != option.option_id
                        or allocation.allocation_usd != component.amount_usd
                    ):
                        violations.append(
                            _violation(
                                "booking_amount_not_exact",
                                f"Booking {option.option_id} is not funded as one complete block.",
                                option.source_ids + component.source_ids,
                            )
                        )
                for key, allocation in allocations.items():
                    if allocation.booking_option_id != option.option_id:
                        continue
                    if key not in components:
                        violations.append(
                            _violation(
                                "booking_component_unexpected",
                                f"Booking {option.option_id} contains an unlisted allocation component.",
                                allocation.source_ids,
                            )
                        )
            selected_options = tuple(
                option for option in group.options if option.option_id in selected_ids
            )
            if len(selected_ids) > group.max_selected or _has_booking_conflict(
                selected_options,
                group.conflicts,
            ):
                violations.append(
                    _violation(
                        "exclusive_booking_limit_exceeded",
                        f"Booking group {group.group_id} violates its selection or conflict rules.",
                        tuple(
                            source_id
                            for option in selected_options
                            for source_id in option.source_ids
                        ),
                    )
                )
        if constraints.fixed_booking_required:
            valid_components = {
                (option.option_id, component.key)
                for group in constraints.booking_groups
                for option in group.options
                for component in option.allocation_components
            }
            if any(
                allocation.booking_option_id is None
                or (allocation.booking_option_id, key) not in valid_components
                for key, allocation in allocations.items()
            ):
                violations.append(
                    _violation(
                        "nonbooking_allocation",
                        "A fixed-booking request contains a non-booking allocation.",
                        (plan.case_id,),
                    )
                )

    @staticmethod
    def _validate_booking_projection(
        bundle: EvidenceBundle,
        allocation: PlanAllocation,
        option: BookingOption,
        component: BookingComponent,
        evidence_ids: set[str],
        violations: list[ValidationViolation],
    ) -> None:
        expected_outcomes = component.projected_outcomes
        if option.round_down_outcomes and expected_outcomes is not None:
            expected_outcomes = expected_outcomes.to_integral_value(rounding=ROUND_DOWN)
        if (
            expected_outcomes is None
            or allocation.projected_outcomes != expected_outcomes
        ):
            violations.append(
                _violation(
                    "booking_projection_mismatch",
                    f"Booking {option.option_id} does not retain its explicit outcome projection.",
                    option.source_ids + component.source_ids,
                )
            )
        projection = allocation.projected_secondary
        if (
            component.secondary_numerator is None
            or component.secondary_denominator is None
            or component.secondary_denominator <= 0
            or projection is None
            or projection.numerator != component.secondary_numerator
            or projection.denominator != component.secondary_denominator
            or projection.status is not MetricStatus.PROJECTED
            or projection.name != bundle.request.secondary_metric
            or projection.unit != "percent"
            or projection.value
            != (
                component.secondary_numerator
                / component.secondary_denominator
                * Decimal(100)
                if component.secondary_denominator is not None
                and component.secondary_denominator > 0
                and component.secondary_numerator is not None
                else None
            )
        ):
            violations.append(
                _violation(
                    "booking_secondary_projection_missing",
                    f"Booking {option.option_id} lacks its explicit secondary counts.",
                    option.source_ids + component.source_ids,
                )
            )
        required_ids = set(option.source_ids + component.source_ids)
        if not required_ids.issubset(set(allocation.source_ids)):
            violations.append(
                _violation(
                    "booking_provenance_incomplete",
                    f"Booking {option.option_id} omits source IDs for its fixed projections.",
                    tuple(sorted(required_ids - set(allocation.source_ids))),
                )
            )
        unknown = set(allocation.source_ids) - evidence_ids
        if unknown:
            violations.append(
                _violation(
                    "allocation_source_unknown",
                    f"Allocation for {component.key} cites unknown evidence IDs.",
                    tuple(sorted(unknown)),
                )
            )

    @staticmethod
    def _validate_secondary_constraints(
        bundle: EvidenceBundle,
        constraints: ConstraintSpec,
        allocations: tuple[PlanAllocation, ...],
        candidates: dict[CandidateKey, CandidateDecision],
        violations: list[ValidationViolation],
    ) -> None:
        metrics_by_key: dict[CandidateKey, Metric | None] = {}
        for allocation in allocations:
            key = CandidateKey(allocation.ad_id, allocation.scope_id)
            metric = allocation.projected_secondary
            if metric is None and key in candidates:
                matched = [
                    item
                    for item in candidates[key].metrics.secondary
                    if item.name == bundle.request.secondary_metric
                ]
                metric = matched[0] if len(matched) == 1 else None
            metrics_by_key[key] = metric

        if constraints.aggregate_secondary:
            _validate_pooled_secondary(
                tuple(metrics_by_key.values()),
                bundle.request.secondary_operator,
                bundle.request.secondary_limit_pct,
                "aggregate_secondary_limit_failed",
                "The pooled projected secondary rate violates the request limit or is unavailable.",
                (bundle.request.case_id,),
                violations,
            )
        for cap in constraints.secondary_caps:
            metrics = tuple(
                metric
                for key, metric in metrics_by_key.items()
                if cap.scope_id is None or key.scope_id == cap.scope_id
            )
            if metrics:
                _validate_pooled_secondary(
                    metrics,
                    cap.operator,
                    cap.limit_pct,
                    "secondary_cap_failed",
                    f"The pooled secondary rate violates the cap for scope {cap.scope_id}.",
                    (cap.source_id,),
                    violations,
                )

    @staticmethod
    def _validate_secondary_operator(
        bundle: EvidenceBundle,
        violations: list[ValidationViolation],
    ) -> None:
        if bundle.request.secondary_operator not in {"<=", ">="}:
            violations.append(
                _violation(
                    "secondary_operator_invalid",
                    f"Unsupported secondary operator: {bundle.request.secondary_operator}.",
                    (bundle.request.case_id,),
                )
            )


def _secondary_passes(value: Decimal, operator: str, limit: Decimal) -> bool:
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    return False


def _validate_pooled_secondary(
    metrics: tuple[Metric | None, ...],
    operator: str,
    limit: Decimal,
    code: str,
    detail: str,
    source_ids: tuple[str, ...],
    violations: list[ValidationViolation],
) -> None:
    if not metrics or any(
        metric is None
        or metric.status not in {MetricStatus.CONFIRMED, MetricStatus.PROJECTED}
        or metric.numerator is None
        or metric.denominator is None
        or metric.denominator <= 0
        for metric in metrics
    ):
        violations.append(_violation(code, detail, source_ids))
        return
    numerator = sum(
        (metric.numerator for metric in metrics if metric is not None and metric.numerator is not None),
        Decimal(0),
    )
    denominator = sum(
        (metric.denominator for metric in metrics if metric is not None and metric.denominator is not None),
        Decimal(0),
    )
    value = numerator / denominator * Decimal(100) if denominator > 0 else None
    if value is None or not _secondary_passes(value, operator, limit):
        used_sources = tuple(
            sorted(
                {
                    item
                    for metric in metrics
                    if metric is not None
                    for item in metric.source_ids
                }
            )
        )
        violations.append(_violation(code, detail, used_sources or source_ids))


def _has_booking_conflict(
    selected: tuple[BookingOption, ...],
    conflicts: tuple[tuple[str, str], ...],
) -> bool:
    selected_ids = {option.option_id for option in selected}
    return any(
        first in selected_ids and second in selected_ids
        for first, second in conflicts
    )


def _evidence_ids(bundle: EvidenceBundle) -> set[str]:
    ids = {bundle.request.case_id, bundle.request.campaign_id}
    for scope in bundle.scopes + bundle.peer_scopes:
        ids.add(scope.scope_id)
    for partition in (bundle.client, bundle.peers):
        for ad in partition.ads:
            ids.add(ad.ad_id)
        for delivery in partition.deliveries:
            ids.add(delivery.delivery_id)
        ids.update(item.report.report_id for item in partition.outcomes)
        ids.update(item.report.report_id for item in partition.secondary_reports)
        ids.update(item.segment_report_id for item in partition.video_segments)
    ids.update(limit.limit_id for limit in bundle.ad_limits)
    for comparison in bundle.comparisons:
        ids.add(comparison.comparison_id)
        ids.update(arm.source_id for arm in comparison.arms)
    return ids


def _violation(
    code: str,
    detail: str,
    source_ids: tuple[str, ...] = (),
) -> ValidationViolation:
    return ValidationViolation(code, detail, source_ids)
