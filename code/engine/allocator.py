"""Deterministic continuous and discrete budget optimization."""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from itertools import combinations, product

from code.models import EvidenceBundle

from .contracts import (
    CandidateDecision,
    CandidateKey,
    ConstraintCheck,
    DecisionPlan,
    Metric,
    MetricStatus,
    PlanAllocation,
    UnresolvedCondition,
    ValidationResult,
)
from .constraints import (
    BookingComponent,
    BookingGroup,
    BookingOption,
    ConstraintSpec,
    MinimumAllocation,
)
from .validator import PlanValidator


_CENT = Decimal("0.01")


class OptimizationError(RuntimeError):
    """Raised when the deterministic linear optimizer cannot produce a solution."""


@dataclass(frozen=True, slots=True)
class _Scenario:
    allocations: tuple[PlanAllocation, ...]
    score: Decimal
    spent: Decimal
    tie_ids: tuple[str, ...]


class BudgetAllocator:
    def __init__(self, validator: PlanValidator | None = None) -> None:
        self.validator = validator or PlanValidator()

    def allocate(
        self,
        bundle: EvidenceBundle,
        constraints: ConstraintSpec,
        candidates: tuple[CandidateDecision, ...],
    ) -> DecisionPlan:
        candidate_by_key = {
            candidate.key: candidate
            for candidate in candidates
            if candidate.ad_source == "campaign"
        }
        issues = list(constraints.unresolved_conditions)
        if any(condition.blocking for condition in issues):
            return self._finish(
                bundle,
                constraints,
                candidates,
                (),
                issues,
            )

        booking_keys = {
            component.key
            for group in constraints.booking_groups
            for option in group.options
            for component in option.allocation_components
        }
        if constraints.fixed_booking_required and not constraints.booking_groups:
            issues.append(
                _unresolved(
                    "fixed_booking_options_unavailable",
                    "A fixed booking was required but no valid booking option exists.",
                    (bundle.request.case_id,),
                )
            )
            return self._finish(bundle, constraints, candidates, (), issues)

        min_by_key: dict[CandidateKey, MinimumAllocation] = {
            item.key: item for item in constraints.minimum_allocations
        }
        if len(min_by_key) > 12:
            issues.append(
                _unresolved(
                    "too_many_minimum_allocation_choices",
                    "More than 12 optional minimum allocations cannot be enumerated safely.",
                )
            )
            return self._finish(bundle, constraints, candidates, (), issues)

        booking_scenarios = tuple(_booking_selections(constraints.booking_groups))
        minimum_scenarios = tuple(_minimum_selections(tuple(min_by_key.values())))
        if not booking_scenarios:
            booking_scenarios = ((),)
        if not minimum_scenarios:
            minimum_scenarios = ((),)

        scenarios: list[_Scenario] = []
        try:
            for chosen_options, chosen_minimums in product(
                booking_scenarios,
                minimum_scenarios,
            ):
                if any(
                    component.key not in candidate_by_key
                    for option in chosen_options
                    for component in option.allocation_components
                ):
                    continue
                if any(item.key not in candidate_by_key for item in chosen_minimums):
                    continue
                scenario = self._solve_scenario(
                    bundle,
                    constraints,
                    candidate_by_key,
                    booking_keys,
                    chosen_options,
                    chosen_minimums,
                )
                if scenario is not None:
                    scenarios.append(scenario)
        except OptimizationError as error:
            issues.append(
                _unresolved(
                    "optimizer_failed",
                    f"Deterministic optimization failed: {error}",
                    (bundle.request.case_id,),
                )
            )
            return self._finish(bundle, constraints, candidates, (), issues)

        if not scenarios:
            issues.append(
                _unresolved(
                    "no_feasible_allocation",
                    "No candidate allocation satisfies the structured budget and capacity constraints.",
                    (bundle.request.case_id,),
                )
            )
            return self._finish(bundle, constraints, candidates, (), issues)

        best = min(
            scenarios,
            key=lambda scenario: (
                -scenario.score,
                scenario.spent,
                scenario.tie_ids,
            ),
        )
        return self._finish(
            bundle,
            constraints,
            candidates,
            best.allocations,
            issues,
        )

    def _solve_scenario(
        self,
        bundle: EvidenceBundle,
        constraints: ConstraintSpec,
        candidate_by_key: dict[CandidateKey, CandidateDecision],
        booking_keys: set[CandidateKey],
        chosen_options: tuple[BookingOption, ...],
        chosen_minimums: tuple[MinimumAllocation, ...],
    ) -> _Scenario | None:
        fixed: dict[CandidateKey, PlanAllocation] = {}
        for option in chosen_options:
            for component in option.allocation_components:
                candidate = candidate_by_key[component.key]
                if (
                    not candidate.can_allocate
                    or not _component_fits_candidate(component, candidate)
                ):
                    return None
                amount = _cents(component.amount_usd)
                projected = component.projected_outcomes
                if projected is None:
                    projected = _projected_outcomes(candidate, amount)
                if projected is None:
                    return None
                if option.round_down_outcomes:
                    projected = projected.to_integral_value(rounding=ROUND_DOWN)
                if (
                    candidate.remaining_capacity is not None
                    and projected > Decimal(candidate.remaining_capacity)
                ):
                    return None
                fixed[component.key] = PlanAllocation(
                    ad_id=component.key.ad_id,
                    scope_id=component.key.scope_id,
                    allocation_usd=amount,
                    projected_outcomes=projected,
                    status=MetricStatus.PROJECTED,
                    source_ids=tuple(
                        sorted(
                            set(option.source_ids)
                            | set(component.source_ids)
                            | set(candidate.supporting_source_ids)
                        )
                    ),
                    booking_option_id=option.option_id,
                    projected_secondary=_component_secondary_metric(bundle, component),
                )

        selected_minimums: dict[CandidateKey, MinimumAllocation] = {}
        for minimum in chosen_minimums:
            if minimum.key in fixed:
                return None
            candidate = candidate_by_key[minimum.key]
            if not candidate.can_allocate:
                return None
            selected_minimums[minimum.key] = minimum

        fixed_keys = set(fixed)
        # A booking alternative is indivisible: unselected alternatives cannot
        # re-enter the continuous optimizer as fractional placements.
        continuous: list[CandidateDecision] = []
        for key, candidate in candidate_by_key.items():
            if key in fixed_keys or key in booking_keys:
                continue
            if key in {item.key for item in constraints.minimum_allocations}:
                if key not in selected_minimums:
                    continue
            if candidate.can_allocate and _objective_coefficient(
                bundle.request.objective,
                candidate,
            ) > 0:
                continuous.append(candidate)

        base_spend: dict[CandidateKey, Decimal] = {
            key: allocation.allocation_usd for key, allocation in fixed.items()
        }
        baseline_allocations: dict[CandidateKey, PlanAllocation] = dict(fixed)
        for key, minimum in selected_minimums.items():
            candidate = candidate_by_key[key]
            amount = _cents(minimum.amount_usd)
            projected = _projected_outcomes(candidate, amount)
            if projected is None:
                return None
            base_spend[key] = amount
            baseline_allocations[key] = PlanAllocation(
                ad_id=key.ad_id,
                scope_id=key.scope_id,
                allocation_usd=amount,
                projected_outcomes=projected,
                status=MetricStatus.PROJECTED,
                source_ids=tuple(
                    sorted(set(candidate.supporting_source_ids) | {minimum.source_id})
                ),
            )

        rows, rhs = self._constraints(
            bundle,
            constraints,
            tuple(continuous),
            base_spend,
        )
        if any(bound < 0 for bound in rhs):
            return None
        coefficients = [
            _objective_coefficient(bundle.request.objective, candidate)
            for candidate in continuous
        ]
        incremental = _simplex_maximize(coefficients, rows, rhs)
        allocations = dict(baseline_allocations)
        for candidate, amount in zip(continuous, incremental, strict=True):
            amount = amount.quantize(_CENT, rounding=ROUND_DOWN)
            if amount <= 0:
                continue
            projected = _projected_outcomes(candidate, amount)
            if projected is None:
                continue
            previous = allocations.get(candidate.key)
            if previous is not None:
                amount += previous.allocation_usd
                projected += previous.projected_outcomes or Decimal(0)
                source_ids = tuple(
                    sorted(set(previous.source_ids) | set(candidate.supporting_source_ids))
                )
            else:
                source_ids = candidate.supporting_source_ids
            allocations[candidate.key] = PlanAllocation(
                ad_id=candidate.key.ad_id,
                scope_id=candidate.key.scope_id,
                allocation_usd=amount,
                projected_outcomes=projected,
                status=MetricStatus.PROJECTED,
                source_ids=source_ids,
            )
        finalized = tuple(
            sorted(allocations.values(), key=lambda item: (item.ad_id, item.scope_id))
        )
        if not _allocations_feasible(bundle, constraints, candidate_by_key, finalized):
            return None
        spent = sum((item.allocation_usd for item in finalized), Decimal(0))
        score = _plan_score(bundle, candidate_by_key, finalized)
        tie_ids = tuple(f"{item.ad_id}:{item.scope_id}" for item in finalized)
        return _Scenario(finalized, score, spent, tie_ids)

    @staticmethod
    def _constraints(
        bundle: EvidenceBundle,
        constraints: ConstraintSpec,
        candidates: tuple[CandidateDecision, ...],
        base_spend: dict[CandidateKey, Decimal],
    ) -> tuple[list[list[Decimal]], list[Decimal]]:
        count = len(candidates)
        rows: list[list[Decimal]] = []
        rhs: list[Decimal] = []

        def add_row(indices: set[int], amount: Decimal) -> None:
            row = [Decimal(0)] * count
            for index in indices:
                row[index] = Decimal(1)
            rows.append(row)
            rhs.append(_cents(amount))

        total_budget = _cents(bundle.request.budget_usd) - sum(
            base_spend.values(),
            Decimal(0),
        )
        add_row(set(range(count)), total_budget)

        for scope in bundle.scopes:
            if scope.max_spend_usd is None:
                continue
            indices = {
                index
                for index, candidate in enumerate(candidates)
                if candidate.key.scope_id == scope.scope_id
            }
            already = sum(
                (
                    amount
                    for key, amount in base_spend.items()
                    if key.scope_id == scope.scope_id
                ),
                Decimal(0),
            )
            add_row(indices, _cents(scope.max_spend_usd) - already)

        for cap in constraints.shared_spend_caps:
            indices = {
                index
                for index, candidate in enumerate(candidates)
                if candidate.key.ad_id in cap.ad_ids
            }
            already = sum(
                (
                    amount
                    for key, amount in base_spend.items()
                    if key.ad_id in cap.ad_ids
                ),
                Decimal(0),
            )
            add_row(indices, _cents(cap.amount_usd) - already)

        for index, candidate in enumerate(candidates):
            cap = candidate.maximum_spend_usd
            efficiency = candidate.metrics.outcome_efficiency.value
            if candidate.remaining_capacity is not None:
                if efficiency is None or efficiency <= 0:
                    cap = Decimal(0)
                else:
                    capacity_spend = (
                        Decimal(candidate.remaining_capacity) / efficiency
                    )
                    cap = capacity_spend if cap is None else min(cap, capacity_spend)
            if cap is not None:
                already = base_spend.get(candidate.key, Decimal(0))
                row = [Decimal(0)] * count
                row[index] = Decimal(1)
                rows.append(row)
                rhs.append(_cents(cap) - already)

        return rows, rhs

    def _finish(
        self,
        bundle: EvidenceBundle,
        constraints: ConstraintSpec,
        candidates: tuple[CandidateDecision, ...],
        allocations: tuple[PlanAllocation, ...],
        unresolved: list[UnresolvedCondition],
    ) -> DecisionPlan:
        spent = sum((item.allocation_usd for item in allocations), Decimal(0))
        budget = _cents(bundle.request.budget_usd)
        unallocated = budget - spent
        checks = _constraint_checks(bundle, constraints, allocations, candidates)
        empty_validation = ValidationResult(valid=False, violations=())
        plan = DecisionPlan(
            case_id=bundle.request.case_id,
            objective=bundle.request.objective,
            budget_usd=budget,
            allocations=allocations,
            unallocated_budget_usd=unallocated,
            candidates=candidates,
            constraint_checks=checks,
            unresolved_conditions=tuple(unresolved),
            validation=empty_validation,
        )
        validation = self.validator.validate(bundle, constraints, plan)
        return replace(plan, validation=validation)


def _simplex_maximize(
    coefficients: list[Decimal],
    matrix: list[list[Decimal]],
    bounds: list[Decimal],
) -> list[Decimal]:
    variable_count = len(coefficients)
    if variable_count == 0:
        return []
    if len(matrix) != len(bounds):
        raise OptimizationError("constraint matrix and bounds differ in length")
    if any(len(row) != variable_count for row in matrix):
        raise OptimizationError("constraint row has an invalid width")
    if any(bound < 0 for bound in bounds):
        raise OptimizationError("infeasible negative constraint bound")

    constraint_count = len(matrix)
    total_columns = variable_count + constraint_count
    tableau: list[list[Decimal]] = []
    basis: list[int] = []
    for row_index, (row, bound) in enumerate(zip(matrix, bounds, strict=True)):
        tableau.append(
            list(row)
            + [
                Decimal(1) if slack_index == row_index else Decimal(0)
                for slack_index in range(constraint_count)
            ]
            + [bound]
        )
        basis.append(variable_count + row_index)
    tableau.append(
        [-value for value in coefficients]
        + [Decimal(0)] * constraint_count
        + [Decimal(0)]
    )

    max_iterations = max(1000, (variable_count + constraint_count) * 100)
    for _ in range(max_iterations):
        entering = next(
            (
                column
                for column in range(total_columns)
                if tableau[-1][column] < 0 and column not in basis
            ),
            None,
        )
        if entering is None:
            solution = [Decimal(0)] * variable_count
            for row_index, basic in enumerate(basis):
                if basic < variable_count:
                    solution[basic] = tableau[row_index][-1]
            return solution

        candidates = [
            (tableau[row_index][-1] / tableau[row_index][entering], row_index)
            for row_index in range(constraint_count)
            if tableau[row_index][entering] > 0
        ]
        if not candidates:
            raise OptimizationError("objective is unbounded")
        _, leaving = min(candidates, key=lambda item: (item[0], basis[item[1]]))
        pivot = tableau[leaving][entering]
        tableau[leaving] = [value / pivot for value in tableau[leaving]]
        for row_index in range(constraint_count + 1):
            if row_index == leaving:
                continue
            factor = tableau[row_index][entering]
            if factor == 0:
                continue
            tableau[row_index] = [
                value - factor * pivot_value
                for value, pivot_value in zip(
                    tableau[row_index],
                    tableau[leaving],
                    strict=True,
                )
            ]
        basis[leaving] = entering
    raise OptimizationError("simplex iteration limit exceeded")


def _booking_selections(
    groups: tuple[BookingGroup, ...],
) -> tuple[tuple[BookingOption, ...], ...]:
    selections: list[tuple[BookingOption, ...]] = [()]
    for group in groups:
        choices: list[tuple[BookingOption, ...]] = [()]
        for size in range(1, min(group.max_selected, len(group.options)) + 1):
            choices.extend(combinations(group.options, size))
        selections = [
            prior + selected
            for prior in selections
            for selected in choices
            if not _selection_has_conflict(prior + selected, group.conflicts)
        ]
    return tuple(selections)


def _minimum_selections(
    minimums: tuple[MinimumAllocation, ...],
) -> tuple[tuple[MinimumAllocation, ...], ...]:
    selections: list[tuple[MinimumAllocation, ...]] = []
    for size in range(len(minimums) + 1):
        selections.extend(combinations(minimums, size))
    return tuple(selections)


def _component_fits_candidate(
    component: BookingComponent,
    candidate: CandidateDecision,
) -> bool:
    if (
        candidate.maximum_spend_usd is not None
        and component.amount_usd > candidate.maximum_spend_usd
    ):
        return False
    return True


def _projected_outcomes(
    candidate: CandidateDecision,
    amount: Decimal,
) -> Decimal | None:
    efficiency = candidate.metrics.outcome_efficiency.value
    if efficiency is None or efficiency <= 0:
        return None
    return efficiency * amount


def _objective_coefficient(
    objective: str,
    candidate: CandidateDecision,
) -> Decimal:
    if objective in {"cost_per_outcome", "max_confirmed_outcomes"}:
        return candidate.metrics.outcome_efficiency.value or Decimal(0)
    if objective == "net_value":
        historical_spend = candidate.metrics.spend.value
        net_value = candidate.metrics.net_value.value
        if historical_spend is None or historical_spend <= 0 or net_value is None:
            return Decimal(0)
        return net_value / historical_spend
    return Decimal(0)


def _plan_score(
    bundle: EvidenceBundle,
    candidate_by_key: dict[CandidateKey, CandidateDecision],
    allocations: tuple[PlanAllocation, ...],
) -> Decimal:
    score = Decimal(0)
    for allocation in allocations:
        candidate = candidate_by_key[CandidateKey(allocation.ad_id, allocation.scope_id)]
        if bundle.request.objective == "net_value":
            efficiency = candidate.metrics.outcome_efficiency.value
            net_value = candidate.metrics.net_value.value
            historical_spend = candidate.metrics.spend.value
            if (
                efficiency is None
                or net_value is None
                or historical_spend is None
                or historical_spend <= 0
            ) :
                continue
            if allocation.booking_option_id is not None:
                historical_outcomes = candidate.metrics.qualifying_outcomes.value
                if not historical_outcomes:
                    continue
                net_unit_value = (net_value + historical_spend) / historical_outcomes
                score += net_unit_value * (allocation.projected_outcomes or Decimal(0))
                score -= allocation.allocation_usd
            else:
                score += net_value / historical_spend * allocation.allocation_usd
        else:
            score += allocation.projected_outcomes or Decimal(0)
    return score


def _allocations_feasible(
    bundle: EvidenceBundle,
    constraints: ConstraintSpec,
    candidate_by_key: dict[CandidateKey, CandidateDecision],
    allocations: tuple[PlanAllocation, ...],
) -> bool:
    by_key = {
        CandidateKey(item.ad_id, item.scope_id): item
        for item in allocations
    }
    if sum((item.allocation_usd for item in allocations), Decimal(0)) > bundle.request.budget_usd:
        return False
    if any(item.allocation_usd < 0 or item.allocation_usd != _cents(item.allocation_usd) for item in allocations):
        return False
    for key, allocation in by_key.items():
        candidate = candidate_by_key[key]
        if not candidate.can_allocate:
            return False
        if candidate.maximum_spend_usd is not None and allocation.allocation_usd > candidate.maximum_spend_usd:
            return False
        if (
            candidate.remaining_capacity is not None
            and allocation.projected_outcomes is not None
            and allocation.projected_outcomes > candidate.remaining_capacity
        ):
            return False
    for scope in bundle.scopes:
        if scope.max_spend_usd is not None:
            total = sum(
                (
                    allocation.allocation_usd
                    for key, allocation in by_key.items()
                    if key.scope_id == scope.scope_id
                ),
                Decimal(0),
            )
            if total > scope.max_spend_usd:
                return False
    for cap in constraints.shared_spend_caps:
        total = sum(
            (
                allocation.allocation_usd
                for key, allocation in by_key.items()
                if key.ad_id in cap.ad_ids
            ),
            Decimal(0),
        )
        if total > cap.amount_usd:
            return False
    secondary_by_key: dict[CandidateKey, Metric | None] = {}
    for key, allocation in by_key.items():
        candidate = candidate_by_key[key]
        secondary_by_key[key] = allocation.projected_secondary or next(
            (
                metric
                for metric in candidate.metrics.secondary
                if metric.name == bundle.request.secondary_metric
            ),
            None,
        )
    if constraints.aggregate_secondary and secondary_by_key:
        metrics = tuple(secondary_by_key.values())
        if any(
            metric is None
            or metric.numerator is None
            or metric.denominator is None
            or metric.denominator <= 0
            for metric in metrics
        ):
            return False
        numerator = sum(
            (metric.numerator for metric in metrics if metric is not None and metric.numerator is not None),
            Decimal(0),
        )
        denominator = sum(
            (metric.denominator for metric in metrics if metric is not None and metric.denominator is not None),
            Decimal(0),
        )
        if denominator <= 0 or not _passes_secondary(
            numerator / denominator * Decimal(100),
            bundle.request.secondary_operator,
            bundle.request.secondary_limit_pct,
        ):
            return False
    elif any(
        metric is None
        or metric.value is None
        or metric.status not in {MetricStatus.CONFIRMED, MetricStatus.PROJECTED}
        or not _passes_secondary(
            metric.value,
            bundle.request.secondary_operator,
            bundle.request.secondary_limit_pct,
        )
        for metric in secondary_by_key.values()
    ):
        return False
    for cap in constraints.secondary_caps:
        relevant = [
            metric
            for key, metric in secondary_by_key.items()
            if cap.scope_id is None or key.scope_id == cap.scope_id
        ]
        if not relevant:
            continue
        if any(
            metric is None
            or metric.numerator is None
            or metric.denominator is None
            or metric.denominator <= 0
            for metric in relevant
        ):
            return False
        numerator = sum(
            (metric.numerator for metric in relevant if metric is not None and metric.numerator is not None),
            Decimal(0),
        )
        denominator = sum(
            (metric.denominator for metric in relevant if metric is not None and metric.denominator is not None),
            Decimal(0),
        )
        if denominator <= 0 or not _passes_secondary(
            numerator / denominator * Decimal(100),
            cap.operator,
            cap.limit_pct,
        ):
            return False
    return True


def _component_secondary_metric(
    bundle: EvidenceBundle,
    component: BookingComponent,
) -> Metric | None:
    if (
        component.secondary_numerator is None
        or component.secondary_denominator is None
        or component.secondary_denominator <= 0
    ):
        return None
    return Metric(
        name=bundle.request.secondary_metric,
        value=(
            component.secondary_numerator
            / component.secondary_denominator
            * Decimal(100)
        ),
        unit="percent",
        status=MetricStatus.PROJECTED,
        numerator=component.secondary_numerator,
        denominator=component.secondary_denominator,
        source_ids=component.source_ids,
        detail="Explicit signed-booking secondary counts.",
    )


def _passes_secondary(value: Decimal, operator: str, limit: Decimal) -> bool:
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    return False


def _selection_has_conflict(
    selected: tuple[BookingOption, ...],
    conflicts: tuple[tuple[str, str], ...],
) -> bool:
    selected_ids = {option.option_id for option in selected}
    return any(first in selected_ids and second in selected_ids for first, second in conflicts)


def _constraint_checks(
    bundle: EvidenceBundle,
    constraints: ConstraintSpec,
    allocations: tuple[PlanAllocation, ...],
    candidates: tuple[CandidateDecision, ...],
) -> tuple[ConstraintCheck, ...]:
    spent = sum((item.allocation_usd for item in allocations), Decimal(0))
    checks = [
        ConstraintCheck(
            name="request_budget",
            passed=spent <= bundle.request.budget_usd,
            observed=spent,
            limit=bundle.request.budget_usd,
            source_ids=(bundle.request.case_id,),
            detail="Rollout spend only; proposed tests are excluded.",
        )
    ]
    for scope in bundle.scopes:
        if scope.max_spend_usd is None:
            continue
        observed = sum(
            (
                item.allocation_usd
                for item in allocations
                if item.scope_id == scope.scope_id
            ),
            Decimal(0),
        )
        checks.append(
            ConstraintCheck(
                name=f"scope_cap:{scope.scope_id}",
                passed=observed <= scope.max_spend_usd,
                observed=observed,
                limit=scope.max_spend_usd,
                source_ids=(scope.scope_id,),
            )
        )
    for cap in constraints.shared_spend_caps:
        observed = sum(
            (
                item.allocation_usd
                for item in allocations
                if item.ad_id in cap.ad_ids
            ),
            Decimal(0),
        )
        checks.append(
            ConstraintCheck(
                name=f"shared_cap:{','.join(cap.ad_ids)}",
                passed=observed <= cap.amount_usd,
                observed=observed,
                limit=cap.amount_usd,
                source_ids=(cap.source_id,),
            )
        )
    candidate_by_key = {
        candidate.key: candidate
        for candidate in candidates
        if candidate.ad_source == "campaign"
    }
    secondary_by_key: dict[CandidateKey, Metric | None] = {}
    for allocation in allocations:
        key = CandidateKey(allocation.ad_id, allocation.scope_id)
        candidate = candidate_by_key[key]
        checks.append(
            ConstraintCheck(
                name=f"ad_scope_cap:{key.ad_id}:{key.scope_id}",
                passed=(
                    candidate.maximum_spend_usd is None
                    or allocation.allocation_usd <= candidate.maximum_spend_usd
                ),
                observed=allocation.allocation_usd,
                limit=candidate.maximum_spend_usd,
                source_ids=candidate.supporting_source_ids,
            )
        )
        checks.append(
            ConstraintCheck(
                name=f"fulfillment_capacity:{key.ad_id}:{key.scope_id}",
                passed=(
                    candidate.remaining_capacity is None
                    or (
                        allocation.projected_outcomes is not None
                        and allocation.projected_outcomes <= candidate.remaining_capacity
                    )
                ),
                observed=allocation.projected_outcomes,
                limit=(
                    Decimal(candidate.remaining_capacity)
                    if candidate.remaining_capacity is not None
                    else None
                ),
                source_ids=candidate.supporting_source_ids,
            )
        )
        secondary = [
            item
            for item in candidate.metrics.secondary
            if item.name == bundle.request.secondary_metric
        ]
        secondary_metric = allocation.projected_secondary or (
            secondary[0] if len(secondary) == 1 else None
        )
        secondary_by_key[key] = secondary_metric
        if not constraints.aggregate_secondary:
            secondary_value = (
                secondary_metric.value if secondary_metric is not None else None
            )
            checks.append(
                ConstraintCheck(
                    name=f"secondary_limit:{key.ad_id}:{key.scope_id}",
                    passed=(
                        secondary_value is not None
                        and _passes_secondary(
                            secondary_value,
                            bundle.request.secondary_operator,
                            bundle.request.secondary_limit_pct,
                        )
                    ),
                    observed=secondary_value,
                    limit=bundle.request.secondary_limit_pct,
                    source_ids=(
                        secondary_metric.source_ids if secondary_metric is not None else ()
                    ),
                    detail=bundle.request.secondary_operator,
                )
            )
    if constraints.aggregate_secondary and allocations:
        metrics = tuple(secondary_by_key.values())
        has_counts = all(
            metric is not None
            and metric.numerator is not None
            and metric.denominator is not None
            and metric.denominator > 0
            for metric in metrics
        )
        numerator = sum(
            (
                metric.numerator
                for metric in metrics
                if metric is not None and metric.numerator is not None
            ),
            Decimal(0),
        )
        denominator = sum(
            (
                metric.denominator
                for metric in metrics
                if metric is not None and metric.denominator is not None
            ),
            Decimal(0),
        )
        value = numerator / denominator * Decimal(100) if denominator else None
        checks.append(
            ConstraintCheck(
                name="secondary_limit:aggregate",
                passed=(
                    has_counts
                    and value is not None
                    and _passes_secondary(
                        value,
                        bundle.request.secondary_operator,
                        bundle.request.secondary_limit_pct,
                    )
                ),
                observed=value,
                limit=bundle.request.secondary_limit_pct,
                source_ids=tuple(
                    sorted(
                        {
                            source_id
                            for metric in metrics
                            if metric is not None
                            for source_id in metric.source_ids
                        }
                    )
                ),
                detail=bundle.request.secondary_operator,
            )
        )
    for cap in constraints.secondary_caps:
        metrics = tuple(
            metric
            for key, metric in secondary_by_key.items()
            if cap.scope_id is None or key.scope_id == cap.scope_id
        )
        if not metrics:
            continue
        has_counts = all(
            metric is not None
            and metric.numerator is not None
            and metric.denominator is not None
            and metric.denominator > 0
            for metric in metrics
        )
        numerator = sum(
            (
                metric.numerator
                for metric in metrics
                if metric is not None and metric.numerator is not None
            ),
            Decimal(0),
        )
        denominator = sum(
            (
                metric.denominator
                for metric in metrics
                if metric is not None and metric.denominator is not None
            ),
            Decimal(0),
        )
        value = numerator / denominator * Decimal(100) if denominator else None
        checks.append(
            ConstraintCheck(
                name=f"secondary_cap:{cap.scope_id or 'shared'}",
                passed=(
                    has_counts
                    and value is not None
                    and _passes_secondary(value, cap.operator, cap.limit_pct)
                ),
                observed=value,
                limit=cap.limit_pct,
                source_ids=(cap.source_id,),
                detail=cap.operator,
            )
        )
    for group in constraints.booking_groups:
        selected_ids = {
            allocation.booking_option_id
            for allocation in allocations
            if allocation.booking_option_id
            in {option.option_id for option in group.options}
        }
        selected = tuple(sorted(selected_ids))
        conflict = _selection_has_conflict(
            tuple(
                option
                for option in group.options
                if option.option_id in selected_ids
            ),
            group.conflicts,
        )
        checks.append(
            ConstraintCheck(
                name=f"booking_exclusivity:{group.group_id}",
                passed=len(selected) <= group.max_selected and not conflict,
                observed=Decimal(len(selected)),
                limit=Decimal(group.max_selected),
                source_ids=tuple(
                    source_id
                    for option in group.options
                    for source_id in option.source_ids
                ),
                detail=",".join(selected),
            )
        )
    return tuple(checks)


def _cents(value: Decimal) -> Decimal:
    return value.quantize(_CENT, rounding=ROUND_HALF_UP)


def _unresolved(
    code: str,
    detail: str,
    source_ids: tuple[str, ...] = (),
):
    from .contracts import UnresolvedCondition

    return UnresolvedCondition(code, detail, source_ids)
