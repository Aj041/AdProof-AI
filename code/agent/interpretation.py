"""Typed interpretation and validation of model-proposed request constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from code.engine.constraints import ConstraintSpec
from code.engine.contracts import CandidateKey, UnresolvedCondition
from code.models import EvidenceBundle


class InterpretationError(ValueError):
    """A model response cannot be represented by the interpretation contract."""


@dataclass(frozen=True, slots=True)
class ConstraintProposal:
    kind: str
    value: str
    source_quote: str
    source_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ValidatedConstraintProposal:
    proposal: ConstraintProposal
    grounded: bool
    matches_structured_constraints: bool
    enforced_by_engine: bool


@dataclass(frozen=True, slots=True)
class CandidateFilter:
    kind: str
    description: str
    source_quote: str
    source_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RequestInterpretation:
    case_id: str
    requested_objective: str
    qualifying_outcome: str
    required_metrics: tuple[str, ...]
    relevant_scope_ids: tuple[str, ...]
    candidate_filters: tuple[CandidateFilter, ...]
    additional_question_constraints: tuple[ValidatedConstraintProposal, ...]
    comparison_requirements: tuple[str, ...]
    creative_inspection_requirements: tuple[str, ...]
    forecast_requirements: tuple[str, ...]
    sensitivity_requirements: tuple[str, ...]
    required_evidence: tuple[str, ...]
    required_deliverables: tuple[str, ...]
    evidence_references: tuple[str, ...]
    unresolved_ambiguities: tuple[str, ...]
    structured_constraints: ConstraintSpec
    unresolved_conditions: tuple[UnresolvedCondition, ...]


@dataclass(frozen=True, slots=True)
class PlanReview:
    summary: str
    reviewed_rejected_candidates: tuple[CandidateKey, ...]
    observations: tuple[str, ...]
    evidence_references: tuple[str, ...]
    unresolved_conditions: tuple[UnresolvedCondition, ...]
    completed: bool = True


_INTERPRETATION_FIELDS = frozenset(
    {
        "requested_objective",
        "qualifying_outcome",
        "required_metrics",
        "relevant_scope_ids",
        "candidate_filters",
        "additional_question_constraints",
        "comparison_requirements",
        "creative_inspection_requirements",
        "forecast_requirements",
        "sensitivity_requirements",
        "required_evidence",
        "required_deliverables",
        "evidence_references",
        "unresolved_ambiguities",
    }
)
_PLAN_REVIEW_FIELDS = frozenset(
    {
        "summary",
        "reviewed_rejected_candidates",
        "observations",
        "evidence_references",
    }
)
_DETERMINISTIC_FILTERS = frozenset(
    {
        "eligible_scopes_only",
        "client_campaign_ads_only",
        "cutoff_visible_evidence_only",
        "confirmed_outcomes_for_rollout",
        "peer_ads_benchmark_only",
    }
)


def parse_request_interpretation(
    payload: Any,
    bundle: EvidenceBundle,
    constraints: ConstraintSpec,
    available_source_ids: frozenset[str],
) -> RequestInterpretation:
    data = _object(payload, "interpretation")
    unresolved: list[UnresolvedCondition] = []
    unknown_fields = set(data) - _INTERPRETATION_FIELDS
    for field in sorted(unknown_fields):
        if field in {"allocations", "allocation", "budget_usd", "plan"}:
            unresolved.append(
                UnresolvedCondition(
                    code="model_plan_override_rejected",
                    detail=f"Model-provided {field!r} is ignored; the deterministic plan is authoritative.",
                    source_ids=(bundle.request.case_id,),
                )
            )
        else:
            raise InterpretationError(f"Unexpected interpretation field {field!r}.")

    model_objective = _string(data, "requested_objective")
    if model_objective != bundle.request.objective:
        unresolved.append(
            UnresolvedCondition(
                code="objective_interpretation_mismatch",
                detail="The model objective differs from the structured request; the structured objective is retained.",
                source_ids=(bundle.request.case_id,),
            )
        )
    model_outcome = _string(data, "qualifying_outcome")
    if _normalize(model_outcome) != _normalize(bundle.request.success_event):
        unresolved.append(
            UnresolvedCondition(
                code="qualifying_event_interpretation_mismatch",
                detail="The model qualifying event differs from the structured request; the structured event is retained.",
                source_ids=(bundle.request.case_id,),
            )
        )

    eligible_scope_ids = tuple(
        sorted(scope.scope_id for scope in bundle.scopes if scope.eligible is True)
    )
    proposed_scope_ids = set(_strings(data, "relevant_scope_ids"))
    known_scope_ids = {scope.scope_id for scope in bundle.scopes}
    if proposed_scope_ids - known_scope_ids:
        unresolved.append(
            UnresolvedCondition(
                code="unknown_interpreted_scope",
                detail="Unknown scope IDs proposed by the model were discarded.",
                source_ids=(bundle.request.case_id,),
            )
        )
    if proposed_scope_ids != set(eligible_scope_ids):
        unresolved.append(
            UnresolvedCondition(
                code="scope_filter_not_applied",
                detail="The interpretation did not identify exactly the eligible case scopes; no model scope filter was applied.",
                source_ids=(bundle.request.case_id,),
            )
        )

    known_sources = {
        reference.source_id for reference in bundle.evidence_refs
    }
    valid_sources = available_source_ids & known_sources
    evidence_ids, invalid_evidence_ids = _valid_source_ids(
        data,
        "evidence_references",
        valid_sources,
    )
    if invalid_evidence_ids:
        unresolved.append(
            UnresolvedCondition(
                code="unverified_interpretation_reference",
                detail="One or more interpretation citations were not returned by a case-bound tool.",
                source_ids=(bundle.request.case_id,),
            )
        )

    required_metrics = list(_strings(data, "required_metrics"))
    for required in (
        bundle.request.success_event,
        bundle.request.secondary_metric,
        "spend",
        "cost_per_qualifying_outcome",
    ):
        if not any(_normalize(item) == _normalize(required) for item in required_metrics):
            required_metrics.append(required)
            unresolved.append(
                UnresolvedCondition(
                    code="required_metric_omitted",
                    detail=f"The interpretation omitted required metric {required!r}; it is retained.",
                    source_ids=(bundle.request.case_id,),
                    blocking=False,
                )
            )

    required_evidence = list(_strings(data, "required_evidence"))
    for required in (
        "campaign_brief",
        "eligible_scopes",
        "deliveries",
        "outcomes",
        "secondary_metrics",
        "spending_limits",
    ):
        if required not in required_evidence:
            required_evidence.append(required)
            unresolved.append(
                UnresolvedCondition(
                    code="required_evidence_omitted",
                    detail=f"The interpretation omitted required evidence {required!r}; it is retained.",
                    source_ids=(bundle.request.case_id,),
                    blocking=False,
                )
            )

    filters = _candidate_filters(data, unresolved, bundle, valid_sources)
    proposals = _constraint_proposals(data, constraints, bundle, valid_sources, unresolved)
    return RequestInterpretation(
        case_id=bundle.request.case_id,
        requested_objective=bundle.request.objective,
        qualifying_outcome=bundle.request.success_event,
        required_metrics=tuple(required_metrics),
        relevant_scope_ids=eligible_scope_ids,
        candidate_filters=filters,
        additional_question_constraints=proposals,
        comparison_requirements=_strings(data, "comparison_requirements"),
        creative_inspection_requirements=_strings(
            data, "creative_inspection_requirements"
        ),
        forecast_requirements=_strings(data, "forecast_requirements"),
        sensitivity_requirements=_strings(data, "sensitivity_requirements"),
        required_evidence=tuple(required_evidence),
        required_deliverables=_strings(data, "required_deliverables"),
        evidence_references=evidence_ids,
        unresolved_ambiguities=_strings(data, "unresolved_ambiguities"),
        structured_constraints=constraints,
        unresolved_conditions=tuple(unresolved),
    )


def parse_plan_review(
    payload: Any,
    *,
    expected_rejected_candidates: frozenset[CandidateKey],
    valid_source_ids: frozenset[str],
    case_id: str,
) -> PlanReview:
    data = _object(payload, "plan review")
    unresolved: list[UnresolvedCondition] = []
    for field in sorted(set(data) - _PLAN_REVIEW_FIELDS):
        if field in {"allocations", "allocation", "budget_usd", "plan"}:
            unresolved.append(
                UnresolvedCondition(
                    code="model_plan_override_rejected",
                    detail=f"Model-provided {field!r} is ignored; the deterministic plan is authoritative.",
                    source_ids=(case_id,),
                )
            )
        else:
            raise InterpretationError(f"Unexpected plan review field {field!r}.")

    raw_candidates = data.get("reviewed_rejected_candidates")
    if not isinstance(raw_candidates, list):
        raise InterpretationError(
            "Plan review field 'reviewed_rejected_candidates' must be an array."
        )
    reviewed: set[CandidateKey] = set()
    for item in raw_candidates:
        candidate = _object(item, "reviewed candidate")
        if set(candidate) != {"ad_id", "scope_id"}:
            raise InterpretationError("Reviewed candidates require ad_id and scope_id.")
        key = CandidateKey(
            _string(candidate, "ad_id"),
            _string(candidate, "scope_id"),
        )
        if key not in expected_rejected_candidates:
            unresolved.append(
                UnresolvedCondition(
                    code="unknown_reviewed_candidate",
                    detail="A plan-review candidate was not a rejected client candidate and was discarded.",
                    source_ids=(case_id,),
                )
            )
        else:
            reviewed.add(key)
    missing = expected_rejected_candidates - reviewed
    if missing:
        unresolved.append(
            UnresolvedCondition(
                code="rejected_candidates_not_reviewed",
                detail=f"The plan review omitted {len(missing)} rejected client candidate(s).",
                source_ids=(case_id,),
            )
        )

    references, invalid_references = _valid_source_ids(
        data,
        "evidence_references",
        valid_source_ids,
    )
    if invalid_references:
        unresolved.append(
            UnresolvedCondition(
                code="unverified_plan_review_reference",
                detail="One or more plan-review citations were not returned by a case-bound tool.",
                source_ids=(case_id,),
            )
        )
    return PlanReview(
        summary=_string(data, "summary"),
        reviewed_rejected_candidates=tuple(sorted(reviewed)),
        observations=_strings(data, "observations"),
        evidence_references=references,
        unresolved_conditions=tuple(unresolved),
    )


def _candidate_filters(
    data: Mapping[str, Any],
    unresolved: list[UnresolvedCondition],
    bundle: EvidenceBundle,
    valid_source_ids: frozenset[str],
) -> tuple[CandidateFilter, ...]:
    raw_filters = data.get("candidate_filters")
    if not isinstance(raw_filters, list):
        raise InterpretationError("Field 'candidate_filters' must be an array.")
    filters: list[CandidateFilter] = []
    for raw in raw_filters:
        item = _object(raw, "candidate filter")
        if set(item) != {"kind", "description", "source_quote", "source_ids"}:
            raise InterpretationError(
                "Candidate filters require kind, description, source_quote, and source_ids."
            )
        kind = _string(item, "kind")
        description = _string(item, "description")
        quote = _string(item, "source_quote")
        proposed_source_ids = _strings(item, "source_ids")
        source_ids, invalid_source_ids = _valid_source_ids(
            {"source_ids": list(proposed_source_ids)},
            "source_ids",
            valid_source_ids,
        )
        quote_grounded = bool(quote) and quote.casefold() in bundle.request.question.casefold()
        source_grounded = bool(source_ids) and set(source_ids).issubset(valid_source_ids)
        if invalid_source_ids or kind not in _DETERMINISTIC_FILTERS or not (
            quote_grounded or source_grounded
        ):
            unresolved.append(
                UnresolvedCondition(
                    code="candidate_filter_unverified",
                    detail=f"Candidate filter {kind!r} is not supported by a request quote or retrieved evidence and was not applied.",
                    source_ids=(bundle.request.case_id,),
                )
            )
        filters.append(
            CandidateFilter(kind, description, quote, source_ids)
        )
    return tuple(filters)


def _constraint_proposals(
    data: Mapping[str, Any],
    constraints: ConstraintSpec,
    bundle: EvidenceBundle,
    valid_source_ids: frozenset[str],
    unresolved: list[UnresolvedCondition],
) -> tuple[ValidatedConstraintProposal, ...]:
    raw_proposals = data.get("additional_question_constraints")
    if not isinstance(raw_proposals, list):
        raise InterpretationError(
            "Field 'additional_question_constraints' must be an array."
        )
    results: list[ValidatedConstraintProposal] = []
    for raw in raw_proposals:
        item = _object(raw, "question constraint")
        if set(item) != {"kind", "value", "source_quote", "source_ids"}:
            raise InterpretationError(
                "Question constraints require kind, value, source_quote, and source_ids."
            )
        kind = _string(item, "kind")
        value = _string(item, "value")
        source_quote = _string(item, "source_quote")
        proposed_source_ids = _strings(item, "source_ids")
        source_ids, invalid_source_ids = _valid_source_ids(
            {"source_ids": list(proposed_source_ids)},
            "source_ids",
            valid_source_ids,
        )
        proposal = ConstraintProposal(
            kind=kind,
            value=value,
            source_quote=source_quote,
            source_ids=source_ids,
        )
        quote_grounded = (
            bool(proposal.source_quote)
            and proposal.source_quote.casefold()
            in bundle.request.question.casefold()
        )
        source_grounded = bool(proposal.source_ids) and set(
            proposal.source_ids
        ).issubset(valid_source_ids)
        grounded = (quote_grounded or source_grounded) and not invalid_source_ids
        matched = grounded and _matches_structured_constraint(
            proposal,
            constraints,
        )
        results.append(
            ValidatedConstraintProposal(
                proposal=proposal,
                grounded=grounded,
                matches_structured_constraints=matched,
                enforced_by_engine=matched,
            )
        )
        if not grounded:
            code = "question_constraint_ungrounded"
            detail = (
                f"Proposed constraint {proposal.kind!r} has no exact request quote "
                "or verified cutoff-visible source and was not applied."
            )
        elif not matched:
            code = "question_constraint_unhandled"
            detail = (
                f"Proposed constraint {proposal.kind!r} does not match an independently "
                "extracted structured constraint and was not applied."
            )
        else:
            continue
        unresolved.append(
            UnresolvedCondition(
                code=code,
                detail=detail,
                source_ids=proposal.source_ids or (bundle.request.case_id,),
            )
        )
    return tuple(results)


def _matches_structured_constraint(
    proposal: ConstraintProposal,
    constraints: ConstraintSpec,
) -> bool:
    kind = proposal.kind.casefold()
    value = proposal.value.strip()
    if kind == "minimum_confirmed_outcomes":
        return (
            constraints.minimum_confirmed_outcomes is not None
            and value == str(constraints.minimum_confirmed_outcomes)
        )
    if kind == "shared_spend_cap":
        expected = {
            f"{cap.amount_usd}|{','.join(cap.ad_ids)}|{cap.effective_on.isoformat()}"
            for cap in constraints.shared_spend_caps
        }
        return value in expected
    if kind == "minimum_allocation":
        expected = {
            f"{minimum.key.ad_id}|{minimum.key.scope_id}|{minimum.amount_usd}"
            for minimum in constraints.minimum_allocations
        }
        return value in expected
    if kind == "secondary_cap":
        expected = {
            f"{cap.scope_id or '*'}|{cap.operator}|{cap.limit_pct}"
            for cap in constraints.secondary_caps
        }
        return value in expected
    if kind == "unit_contribution":
        expected = {
            (
                f"{term.ad_id}|{term.scope_id or '*'}|{term.amount_usd}|"
                f"{term.before_incentive}"
            )
            for term in constraints.unit_contributions
        }
        return value in expected
    if kind in {
        "fixed_booking_required",
        "aggregate_secondary",
        "forecast_requested",
        "uncertainty_requested",
    } and value.casefold() not in {"true", "false", "yes", "no", "1", "0"}:
        return False
    bool_value = value.casefold() in {"true", "yes", "1"}
    if kind == "fixed_booking_required":
        return bool_value == constraints.fixed_booking_required
    if kind == "aggregate_secondary":
        return bool_value == constraints.aggregate_secondary
    if kind == "forecast_requested":
        return bool_value == constraints.forecast_requested
    if kind == "uncertainty_requested":
        return bool_value == constraints.uncertainty_requested
    return False


def _valid_source_ids(
    data: Mapping[str, Any],
    key: str,
    allowed: frozenset[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    source_ids = _strings(data, key)
    valid = tuple(source_id for source_id in source_ids if source_id in allowed)
    invalid = tuple(source_id for source_id in source_ids if source_id not in allowed)
    return valid, invalid


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise InterpretationError(f"{label.capitalize()} must be a JSON object.")
    return value


def _string(data: Mapping[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or len(value) > 500:
        raise InterpretationError(f"Field {key!r} must be a string of at most 500 characters.")
    return value


def _strings(data: Mapping[str, Any], key: str) -> tuple[str, ...]:
    values = data.get(key)
    if not isinstance(values, list) or len(values) > 200:
        raise InterpretationError(f"Field {key!r} must be an array of at most 200 strings.")
    if not all(isinstance(value, str) and len(value) <= 500 for value in values):
        raise InterpretationError(f"Field {key!r} contains a non-string or oversized value.")
    return tuple(dict.fromkeys(values))


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())

