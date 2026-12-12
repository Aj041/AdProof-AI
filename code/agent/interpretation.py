"""Typed interpretation and validation of model-proposed request constraints."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping

from code.engine.constraints import ConstraintSpec
from code.engine.contracts import CandidateKey, UnresolvedCondition
from code.models import EvidenceBundle

from .creative import (
    CachedVisualObservation,
    VisualHypothesis,
    VisualObservation,
)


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
    experiment_proposals: tuple[ExperimentProposal, ...] = ()
    creative_recommendations: tuple[CreativeRecommendation, ...] = ()
    creative_observations: tuple[VisualObservation, ...] = ()
    creative_hypotheses: tuple[VisualHypothesis, ...] = ()


@dataclass(frozen=True, slots=True)
class ExperimentProposal:
    arms: tuple[str, ...]
    varied: tuple[str, ...]
    held_fixed: tuple[str, ...]
    success_metric: str
    guardrails: tuple[str, ...]
    decision_rule: str
    source_quote: str
    source_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CreativeRecommendation:
    ad_variant_id: str | None
    element: str
    proposed_change: str
    reference: str | None
    source_quote: str
    source_ids: tuple[str, ...]


_NUMERIC_CLAIM = re.compile(r"(?<![\w])(\$)?(\d+(?:\.\d+)?)(%)?(?![\w])")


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
        "experiment_proposals",
        "creative_recommendations",
        "creative_observations",
        "creative_hypotheses",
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
    bundle: EvidenceBundle | None = None,
    creative_ad_ids: frozenset[str] = frozenset(),
    visual_asset_references: Mapping[str, tuple[str, ...]] | None = None,
    cached_creative_observations: tuple[CachedVisualObservation, ...] = (),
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
    visual_references = visual_asset_references or {}
    visual_observations = (
        _visual_observations(
            data,
            bundle,
            valid_source_ids,
            creative_ad_ids,
            visual_references,
            cached_creative_observations,
            unresolved,
        )
        if bundle is not None
        else ()
    )
    visual_hypotheses = (
        _visual_hypotheses(
            data,
            bundle,
            valid_source_ids,
            visual_observations,
            unresolved,
        )
        if bundle is not None
        else ()
    )
    experiments = (
        _experiment_proposals(data, bundle, valid_source_ids, unresolved)
        if bundle is not None
        else ()
    )
    creatives = (
        _creative_recommendations(
            data,
            bundle,
            valid_source_ids,
            creative_ad_ids,
            visual_references,
            unresolved,
        )
        if bundle is not None
        else ()
    )
    return PlanReview(
        summary=_string(data, "summary"),
        reviewed_rejected_candidates=tuple(sorted(reviewed)),
        observations=_strings(data, "observations"),
        evidence_references=references,
        unresolved_conditions=tuple(unresolved),
        experiment_proposals=experiments,
        creative_recommendations=creatives,
        creative_observations=visual_observations,
        creative_hypotheses=visual_hypotheses,
    )


def _visual_observations(
    data: Mapping[str, Any],
    bundle: EvidenceBundle,
    valid_source_ids: frozenset[str],
    creative_ad_ids: frozenset[str],
    visual_references: Mapping[str, tuple[str, ...]],
    cached: tuple[CachedVisualObservation, ...],
    unresolved: list[UnresolvedCondition],
) -> tuple[VisualObservation, ...]:
    raw_observations = data.get("creative_observations", [])
    if not isinstance(raw_observations, list):
        raise InterpretationError("Plan review creative_observations must be an array.")
    results: dict[str, VisualObservation] = {
        item.reference_label: VisualObservation(
            item.ad_variant_id,
            item.asset_reference,
            item.timestamp,
            item.observation,
            item.source_ids,
        )
        for item in cached
    }
    cached_references = {item.reference_label for item in cached}
    for raw in raw_observations:
        item = _object(raw, "creative observation")
        expected = {
            "ad_variant_id",
            "asset_reference",
            "timestamp",
            "observation",
            "source_ids",
        }
        if set(item) != expected:
            raise InterpretationError(
                "Creative observations require ad_variant_id, asset_reference, "
                "timestamp, observation, and source_ids."
            )
        ad_id = _string(item, "ad_variant_id")
        asset_reference = _string(item, "asset_reference")
        timestamp = item["timestamp"]
        if timestamp is not None and not isinstance(timestamp, str):
            raise InterpretationError("Creative observation timestamp must be a string or null.")
        observation = _string(item, "observation")
        source_ids, invalid_ids = _valid_source_ids(
            item,
            "source_ids",
            valid_source_ids,
        )
        reference_label = (
            asset_reference if timestamp is None else f"{asset_reference} @ {timestamp}"
        )
        required_sources = set(visual_references.get(reference_label, ()))
        if (
            not observation
            or not required_sources
            or reference_label in cached_references
            or ad_id not in creative_ad_ids
            or ad_id not in required_sources
            or invalid_ids
            or not required_sources.issubset(source_ids)
        ):
            unresolved.append(
                UnresolvedCondition(
                    code="creative_observation_unverified",
                    detail="A visual observation did not match a supplied image or timestamped frame and was omitted.",
                    source_ids=(bundle.request.case_id,),
                    blocking=False,
                )
            )
            continue
        results[reference_label] = VisualObservation(
            ad_id,
            asset_reference,
            timestamp,
            observation,
            tuple(sorted(set(source_ids))),
        )
    missing = set(visual_references) - set(results)
    if missing:
        unresolved.append(
            UnresolvedCondition(
                code="creative_observation_missing",
                detail=f"No grounded observation was returned for {len(missing)} supplied visual asset(s).",
                source_ids=(bundle.request.case_id,),
            )
        )
    return tuple(results[key] for key in sorted(results))


def _visual_hypotheses(
    data: Mapping[str, Any],
    bundle: EvidenceBundle,
    valid_source_ids: frozenset[str],
    observations: tuple[VisualObservation, ...],
    unresolved: list[UnresolvedCondition],
) -> tuple[VisualHypothesis, ...]:
    raw_hypotheses = data.get("creative_hypotheses", [])
    if not isinstance(raw_hypotheses, list):
        raise InterpretationError("Plan review creative_hypotheses must be an array.")
    valid_observations = {
        item.reference_label: item for item in observations
    }
    results: list[VisualHypothesis] = []
    for raw in raw_hypotheses:
        item = _object(raw, "creative hypothesis")
        expected = {
            "ad_variant_id",
            "asset_reference",
            "timestamp",
            "hypothesis",
            "source_ids",
        }
        if set(item) != expected:
            raise InterpretationError(
                "Creative hypotheses require ad_variant_id, asset_reference, "
                "timestamp, hypothesis, and source_ids."
            )
        ad_id = _string(item, "ad_variant_id")
        asset_reference = _string(item, "asset_reference")
        timestamp = item["timestamp"]
        if timestamp is not None and not isinstance(timestamp, str):
            raise InterpretationError("Creative hypothesis timestamp must be a string or null.")
        hypothesis = _string(item, "hypothesis")
        source_ids, invalid_ids = _valid_source_ids(
            item,
            "source_ids",
            valid_source_ids,
        )
        label = asset_reference if timestamp is None else f"{asset_reference} @ {timestamp}"
        observation = valid_observations.get(label)
        if (
            observation is None
            or observation.ad_variant_id != ad_id
            or not hypothesis
            or invalid_ids
            or not set(observation.source_ids).issubset(source_ids)
        ):
            unresolved.append(
                UnresolvedCondition(
                    code="creative_hypothesis_unverified",
                    detail="A creative hypothesis was not anchored to a verified asset observation and was omitted.",
                    source_ids=(bundle.request.case_id,),
                    blocking=False,
                )
            )
            continue
        results.append(
            VisualHypothesis(
                ad_id,
                asset_reference,
                timestamp,
                hypothesis,
                tuple(sorted(set(source_ids))),
            )
        )
    return tuple(results)


def _experiment_proposals(
    data: Mapping[str, Any],
    bundle: EvidenceBundle,
    valid_source_ids: frozenset[str],
    unresolved: list[UnresolvedCondition],
) -> tuple[ExperimentProposal, ...]:
    raw_proposals = data.get("experiment_proposals", [])
    if not isinstance(raw_proposals, list):
        raise InterpretationError("Plan review experiment_proposals must be an array.")
    proposals: list[ExperimentProposal] = []
    for raw in raw_proposals:
        item = _object(raw, "experiment proposal")
        expected = {
            "arms",
            "varied",
            "held_fixed",
            "success_metric",
            "guardrails",
            "decision_rule",
            "source_quote",
            "source_ids",
        }
        if set(item) != expected:
            raise InterpretationError(
                "Experiment proposals require arms, varied, held_fixed, success_metric, "
                "guardrails, decision_rule, source_quote, and source_ids."
            )
        arms = _strings(item, "arms")
        varied = _strings(item, "varied")
        held_fixed = _strings(item, "held_fixed")
        success_metric = _string(item, "success_metric")
        guardrails = _strings(item, "guardrails")
        decision_rule = _string(item, "decision_rule")
        quote = _string(item, "source_quote")
        source_ids, invalid_ids = _valid_source_ids(
            item,
            "source_ids",
            valid_source_ids,
        )
        grounded = bool(quote) and quote.casefold() in bundle.request.question.casefold()
        experiment_requested = any(
            marker in bundle.request.question.casefold()
            for marker in ("a/b", "experiment", " test ", "test whether")
        )
        if (
            not experiment_requested
            or len(arms) != 2
            or len(varied) != 1
            or not held_fixed
            or not decision_rule
            or not grounded
            or invalid_ids
            or not _numeric_claims_grounded(
                (*arms, *varied, *held_fixed, success_metric, *guardrails, decision_rule),
                (
                    bundle.request.question,
                    f"{bundle.request.secondary_limit_pct}%",
                ),
            )
            or bundle.request.success_event.casefold() not in success_metric.casefold()
            or bundle.request.success_event.casefold() not in decision_rule.casefold()
            or not any(
                _guardrail_matches(guardrail, bundle)
                for guardrail in guardrails
            )
            or not _guardrail_matches(decision_rule, bundle)
        ):
            unresolved.append(
                UnresolvedCondition(
                    code="experiment_proposal_unverified",
                    detail="A proposed A/B design lacked two controlled arms, the exact success metric and guardrail, or grounded request evidence; it was omitted.",
                    source_ids=(bundle.request.case_id,),
                )
            )
            continue
        proposals.append(
            ExperimentProposal(
                arms=arms,
                varied=varied,
                held_fixed=held_fixed,
                success_metric=success_metric,
                guardrails=guardrails,
                decision_rule=decision_rule,
                source_quote=quote,
                source_ids=tuple(sorted(set(source_ids) | {bundle.request.case_id})),
            )
        )
    return tuple(proposals)


def _creative_recommendations(
    data: Mapping[str, Any],
    bundle: EvidenceBundle,
    valid_source_ids: frozenset[str],
    creative_ad_ids: frozenset[str],
    visual_references: Mapping[str, tuple[str, ...]],
    unresolved: list[UnresolvedCondition],
) -> tuple[CreativeRecommendation, ...]:
    raw_recommendations = data.get("creative_recommendations", [])
    if not isinstance(raw_recommendations, list):
        raise InterpretationError(
            "Plan review creative_recommendations must be an array."
        )
    ads = {
        ad.ad_id: ad
        for ad in bundle.client.ads
        if ad.ad_source == "campaign"
        and ad.campaign_id == bundle.request.campaign_id
    }
    recommendations: list[CreativeRecommendation] = []
    for raw in raw_recommendations:
        item = _object(raw, "creative recommendation")
        expected = {
            "ad_variant_id",
            "element",
            "proposed_change",
            "reference",
            "source_quote",
            "source_ids",
        }
        if set(item) != expected:
            raise InterpretationError(
                "Creative recommendations require ad_variant_id, element, "
                "proposed_change, reference, source_quote, and source_ids."
            )
        raw_ad_id = item["ad_variant_id"]
        if raw_ad_id is not None and not isinstance(raw_ad_id, str):
            raise InterpretationError("Creative recommendation ad_variant_id must be a string or null.")
        ad_id = raw_ad_id
        element = _string(item, "element")
        proposed_change = _string(item, "proposed_change")
        reference = item["reference"]
        if reference is not None and not isinstance(reference, str):
            raise InterpretationError("Creative recommendation reference must be a string or null.")
        quote = _string(item, "source_quote")
        source_ids, invalid_ids = _valid_source_ids(
            item,
            "source_ids",
            valid_source_ids,
        )
        grounded_quote = bool(quote) and quote.casefold() in bundle.request.question.casefold()
        creative_requested = any(
            marker in bundle.request.question.casefold()
            for marker in (
                "creative",
                "copy",
                "cta",
                "headline",
                "visual",
                "video",
                "image",
                "frame",
                "rewrite",
            )
        )
        ad = ads.get(ad_id) if ad_id is not None else None
        reference_text = (reference or "").casefold()
        text_is_grounded = bool(
            ad is not None
            and reference_text
            and any(
                reference_text in text.casefold()
                for text in (ad.ad_copy or "", ad.cta or "")
            )
        )
        text_recommendation = (
            element.casefold() in {"copy", "text", "headline", "cta"}
            and (
                ad_id is None
                and bundle.request.case_id in source_ids
                or ad_id is not None
                and ad_id in creative_ad_ids
                and ad_id in source_ids
                and text_is_grounded
            )
        )
        visual_recommendation = (
            element.casefold() == "visual"
            and ad_id is not None
            and ad_id in creative_ad_ids
            and ad_id in source_ids
            and isinstance(reference, str)
            and reference in visual_references
            and set(visual_references[reference]).issubset(source_ids)
        )
        creative_source_text = " ".join(
            text
            for text in (
                bundle.request.question,
                quote,
                reference if text_recommendation else "",
                ad.ad_copy if ad is not None else "",
                ad.cta if ad is not None else "",
            )
            if text
        )
        valid = (
            creative_requested
            and grounded_quote
            and not invalid_ids
            and _numeric_claims_grounded(
                (proposed_change,),
                (creative_source_text,),
            )
            and (text_recommendation or visual_recommendation)
        )
        if not valid:
            unresolved.append(
                UnresolvedCondition(
                    code="creative_recommendation_unverified",
                    detail="A creative suggestion lacked a request-grounded text or observed-asset reference and was omitted.",
                    source_ids=(bundle.request.case_id,),
                    blocking=False,
                )
            )
            continue
        recommendations.append(
            CreativeRecommendation(
                ad_variant_id=ad_id,
                element=element,
                proposed_change=proposed_change,
                reference=reference,
                source_quote=quote,
                source_ids=tuple(sorted(set(source_ids) | {bundle.request.case_id})),
            )
        )
    return tuple(recommendations)


def _numeric_claims_grounded(
    claims: tuple[str, ...],
    source_texts: tuple[str, ...],
) -> bool:
    allowed = {
        _numeric_key(match)
        for source_text in source_texts
        for match in _NUMERIC_CLAIM.finditer(source_text)
    }
    for claim in claims:
        for match in _NUMERIC_CLAIM.finditer(claim):
            if _numeric_key(match) not in allowed:
                return False
    return True


def _numeric_key(match: re.Match[str]) -> tuple[str, Decimal] | None:
    try:
        value = Decimal(match.group(2))
    except InvalidOperation:
        return None
    unit = "$" if match.group(1) else "%" if match.group(3) else ""
    return unit, value


def _guardrail_matches(value: str, bundle: EvidenceBundle) -> bool:
    if (
        bundle.request.secondary_metric.casefold() not in value.casefold()
        or bundle.request.secondary_operator not in value
    ):
        return False
    limit = bundle.request.secondary_limit_pct
    alternatives = {
        format(limit.normalize(), "f"),
        format(limit, "f"),
    }
    limit_pattern = "|".join(
        re.escape(value) for value in sorted(alternatives, key=len, reverse=True)
    )
    pattern = rf"(?<![\d.])(?:{limit_pattern})(?:\s*%)?(?![\d.])"
    return re.search(pattern, value) is not None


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

