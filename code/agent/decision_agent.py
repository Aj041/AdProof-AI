"""Core orchestration for request interpretation and deterministic decisions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from code.engine.constraints import ConstraintExtractor, ConstraintSpec
from code.engine.contracts import (
    CandidateKey,
    DecisionPlan,
    Metric,
    UnresolvedCondition,
    ValidationResult,
)
from code.models import EvidenceBundle, EvidenceReference
from code.prompts.decision_agent import (
    DECISION_AGENT_SYSTEM_PROMPT,
    PLAN_REVIEW_SYSTEM_PROMPT,
)

from .contracts import ChatMessage
from .interpretation import (
    PlanReview,
    RequestInterpretation,
    parse_plan_review,
    parse_request_interpretation,
)
from .provider import LLMClient
from .registry import ToolError, ToolRegistry
from .runtime import ToolCallRecord, ToolCallingAgent
from .trace import TraceWriter
from .usage import UsageSnapshot


class DecisionAgentError(RuntimeError):
    """The agent could not produce a safe structured decision result."""


@dataclass(frozen=True, slots=True)
class DecisionResult:
    case_id: str
    interpretation: RequestInterpretation
    plan: DecisionPlan
    validation: ValidationResult
    plan_review: PlanReview
    evidence_references: tuple[EvidenceReference, ...]
    unresolved_conditions: tuple[UnresolvedCondition, ...]
    tool_calls: tuple[ToolCallRecord, ...]
    usage: UsageSnapshot

    @property
    def actionable(self) -> bool:
        return self.validation.valid and not any(
            condition.blocking for condition in self.unresolved_conditions
        )


class DecisionAgent:
    """Interpret one request while keeping allocation and validation deterministic."""

    def __init__(
        self,
        client: LLMClient,
        *,
        trace_writer: TraceWriter | None = None,
        max_tool_rounds: int = 8,
        max_tool_calls_per_response: int = 16,
    ) -> None:
        self.client = client
        self.trace_writer = trace_writer
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_calls_per_response = max_tool_calls_per_response

    def run(
        self,
        bundle: EvidenceBundle,
        registry: ToolRegistry,
    ) -> DecisionResult:
        request = bundle.request
        if registry.case_id != request.case_id:
            raise DecisionAgentError(
                "The tool registry is bound to a different marketing request."
            )
        constraints = ConstraintExtractor().extract(bundle)
        allowed_tool_names = frozenset(
            definition.name
            for definition in registry.definitions
            if definition.name != "build_evidence_bundle"
        )
        interpreter = self._tool_agent()
        interpretation_run = interpreter.run(
            request.case_id,
            registry,
            (
                ChatMessage("system", DECISION_AGENT_SYSTEM_PROMPT),
                ChatMessage(
                    "user",
                    _interpretation_input(bundle, constraints),
                ),
            ),
            response_format={"type": "json_object"},
            allowed_tool_names=allowed_tool_names,
        )
        if not isinstance(interpretation_run.structured_response, dict):
            raise DecisionAgentError("The model returned no structured interpretation.")

        interpretation = parse_request_interpretation(
            interpretation_run.structured_response,
            bundle,
            constraints,
            frozenset(interpretation_run.source_ids),
        )

        orchestration_calls: list[ToolCallRecord] = []
        plan = registry.decision_plan()
        if plan is None:
            plan = self._execute_plan_tool(
                registry,
                "generate_deterministic_allocations",
                orchestration_calls,
            )
        if not isinstance(plan, DecisionPlan):
            raise DecisionAgentError(
                "The deterministic allocation tool did not produce a DecisionPlan."
            )

        validation = self._execute_validation_tool(registry, orchestration_calls)
        if not isinstance(validation, ValidationResult):
            raise DecisionAgentError(
                "The independent validator returned an unexpected result type."
            )

        review_run = self._tool_agent(max_tool_rounds=1).run(
            request.case_id,
            registry,
            (
                ChatMessage("system", PLAN_REVIEW_SYSTEM_PROMPT),
                ChatMessage("user", _plan_review_input(bundle, plan, validation)),
            ),
            response_format={"type": "json_object"},
            allowed_tool_names=frozenset(),
        )
        if not isinstance(review_run.structured_response, dict):
            raise DecisionAgentError("The model returned no structured plan review.")

        plan_source_ids = _plan_source_ids(plan, constraints)
        available_source_ids = (
            set(interpretation_run.source_ids)
            | set(plan_source_ids)
            | {request.case_id, request.campaign_id}
        )
        review = parse_plan_review(
            review_run.structured_response,
            expected_rejected_candidates=frozenset(
                CandidateKey(candidate.key.ad_id, candidate.key.scope_id)
                for candidate in plan.candidates
                if candidate.ad_source == "campaign" and not candidate.can_allocate
            ),
            valid_source_ids=frozenset(available_source_ids),
            case_id=request.case_id,
        )

        tool_records = (
            interpretation_run.tool_calls
            + tuple(orchestration_calls)
            + review_run.tool_calls
        )
        unresolved = list(constraints.unresolved_conditions)
        unresolved.extend(interpretation.unresolved_conditions)
        unresolved.extend(plan.unresolved_conditions)
        unresolved.extend(review.unresolved_conditions)
        unresolved.extend(_tool_call_conditions(tool_records, request.case_id))
        unresolved.extend(
            _missing_interpretation_tools(
                interpretation,
                interpretation_run.tool_calls,
                request.case_id,
            )
        )
        unresolved.extend(
            UnresolvedCondition(
                code="model_identified_ambiguity",
                detail=detail,
                source_ids=(request.case_id,),
                blocking=False,
            )
            for detail in interpretation.unresolved_ambiguities
        )
        unresolved.extend(
            UnresolvedCondition(
                code="plan_review_observation",
                detail=detail,
                source_ids=(request.case_id,),
                blocking=False,
            )
            for detail in review.observations
        )
        if not validation.valid:
            unresolved.extend(
                UnresolvedCondition(
                    code=f"validator_{violation.code}",
                    detail=violation.detail,
                    source_ids=violation.source_ids,
                )
                for violation in validation.violations
            )

        evidence_references = _evidence_references(
            bundle,
            set(interpretation_run.source_ids)
            | set(review.evidence_references)
            | set(plan_source_ids),
        )
        return DecisionResult(
            case_id=request.case_id,
            interpretation=interpretation,
            plan=plan,
            validation=validation,
            plan_review=review,
            evidence_references=evidence_references,
            unresolved_conditions=_deduplicate_conditions(unresolved),
            tool_calls=tool_records,
            usage=review_run.usage,
        )

    def _tool_agent(self, *, max_tool_rounds: int | None = None) -> ToolCallingAgent:
        return ToolCallingAgent(
            self.client,
            max_tool_rounds=(
                self.max_tool_rounds if max_tool_rounds is None else max_tool_rounds
            ),
            max_tool_calls_per_response=self.max_tool_calls_per_response,
            trace_writer=self.trace_writer,
        )

    @staticmethod
    def _execute_plan_tool(
        registry: ToolRegistry,
        name: str,
        records: list[ToolCallRecord],
    ) -> DecisionPlan:
        try:
            execution = registry.execute(name, {})
        except ToolError as error:
            raise DecisionAgentError(
                f"The deterministic allocation tool failed: {type(error).__name__}."
            ) from error
        records.append(
            ToolCallRecord(
                call_id="orchestrator-generate-plan",
                name=name,
                arguments={},
                succeeded=True,
                source_ids=execution.source_ids,
                initiated_by="orchestrator",
            )
        )
        if not isinstance(execution.result, DecisionPlan):
            raise DecisionAgentError(
                "The deterministic allocation tool returned an unexpected result."
            )
        return execution.result

    @staticmethod
    def _execute_validation_tool(
        registry: ToolRegistry,
        records: list[ToolCallRecord],
    ) -> ValidationResult:
        try:
            execution = registry.execute("validate_allocation_plan", {})
        except ToolError as error:
            raise DecisionAgentError(
                f"The independent plan validator failed: {type(error).__name__}."
            ) from error
        records.append(
            ToolCallRecord(
                call_id="orchestrator-validate-plan",
                name="validate_allocation_plan",
                arguments={},
                succeeded=True,
                source_ids=execution.source_ids,
                initiated_by="orchestrator",
            )
        )
        if not isinstance(execution.result, ValidationResult):
            raise DecisionAgentError(
                "The independent validator returned an unexpected result."
            )
        return execution.result


def _interpretation_input(
    bundle: EvidenceBundle,
    constraints: ConstraintSpec,
) -> str:
    request = bundle.request
    context = {
        "request": {
            "case_id": request.case_id,
            "campaign_id": request.campaign_id,
            "question": request.question,
            "as_of": request.as_of.isoformat(),
            "decision_deadline": request.decision_deadline.isoformat(),
            "budget_usd": str(request.budget_usd),
            "objective": request.objective,
            "success_event": request.success_event,
            "outcome_value_usd": (
                str(request.outcome_value_usd)
                if request.outcome_value_usd is not None
                else None
            ),
            "incentive_cost_usd": (
                str(request.incentive_cost_usd)
                if request.incentive_cost_usd is not None
                else None
            ),
            "secondary_metric": request.secondary_metric,
            "secondary_operator": request.secondary_operator,
            "secondary_limit_pct": str(request.secondary_limit_pct),
        },
        "response_fields": sorted(
            (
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
            )
        ),
        "constraint_proposal_shape": {
            "kind": "recognized constraint type or other",
            "value": "exact extracted value; caps use scope|operator|limit, shared caps use amount|ad_ids|effective_on",
            "source_quote": "exact substring from question, or empty",
            "source_ids": ["IDs returned by tools, or an empty array"],
        },
        "candidate_filter_shape": {
            "kind": "filter type",
            "description": "short explanation",
            "source_quote": "exact substring from question, or empty",
            "source_ids": ["IDs returned by tools, or an empty array"],
        },
        "constraints_already_extracted": _constraint_summary(constraints),
        "instructions": [
            "Use tools to retrieve the campaign brief, eligible scopes, deliveries, and relevant reports or limits.",
            "Select evidence retrieval tools based on the request. Do not fetch the complete evidence bundle.",
            "Call generate_deterministic_allocations and validate_allocation_plan before finishing.",
            "If a request rule cannot be represented by the extracted constraints, return it as a proposal; the host will not enforce unsupported proposals.",
            "Return every field in response_fields. Arrays may be empty.",
        ],
    }
    return json.dumps(context, ensure_ascii=False, separators=(",", ":"))


def _plan_review_input(
    bundle: EvidenceBundle,
    plan: DecisionPlan,
    validation: ValidationResult,
) -> str:
    def metric_summary(metric: Metric) -> dict[str, Any]:
        return {
            "name": metric.name,
            "value": str(metric.value) if metric.value is not None else None,
            "unit": metric.unit,
            "status": metric.status.value,
            "source_ids": metric.source_ids,
        }

    rejected = [
        {
            "ad_id": candidate.key.ad_id,
            "scope_id": candidate.key.scope_id,
            "reasons": candidate.reasons,
            "primary": metric_summary(candidate.metrics.primary),
            "qualifying_outcomes": metric_summary(
                candidate.metrics.qualifying_outcomes
            ),
            "secondary": [
                metric_summary(metric) for metric in candidate.metrics.secondary
            ],
            "source_ids": candidate.supporting_source_ids,
        }
        for candidate in plan.candidates
        if candidate.ad_source == "campaign" and not candidate.can_allocate
    ]
    review_context = {
        "case_id": bundle.request.case_id,
        "as_of": bundle.request.as_of.isoformat(),
        "plan": {
            "objective": plan.objective,
            "budget_usd": str(plan.budget_usd),
            "unallocated_budget_usd": str(plan.unallocated_budget_usd),
            "allocations": [
                {
                    "ad_id": allocation.ad_id,
                    "scope_id": allocation.scope_id,
                    "allocation_usd": str(allocation.allocation_usd),
                    "projected_outcomes": (
                        str(allocation.projected_outcomes)
                        if allocation.projected_outcomes is not None
                        else None
                    ),
                    "status": allocation.status.value,
                    "source_ids": allocation.source_ids,
                }
                for allocation in plan.allocations
            ],
            "rejected_client_candidates": rejected,
            "validator": {
                "valid": validation.valid,
                "violations": [
                    {
                        "code": violation.code,
                        "source_ids": violation.source_ids,
                    }
                    for violation in validation.violations
                ],
            },
            "unresolved_conditions": [
                {
                    "code": condition.code,
                    "source_ids": condition.source_ids,
                    "blocking": condition.blocking,
                }
                for condition in plan.unresolved_conditions
            ],
        },
        "response_fields": [
            "summary",
            "reviewed_rejected_candidates",
            "observations",
            "evidence_references",
        ],
        "instructions": [
            "List every rejected client candidate in reviewed_rejected_candidates using its exact ad_id and scope_id.",
            "Cite only source IDs shown in this plan or returned by a prior tool.",
            "Do not return allocation, budget, or constraint values beyond the supplied plan.",
        ],
    }
    return json.dumps(review_context, ensure_ascii=False, separators=(",", ":"))


def _constraint_summary(constraints: ConstraintSpec) -> dict[str, Any]:
    return {
        "shared_spend_caps": [
            {
                "amount_usd": str(cap.amount_usd),
                "ad_ids": cap.ad_ids,
                "source_id": cap.source_id,
                "proposal_value": (
                    f"{cap.amount_usd}|{','.join(cap.ad_ids)}|"
                    f"{cap.effective_on.isoformat()}"
                ),
            }
            for cap in constraints.shared_spend_caps
        ],
        "minimum_confirmed_outcomes": constraints.minimum_confirmed_outcomes,
        "secondary_caps": [
            {
                "scope_id": cap.scope_id,
                "operator": cap.operator,
                "limit_pct": str(cap.limit_pct),
                "source_id": cap.source_id,
                "proposal_value": (
                    f"{cap.scope_id or '*'}|{cap.operator}|{cap.limit_pct}"
                ),
            }
            for cap in constraints.secondary_caps
        ],
        "minimum_allocations": [
            {
                "ad_id": minimum.key.ad_id,
                "scope_id": minimum.key.scope_id,
                "amount_usd": str(minimum.amount_usd),
                "source_id": minimum.source_id,
                "proposal_value": (
                    f"{minimum.key.ad_id}|{minimum.key.scope_id}|"
                    f"{minimum.amount_usd}"
                ),
            }
            for minimum in constraints.minimum_allocations
        ],
        "unit_contributions": [
            {
                "ad_id": term.ad_id,
                "scope_id": term.scope_id,
                "amount_usd": str(term.amount_usd),
                "before_incentive": term.before_incentive,
                "source_id": term.source_id,
                "proposal_value": (
                    f"{term.ad_id}|{term.scope_id or '*'}|{term.amount_usd}|"
                    f"{term.before_incentive}"
                ),
            }
            for term in constraints.unit_contributions
        ],
        "booking_required": constraints.fixed_booking_required,
        "forecast_requested": constraints.forecast_requested,
        "uncertainty_requested": constraints.uncertainty_requested,
        "aggregate_secondary": constraints.aggregate_secondary,
        "unresolved": [
            condition.code for condition in constraints.unresolved_conditions
        ],
    }


def _plan_source_ids(
    plan: DecisionPlan,
    constraints: ConstraintSpec,
) -> tuple[str, ...]:
    source_ids: set[str] = set()
    for allocation in plan.allocations:
        source_ids.update(allocation.source_ids)
    for candidate in plan.candidates:
        source_ids.update(candidate.supporting_source_ids)
    for check in plan.constraint_checks:
        source_ids.update(check.source_ids)
    for condition in plan.unresolved_conditions:
        source_ids.update(condition.source_ids)
    for cap in constraints.shared_spend_caps:
        source_ids.add(cap.source_id)
    for cap in constraints.secondary_caps:
        source_ids.add(cap.source_id)
    for minimum in constraints.minimum_allocations:
        source_ids.add(minimum.source_id)
    for contribution in constraints.unit_contributions:
        source_ids.add(contribution.source_id)
    return tuple(sorted(source_ids))


def _evidence_references(
    bundle: EvidenceBundle,
    source_ids: set[str],
) -> tuple[EvidenceReference, ...]:
    references = {
        reference.source_id: reference for reference in bundle.evidence_refs
    }
    return tuple(
        references[source_id]
        for source_id in sorted(source_ids)
        if source_id in references
    )


def _tool_call_conditions(
    records: tuple[ToolCallRecord, ...],
    case_id: str,
) -> tuple[UnresolvedCondition, ...]:
    return tuple(
        UnresolvedCondition(
            code="agent_tool_call_rejected",
            detail=f"Tool call {record.name!r} was rejected ({record.error_type}).",
            source_ids=(case_id,),
        )
        for record in records
        if not record.succeeded
    )


def _missing_interpretation_tools(
    interpretation: RequestInterpretation,
    records: tuple[ToolCallRecord, ...],
    case_id: str,
) -> tuple[UnresolvedCondition, ...]:
    successful = {record.name for record in records if record.succeeded}
    required = {
        "get_campaign_brief",
        "get_eligible_scopes",
        "get_historical_deliveries",
        "get_outcome_evidence",
        "get_secondary_evidence",
        "get_spending_and_capacity_limits",
        "reconstruct_metrics",
        "generate_deterministic_allocations",
        "validate_allocation_plan",
    }
    if interpretation.comparison_requirements:
        required.add("get_ab_comparisons")
    if interpretation.creative_inspection_requirements:
        if not {
            "get_creative_metadata",
            "get_video_segment_evidence",
        }.intersection(successful):
            required.add("get_creative_metadata")
    return tuple(
        UnresolvedCondition(
            code="required_evidence_tool_not_called",
            detail=f"Required interpretation tool {name!r} was not successfully called by the model.",
            source_ids=(case_id,),
        )
        for name in sorted(required - successful)
    )


def _deduplicate_conditions(
    conditions: list[UnresolvedCondition],
) -> tuple[UnresolvedCondition, ...]:
    unique: dict[tuple[str, str, tuple[str, ...]], UnresolvedCondition] = {}
    for condition in conditions:
        key = (condition.code, condition.detail, condition.source_ids)
        existing = unique.get(key)
        if existing is None or (condition.blocking and not existing.blocking):
            unique[key] = condition
    return tuple(unique.values())
