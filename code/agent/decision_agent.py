"""Core orchestration for request interpretation and deterministic decisions."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any, Literal

from code.engine.constraints import ConstraintExtractor, ConstraintSpec
from code.engine.contracts import (
    CandidateKey,
    DecisionPlan,
    Metric,
    UnresolvedCondition,
    ValidationResult,
    ValidationViolation,
)
from code.engine.reversal import DecisionReversalEngine, ReversalFinding
from code.models import CreativeMetadata, EvidenceBundle, EvidenceReference
from code.prompts.decision_agent import (
    DECISION_AGENT_SYSTEM_PROMPT,
    PLAN_REVIEW_SYSTEM_PROMPT,
)

from .contracts import ChatMessage
from .creative import (
    CachedVisualObservation,
    CreativeObservationCache,
    PreparedCreativeInputs,
    multimodal_content,
    prepare_creative_inputs,
    remember_visual_observations,
)
from .interpretation import (
    InterpretationError,
    PlanReview,
    RequestInterpretation,
    parse_plan_review,
    parse_request_interpretation,
)
from .output import (
    OutputContractError,
    _comparison_rows,
    assemble_decision_output,
)
from .provider import LLMClient, LLMError, StructuredResponseError
from .registry import ToolError, ToolRegistry
from .runtime import ToolCallRecord, ToolCallingAgent
from .trace import TraceWriter
from .usage import UsageSnapshot


class DecisionAgentError(RuntimeError):
    """The agent could not produce a safe structured decision result."""


_REGENERABLE_VALIDATION_CODES = frozenset(
    {
        "ad_not_client_owned",
        "ad_scope_spend_cap_exceeded",
        "aggregate_secondary_limit_failed",
        "allocation_provenance_incomplete",
        "allocation_source_unknown",
        "allocation_status_invalid",
        "booking_amount_not_exact",
        "booking_component_unknown",
        "booking_component_unexpected",
        "booking_projection_mismatch",
        "booking_provenance_incomplete",
        "booking_secondary_projection_missing",
        "budget_mismatch",
        "budget_reconciliation_failed",
        "candidate_missing",
        "candidate_scope_not_eligible",
        "candidate_unresolved",
        "currency_precision_invalid",
        "duplicate_allocation",
        "exclusive_booking_limit_exceeded",
        "minimum_allocation_not_met",
        "minimum_confirmed_outcomes_not_met",
        "metric_reconstruction_mismatch",
        "negative_allocation",
        "net_value_unavailable",
        "nonbooking_allocation",
        "nonpositive_net_value",
        "outcome_evidence_after_cutoff",
        "outcome_not_settled",
        "projected_outcome_calculation_mismatch",
        "projected_outcome_missing",
        "qualifying_outcome_not_confirmed",
        "remaining_capacity_exceeded",
        "request_budget_exceeded",
        "scope_not_eligible",
        "scope_not_in_case",
        "scope_spend_cap_exceeded",
        "secondary_evidence_after_cutoff",
        "secondary_cap_failed",
        "secondary_limit_failed",
        "secondary_metric_ambiguous",
        "secondary_metric_not_confirmed",
        "shared_spend_cap_exceeded",
        "unresolved_condition_with_spend",
    }
)
_EVIDENCE_REFRESH_VALIDATION_CODES = frozenset(
    {
        "ad_not_client_owned",
        "ad_scope_spend_cap_exceeded",
        "aggregate_secondary_limit_failed",
        "allocation_provenance_incomplete",
        "allocation_source_unknown",
        "candidate_missing",
        "candidate_scope_not_eligible",
        "candidate_unresolved",
        "minimum_confirmed_outcomes_not_met",
        "metric_reconstruction_mismatch",
        "outcome_evidence_after_cutoff",
        "outcome_not_settled",
        "qualifying_outcome_not_confirmed",
        "remaining_capacity_exceeded",
        "scope_not_eligible",
        "scope_not_in_case",
        "scope_spend_cap_exceeded",
        "secondary_cap_failed",
        "secondary_evidence_after_cutoff",
        "secondary_limit_failed",
        "secondary_metric_ambiguous",
        "secondary_metric_not_confirmed",
        "shared_spend_cap_exceeded",
    }
)


@dataclass(frozen=True, slots=True)
class DecisionResult:
    case_id: str
    interpretation: RequestInterpretation
    plan: DecisionPlan | None
    validation: ValidationResult
    plan_review: PlanReview
    evidence_references: tuple[EvidenceReference, ...]
    unresolved_conditions: tuple[UnresolvedCondition, ...]
    tool_calls: tuple[ToolCallRecord, ...]
    usage: UsageSnapshot
    status: Literal["validated", "fallback", "unresolved", "failed"] = "validated"
    fallback_used: bool = False
    repair_attempts: int = 0
    response_retries: int = 0
    validation_history: tuple[ValidationResult, ...] = ()
    incomplete_agentic_deliverables: tuple[str, ...] = ()
    failure_reason: str | None = None
    output_row: dict[str, str] | None = None
    reversal_findings: tuple[ReversalFinding, ...] = ()

    @property
    def actionable(self) -> bool:
        return self.status == "validated" and self.validation.valid and not any(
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
        max_repair_attempts: int = 2,
    ) -> None:
        if not 0 <= max_repair_attempts <= 5:
            raise ValueError("Repair attempts must be between 0 and 5.")
        self.client = client
        self.trace_writer = trace_writer
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_calls_per_response = max_tool_calls_per_response
        self.max_repair_attempts = max_repair_attempts
        self.creative_cache = CreativeObservationCache()

    def run(
        self,
        bundle: EvidenceBundle,
        registry: ToolRegistry,
    ) -> DecisionResult:
        if registry.case_id != bundle.request.case_id:
            raise DecisionAgentError(
                "The tool registry is bound to a different marketing request."
            )
        response_retries = 0
        retry_reason: str | None = None
        result: DecisionResult | None = None
        while True:
            try:
                result = self._run_once(
                    bundle,
                    registry,
                    retry_reason=retry_reason,
                )
                break
            except (StructuredResponseError, InterpretationError) as error:
                if response_retries >= self.max_repair_attempts:
                    retry_reason = type(error).__name__
                    break
                response_retries += 1
                retry_reason = type(error).__name__
                self._trace_event(
                    bundle.request.case_id,
                    "invalid_model_output",
                    result_summary={
                        "retry": response_retries,
                        "stage": "structured_response",
                    },
                    error_type=type(error).__name__,
                    attempt=response_retries,
                )
            except (LLMError, DecisionAgentError) as error:
                retry_reason = type(error).__name__
                self._trace_event(
                    bundle.request.case_id,
                    "agent_stage_failed",
                    result_summary={"stage": "agent_or_provider"},
                    error_type=type(error).__name__,
                )
                break

        if result is None:
            result = self._fallback_decision(
                bundle,
                registry,
                response_retries=response_retries,
                failure_reason=retry_reason or "agent_run_failed",
            )
        else:
            result = replace(result, response_retries=response_retries)
        verified = self._verify_and_repair(bundle, registry, result)
        if verified.plan is not None:
            reversal = DecisionReversalEngine().analyze(
                bundle,
                verified.interpretation.structured_constraints,
                verified.plan,
            )
            verified = replace(
                verified,
                reversal_findings=reversal.findings,
                unresolved_conditions=_deduplicate_conditions(
                    list(verified.unresolved_conditions)
                    + list(reversal.unresolved_conditions)
                ),
            )
            if reversal.findings or reversal.unresolved_conditions:
                self._trace_event(
                    bundle.request.case_id,
                    "decision_reversal_analysis_completed",
                    result_summary={
                        "hypothetical": True,
                        "finding_count": len(reversal.findings),
                        "unresolved_count": len(reversal.unresolved_conditions),
                        "decision_changes": sum(
                            finding.decision_changed is True
                            for finding in reversal.findings
                        ),
                    },
                    source_ids=tuple(
                        sorted(
                            {
                                source_id
                                for finding in reversal.findings
                                for source_id in finding.source_ids
                            }
                        )
                    ),
                )
        try:
            output_row = assemble_decision_output(verified, bundle)
        except OutputContractError as error:
            self._trace_event(
                bundle.request.case_id,
                "output_contract_failed",
                result_summary={"stage": "per_case_serialization"},
                error_type=type(error).__name__,
            )
            condition = UnresolvedCondition(
                code="output_contract_failed",
                detail=str(error),
                source_ids=(bundle.request.case_id,),
            )
            return replace(
                verified,
                status="unresolved",
                failure_reason="output_contract_failed",
                output_row=None,
                unresolved_conditions=_deduplicate_conditions(
                    verified.unresolved_conditions + (condition,)
                ),
            )
        return replace(verified, output_row=output_row)

    def _run_once(
        self,
        bundle: EvidenceBundle,
        registry: ToolRegistry,
        *,
        retry_reason: str | None = None,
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
        interpretation_messages = (
            ChatMessage("system", DECISION_AGENT_SYSTEM_PROMPT),
            ChatMessage(
                "user",
                _interpretation_input(bundle, constraints),
            ),
        )
        if retry_reason is not None:
            interpretation_messages += (
                ChatMessage(
                    "user",
                    "The previous structured response failed validation "
                    f"({retry_reason}). Return the complete required JSON object.",
                ),
            )
        interpretation_run = interpreter.run(
            request.case_id,
            registry,
            interpretation_messages,
            response_format={"type": "json_object"},
            allowed_tool_names=allowed_tool_names,
        )
        if not isinstance(interpretation_run.structured_response, dict):
            raise InterpretationError(
                "The model returned no structured interpretation."
            )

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

        creative_ad_ids = _creative_ad_ids(interpretation_run.tool_calls)
        visual_required = _requires_visual_inspection(request.question)
        prepared_visuals = PreparedCreativeInputs((), (), ())
        if visual_required:
            if not creative_ad_ids:
                creative_ad_ids = frozenset(
                    allocation.ad_id for allocation in plan.allocations
                )
            creative_metadata = []
            for ad_id in sorted(creative_ad_ids):
                execution = self._host_tool(
                    registry,
                    "get_creative_metadata",
                    {"ad_id": ad_id},
                    orchestration_calls,
                )
                if (
                    execution is not None
                    and isinstance(execution.result, CreativeMetadata)
                ):
                    creative_metadata.append(execution.result)
            if creative_metadata:
                prepared_visuals = prepare_creative_inputs(
                    tuple(creative_metadata),
                    bundle,
                    provider=self.client.provider.name,
                    model=self.client.config.model,
                    cache=self.creative_cache,
                    usage_tracker=self.client.usage_tracker,
                )
            if not prepared_visuals.assets and not prepared_visuals.cached_observations:
                prepared_visuals = replace(
                    prepared_visuals,
                    unresolved_conditions=prepared_visuals.unresolved_conditions
                    + (
                        UnresolvedCondition(
                            code="visual_creative_analysis_unavailable",
                            detail="The request requires visual inspection, but no supported supplied image or timestamped video frame was available.",
                            source_ids=(request.case_id,),
                        ),
                    ),
                )
            self._trace_event(
                request.case_id,
                "creative_assets_prepared",
                result_summary={
                    "image_or_frame_count": len(prepared_visuals.assets),
                    "cached_observation_count": len(
                        prepared_visuals.cached_observations
                    ),
                    "unresolved_count": len(
                        prepared_visuals.unresolved_conditions
                    ),
                    "references": tuple(
                        sorted(prepared_visuals.references)
                    ),
                },
                source_ids=tuple(
                    sorted(
                        {
                            source_id
                            for source_ids in prepared_visuals.references.values()
                            for source_id in source_ids
                        }
                    )
                ),
            )

        review_context = _plan_review_input(
            bundle,
            plan,
            validation,
            constraints,
            creative_ad_ids,
            include_comparisons=bool(interpretation.comparison_requirements),
            prepared_visuals=prepared_visuals,
        )
        review_content = (
            multimodal_content(review_context, prepared_visuals)
            if prepared_visuals.assets
            else review_context
        )
        review_run = self._tool_agent(max_tool_rounds=1).run(
            request.case_id,
            registry,
            (
                ChatMessage("system", PLAN_REVIEW_SYSTEM_PROMPT),
                ChatMessage(
                   "user",
                  review_content,
                ),
            ),
            response_format={"type": "json_object"},
            allowed_tool_names=frozenset(),
        )
        if not isinstance(review_run.structured_response, dict):
            raise InterpretationError("The model returned no structured plan review.")

        plan_source_ids = _plan_source_ids(plan, constraints)
        available_source_ids = (
            set(interpretation_run.source_ids)
            | set(plan_source_ids)
            | {request.case_id, request.campaign_id}
        )
        available_source_ids.update(
            source_id
            for comparison in _comparison_rows(bundle, constraints)
            for source_id in comparison["source_ids"]
        )
        available_source_ids.update(_creative_ad_ids(interpretation_run.tool_calls))
        available_source_ids.update(
            source_id
            for source_ids in prepared_visuals.references.values()
            for source_id in source_ids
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
            bundle=bundle,
            creative_ad_ids=creative_ad_ids,
            visual_asset_references=prepared_visuals.references,
            cached_creative_observations=prepared_visuals.cached_observations,
        )
        remember_visual_observations(
            prepared_visuals,
            review.creative_observations,
            provider=self.client.provider.name,
            model=self.client.config.model,
            cache=self.creative_cache,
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
        unresolved.extend(prepared_visuals.unresolved_conditions)
        unresolved.extend(_tool_call_conditions(tool_records, request.case_id))
        unresolved.extend(
            _missing_interpretation_tools(
                interpretation,
                interpretation_run.tool_calls,
                request.case_id,
                visual_required=visual_required,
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
        evidence_references = _evidence_references(
            bundle,
            {
                reference.source_id for reference in evidence_references
            }
            | {
                source_id
                for source_ids in prepared_visuals.references.values()
                for source_id in source_ids
            }
            | {
                source_id
                for recommendation in review.creative_recommendations
                for source_id in recommendation.source_ids
            }
            | {
                source_id
                for observation in review.creative_observations
                for source_id in observation.source_ids
            }
            | {
                source_id
                for hypothesis in review.creative_hypotheses
                for source_id in hypothesis.source_ids
            },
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

    def _verify_and_repair(
        self,
        bundle: EvidenceBundle,
        registry: ToolRegistry,
        result: DecisionResult,
    ) -> DecisionResult:
        if result.plan is None:
            return replace(result, status="failed", failure_reason="plan_unavailable")

        request = bundle.request
        records = list(result.tool_calls)
        plan = result.plan
        validation_history: list[ValidationResult] = []
        repair_attempts = 0
        failure_reason = result.failure_reason
        validation_execution = self._host_tool(
            registry,
            "validate_allocation_plan",
            {},
            records,
        )
        validation = (
            validation_execution.result
            if validation_execution is not None
            and isinstance(validation_execution.result, ValidationResult)
            else _failed_validation(
                request.case_id,
                "validator_execution_failed",
                "The independent validator did not produce a validation result.",
            )
        )
        validation_history.append(validation)
        if not validation.valid:
            self._trace_validation(
                request.case_id,
                validation,
                event_type="validation_failed",
                attempt=0,
            )

        while (
            not validation.valid
            and repair_attempts < self.max_repair_attempts
            and _can_regenerate_plan(validation)
        ):
            repair_attempts += 1
            self._trace_event(
                request.case_id,
                "validation_repair_started",
                result_summary={
                    "repair_attempt": repair_attempts,
                    "violation_codes": tuple(
                        violation.code for violation in validation.violations
                    ),
                    "strategy": (
                        "refresh_cutoff_bound_evidence_then_recompute"
                        if _needs_evidence_refresh(validation)
                        else "recompute_from_existing_structured_inputs"
                    ),
                    "corrected_interpretation_used": False,
                    "constraints_changed": False,
                    "cutoff_changed": False,
                },
                attempt=repair_attempts,
            )
            if _needs_evidence_refresh(validation):
                self._refresh_validation_evidence(
                    registry,
                    records,
                    attempt=repair_attempts,
                    plan=plan,
                )
            plan_execution = self._host_tool(
                registry,
                "generate_deterministic_allocations",
                {},
                records,
                attempt=repair_attempts,
            )
            if (
                plan_execution is None
                or not isinstance(plan_execution.result, DecisionPlan)
            ):
                failure_reason = "deterministic_repair_failed"
                break
            plan = plan_execution.result
            validation_execution = self._host_tool(
                registry,
                "validate_allocation_plan",
                {},
                records,
                attempt=repair_attempts,
            )
            validation = (
                validation_execution.result
                if validation_execution is not None
                and isinstance(validation_execution.result, ValidationResult)
                else _failed_validation(
                    request.case_id,
                    "validator_execution_failed",
                    "The independent validator did not produce a result after repair.",
                )
            )
            validation_history.append(validation)
            self._trace_validation(
                request.case_id,
                validation,
                event_type=(
                    "validation_repair_succeeded"
                    if validation.valid
                    else "validation_repair_failed"
                ),
                attempt=repair_attempts,
            )

        review = result.plan_review
        fallback_used = result.fallback_used
        incomplete = list(result.incomplete_agentic_deliverables)
        if repair_attempts:
            try:
                review, fresh_review_calls = self._review_repaired_plan(
                    bundle,
                    registry,
                    plan,
                    validation,
                    result,
                    records,
                )
                records.extend(fresh_review_calls)
                self._trace_event(
                    request.case_id,
                    "repaired_plan_review_completed",
                    result_summary={"completed": review.completed},
                    source_ids=review.evidence_references,
                    validation=validation,
                    attempt=repair_attempts,
                )
            except (LLMError, StructuredResponseError, InterpretationError) as error:
                fallback_used = True
                if validation.valid:
                    failure_reason = failure_reason or "repaired_plan_review_failed"
                review = replace(
                    review,
                    summary="The repaired deterministic plan could not be reviewed.",
                    completed=False,
                    unresolved_conditions=review.unresolved_conditions
                    + (
                        UnresolvedCondition(
                            code="repaired_plan_review_unavailable",
                            detail=f"The fresh review failed with {type(error).__name__}; the prior review was not reused.",
                            source_ids=(request.case_id,),
                        ),
                    ),
                )
                self._trace_event(
                    request.case_id,
                    "repaired_plan_review_failed",
                    result_summary={"completed": False},
                    error_type=type(error).__name__,
                    attempt=repair_attempts,
                )

        unresolved = [
            condition
            for condition in result.unresolved_conditions
            if condition not in result.plan.unresolved_conditions
            and condition not in result.plan_review.unresolved_conditions
            and condition.code != "plan_review_observation"
            and not (
                validation.valid
                and (
                    condition.code.startswith("validator_")
                    or condition.code == "plan_validation_failed"
                )
            )
        ]
        unresolved.extend(plan.unresolved_conditions)
        unresolved.extend(review.unresolved_conditions)
        unresolved.extend(
            UnresolvedCondition(
                code="plan_review_observation",
                detail=detail,
                source_ids=(request.case_id,),
                blocking=False,
            )
            for detail in review.observations
        )
        unresolved.extend(
            _tool_call_conditions(
                tuple(records[len(result.tool_calls) :]),
                request.case_id,
            )
        )
        if repair_attempts:
            unresolved.append(
                UnresolvedCondition(
                    code="plan_repaired_after_validation_failure",
                    detail=f"The deterministic plan was regenerated {repair_attempts} time(s) after validation failed.",
                    source_ids=(request.case_id,),
                    blocking=False,
                )
            )
        if result.response_retries:
            unresolved.append(
                UnresolvedCondition(
                    code="invalid_model_output_recovered",
                    detail=f"Structured model output required {result.response_retries} bounded retry attempt(s).",
                    source_ids=(request.case_id,),
                    blocking=False,
                )
            )
        if not validation.valid:
            if not _can_regenerate_plan(validation):
                self._trace_event(
                    request.case_id,
                    "validation_repair_not_attempted",
                    result_summary={
                        "violation_codes": tuple(
                            violation.code for violation in validation.violations
                        ),
                        "reason": "violations_are_not_safely_regenerable",
                        "corrected_interpretation_used": False,
                        "constraints_changed": False,
                        "cutoff_changed": False,
                    },
                )
            elif self.max_repair_attempts == 0:
                self._trace_event(
                    request.case_id,
                    "validation_repair_not_attempted",
                    result_summary={
                        "violation_codes": tuple(
                            violation.code for violation in validation.violations
                        ),
                        "reason": "repair_limit_is_zero",
                        "corrected_interpretation_used": False,
                        "constraints_changed": False,
                        "cutoff_changed": False,
                    },
                )
            if not _can_regenerate_plan(validation):
                failure_reason = failure_reason or (
                    "validation_violations_not_safely_repairable"
                )
            elif repair_attempts >= self.max_repair_attempts:
                failure_reason = failure_reason or (
                    "maximum_validation_repairs_exhausted"
                )
            else:
                failure_reason = failure_reason or "deterministic_repair_failed"
            unresolved.extend(
                UnresolvedCondition(
                    code=f"validator_{violation.code}",
                    detail=violation.detail,
                    source_ids=violation.source_ids,
                )
                for violation in validation.violations
            )
            unresolved.append(
                UnresolvedCondition(
                    code="plan_validation_failed",
                    detail="The plan remains invalid after bounded deterministic repair.",
                    source_ids=(request.case_id,),
                )
            )

        if any(
            condition.code == "required_evidence_tool_not_called"
            for condition in result.unresolved_conditions
        ):
            fallback_used = True
            incomplete.append("model_required_evidence_tool_selection")
        if repair_attempts:
            if not review.completed:
                fallback_used = True
                incomplete.append("model_review_of_repaired_plan")
        if fallback_used:
            unresolved.append(
                UnresolvedCondition(
                    code="agent_fallback_used",
                    detail="One or more agentic deliverables remain incomplete; deterministic validation remains authoritative.",
                    source_ids=(request.case_id,),
                )
            )
        if not validation.valid:
            status: Literal["validated", "fallback", "unresolved", "failed"] = (
                "unresolved"
            )
        elif fallback_used:
            status = "fallback"
        elif any(condition.blocking for condition in unresolved):
            status = "unresolved"
        else:
            status = "validated"

        source_ids = {
            reference.source_id for reference in result.evidence_references
        }
        source_ids.update(
            _plan_source_ids(plan, result.interpretation.structured_constraints)
        )
        source_ids.update(
            source_id
            for record in records
            for source_id in record.source_ids
        )
        source_ids.update(review.evidence_references)
        updated = replace(
            result,
            plan=plan,
            validation=validation,
            plan_review=review,
            evidence_references=_evidence_references(bundle, source_ids),
            unresolved_conditions=_deduplicate_conditions(unresolved),
            tool_calls=tuple(records),
            usage=self.client.usage_tracker.snapshot(request.case_id),
            status=status,
            fallback_used=fallback_used,
            repair_attempts=repair_attempts,
            validation_history=tuple(validation_history),
            incomplete_agentic_deliverables=tuple(dict.fromkeys(incomplete)),
            failure_reason=failure_reason,
        )
        self._trace_event(
            request.case_id,
            "decision_completed",
            result_summary={
                "status": updated.status,
                "fallback_used": updated.fallback_used,
                "repair_attempts": updated.repair_attempts,
                "response_retries": updated.response_retries,
                "incomplete_agentic_deliverables": (
                    updated.incomplete_agentic_deliverables
                ),
                "failure_reason": updated.failure_reason,
            },
            source_ids=tuple(sorted(source_ids)),
            validation=validation,
            attempt=repair_attempts,
        )
        return updated

    def _review_repaired_plan(
        self,
        bundle: EvidenceBundle,
        registry: ToolRegistry,
        plan: DecisionPlan,
        validation: ValidationResult,
        previous_result: DecisionResult,
        records: list[ToolCallRecord],
    ) -> tuple[PlanReview, tuple[ToolCallRecord, ...]]:
        constraints = previous_result.interpretation.structured_constraints
        creative_ad_ids = _creative_ad_ids(records)
        cached_visual_observations = tuple(
            CachedVisualObservation(
                item.ad_variant_id,
                item.asset_reference,
                item.timestamp,
                item.source_ids,
                item.observation,
            )
            for item in previous_result.plan_review.creative_observations
        )
        visual_references = {
            item.reference_label: item.source_ids
            for item in cached_visual_observations
        }
        review_run = self._tool_agent(max_tool_rounds=1).run(
            bundle.request.case_id,
            registry,
            (
                ChatMessage("system", PLAN_REVIEW_SYSTEM_PROMPT),
                ChatMessage(
                    "user",
                    _plan_review_input(
                        bundle,
                        plan,
                        validation,
                        constraints,
                        creative_ad_ids,
                        include_comparisons=bool(
                            previous_result.interpretation.comparison_requirements
                        ),
                        cached_creative_observations=(
                            cached_visual_observations
                        ),
                    ),
                ),
            ),
            response_format={"type": "json_object"},
            allowed_tool_names=frozenset(),
        )
        if not isinstance(review_run.structured_response, dict):
            raise InterpretationError(
                "The repaired plan received no structured model review."
            )
        valid_source_ids = {
            reference.source_id
            for reference in previous_result.evidence_references
        }
        valid_source_ids.update(_plan_source_ids(plan, constraints))
        valid_source_ids.update(
            source_id for record in records for source_id in record.source_ids
        )
        valid_source_ids.update(
            source_id
            for comparison in _comparison_rows(bundle, constraints)
            for source_id in comparison["source_ids"]
        )
        valid_source_ids.update(
            (bundle.request.case_id, bundle.request.campaign_id)
        )
        review = parse_plan_review(
            review_run.structured_response,
            expected_rejected_candidates=frozenset(
                CandidateKey(candidate.key.ad_id, candidate.key.scope_id)
                for candidate in plan.candidates
                if candidate.ad_source == "campaign" and not candidate.can_allocate
            ),
            valid_source_ids=frozenset(valid_source_ids),
            case_id=bundle.request.case_id,
            bundle=bundle,
            creative_ad_ids=creative_ad_ids,
            visual_asset_references=visual_references,
            cached_creative_observations=cached_visual_observations,
        )
        return review, review_run.tool_calls

    def _fallback_decision(
        self,
        bundle: EvidenceBundle,
        registry: ToolRegistry,
        *,
        response_retries: int,
        failure_reason: str,
    ) -> DecisionResult:
        request = bundle.request
        constraints = ConstraintExtractor().extract(bundle)
        records: list[ToolCallRecord] = []
        source_ids: set[str] = set()
        for name in (
            "get_campaign_brief",
            "get_eligible_scopes",
            "get_historical_deliveries",
            "get_spending_and_capacity_limits",
        ):
            execution = self._host_tool(registry, name, {}, records)
            if execution is None:
                continue
            source_ids.update(execution.source_ids)
            if name == "get_historical_deliveries":
                delivery_ids = [
                    delivery.delivery_id for delivery in execution.result
                ]
                for report_tool in (
                    "get_outcome_evidence",
                    "get_secondary_evidence",
                ):
                    report_execution = self._host_tool(
                        registry,
                        report_tool,
                        {"delivery_ids": delivery_ids},
                        records,
                    )
                    if report_execution is not None:
                        source_ids.update(report_execution.source_ids)

        interpretation = _fallback_interpretation(
            bundle,
            constraints,
            source_ids,
        )
        plan_execution = self._host_tool(
            registry,
            "generate_deterministic_allocations",
            {},
            records,
        )
        plan = (
            plan_execution.result
            if plan_execution is not None
            and isinstance(plan_execution.result, DecisionPlan)
            else None
        )
        validation_execution = (
            self._host_tool(
                registry,
                "validate_allocation_plan",
                {},
                records,
            )
            if plan is not None
            else None
        )
        validation = (
            validation_execution.result
            if validation_execution is not None
            and isinstance(validation_execution.result, ValidationResult)
            else _failed_validation(
                request.case_id,
                "plan_unavailable",
                "The deterministic fallback did not produce a validated plan.",
            )
        )
        if plan is not None:
            source_ids.update(_plan_source_ids(plan, constraints))
        source_ids.update(
            source_id
            for record in records
            for source_id in record.source_ids
        )
        unresolved = [
            *constraints.unresolved_conditions,
            *interpretation.unresolved_conditions,
            *_tool_call_conditions(tuple(records), request.case_id),
            UnresolvedCondition(
                code="agent_fallback_used",
                detail=f"Agent orchestration was incomplete ({failure_reason}); only deterministic tools were used for the plan.",
                source_ids=(request.case_id,),
            ),
        ]
        if plan is not None:
            unresolved.extend(plan.unresolved_conditions)
        if not validation.valid:
            unresolved.extend(
                UnresolvedCondition(
                    code=f"validator_{violation.code}",
                    detail=violation.detail,
                    source_ids=violation.source_ids,
                )
                for violation in validation.violations
            )
        status: Literal["validated", "fallback", "unresolved", "failed"]
        if plan is None:
            status = "failed"
        elif not validation.valid:
            status = "unresolved"
        else:
            status = "fallback"
        result = DecisionResult(
            case_id=request.case_id,
            interpretation=interpretation,
            plan=plan,
            validation=validation,
            plan_review=_fallback_review(request.case_id, failure_reason),
            evidence_references=_evidence_references(bundle, source_ids),
            unresolved_conditions=_deduplicate_conditions(unresolved),
            tool_calls=tuple(records),
            usage=self.client.usage_tracker.snapshot(request.case_id),
            status=status,
            fallback_used=True,
            response_retries=response_retries,
            validation_history=(validation,) if plan is not None else (),
            incomplete_agentic_deliverables=tuple(
                [
                    "model_request_interpretation",
                    "model_evidence_tool_selection",
                    "model_plan_review",
                ]
                + (
                    ["deterministic_allocation_plan", "plan_validation"]
                    if plan is None
                    else []
                )
            ),
            failure_reason=failure_reason,
        )
        self._trace_event(
            request.case_id,
            "decision_failed" if plan is None else "deterministic_fallback_selected",
            result_summary={
                "status": result.status,
                "failure_reason": failure_reason,
                "validation_valid": validation.valid,
            },
            source_ids=tuple(sorted(source_ids)),
            validation=validation,
        )
        return result

    def _host_tool(
        self,
        registry: ToolRegistry,
        name: str,
        arguments: dict[str, Any],
        records: list[ToolCallRecord],
        *,
        attempt: int | None = None,
    ) -> Any | None:
        call_id = f"orchestrator-{len(records) + 1}"
        try:
            execution = registry.execute(name, arguments)
        except ToolError as error:
            records.append(
                ToolCallRecord(
                    call_id=call_id,
                    name=name,
                    arguments={},
                    succeeded=False,
                    error_type=type(error).__name__,
                    initiated_by="orchestrator",
                )
            )
            self._trace_event(
                registry.case_id,
                "orchestrator_tool_rejected",
                tool_name=name,
                arguments={"validated": False, "values": arguments},
                error_type=type(error).__name__,
                attempt=attempt,
            )
            return None
        records.append(
            ToolCallRecord(
                call_id=call_id,
                name=execution.name,
                arguments=execution.arguments,
                succeeded=True,
                source_ids=execution.source_ids,
                initiated_by="orchestrator",
            )
        )
        self._trace_event(
            registry.case_id,
            "orchestrator_tool_completed",
            tool_name=execution.name,
            arguments={"validated": True, "values": execution.arguments},
            result_summary=execution.summary,
            source_ids=execution.source_ids,
            attempt=attempt,
        )
        return execution

    def _refresh_validation_evidence(
        self,
        registry: ToolRegistry,
        records: list[ToolCallRecord],
        *,
        attempt: int,
        plan: DecisionPlan,
    ) -> None:
        self._host_tool(
            registry,
            "get_campaign_brief",
            {},
            records,
            attempt=attempt,
        )
        self._host_tool(
            registry,
            "get_eligible_scopes",
            {},
            records,
            attempt=attempt,
        )
        for ad_id in sorted({allocation.ad_id for allocation in plan.allocations}):
            self._host_tool(
                registry,
                "get_ad_metadata",
                {"ad_id": ad_id},
                records,
                attempt=attempt,
            )
        deliveries = self._host_tool(
            registry,
            "get_historical_deliveries",
            {},
            records,
            attempt=attempt,
        )
        delivery_ids = (
            [delivery.delivery_id for delivery in deliveries.result]
            if deliveries is not None
            else []
        )
        for tool_name, arguments in (
            ("get_outcome_evidence", {"delivery_ids": delivery_ids}),
            ("get_secondary_evidence", {"delivery_ids": delivery_ids}),
            ("get_spending_and_capacity_limits", {}),
        ):
            self._host_tool(
                registry,
                tool_name,
                arguments,
                records,
                attempt=attempt,
            )

    def _trace_validation(
        self,
        case_id: str,
        validation: ValidationResult,
        *,
        event_type: str,
        attempt: int,
    ) -> None:
        self._trace_event(
            case_id,
            event_type,
            result_summary={
                "valid": validation.valid,
                "violation_codes": tuple(
                    violation.code for violation in validation.violations
                ),
            },
            source_ids=tuple(
                sorted(
                    {
                        source_id
                        for violation in validation.violations
                        for source_id in violation.source_ids
                    }
                )
            ),
            validation=validation,
            attempt=attempt,
        )

    def _trace_event(
        self,
        case_id: str,
        event_type: str,
        *,
        tool_name: str | None = None,
        arguments: Any = None,
        result_summary: Any = None,
        source_ids: tuple[str, ...] = (),
        validation: ValidationResult | None = None,
        error_type: str | None = None,
        attempt: int | None = None,
    ) -> None:
        if self.trace_writer is None:
            return
        try:
            usage = self.client.usage_tracker.snapshot(case_id)
        except KeyError:
            usage = None
        self.trace_writer.write(
            case_id=case_id,
            model_identifier=f"{self.client.provider.name}/{self.client.config.model}",
            event_type=event_type,
            tool_name=tool_name,
            arguments=arguments,
            result_summary=result_summary,
            source_ids=source_ids,
            validation=validation,
            error={"error_type": error_type} if error_type else None,
            retries=usage.retries if usage is not None else 0,
            usage=usage,
            latency_ms=usage.latency_ms if usage is not None else None,
            attempt=attempt,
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

    def _execute_plan_tool(
        self,
        registry: ToolRegistry,
        name: str,
        records: list[ToolCallRecord],
    ) -> DecisionPlan:
        execution = self._host_tool(registry, name, {}, records)
        if execution is None:
            raise DecisionAgentError(
                "The deterministic allocation tool could not complete."
            )
        if not isinstance(execution.result, DecisionPlan):
            raise DecisionAgentError(
                "The deterministic allocation tool returned an unexpected result."
            )
        return execution.result

    def _execute_validation_tool(
        self,
        registry: ToolRegistry,
        records: list[ToolCallRecord],
    ) -> ValidationResult:
        execution = self._host_tool(
            registry,
            "validate_allocation_plan",
            {},
            records,
        )
        if execution is None:
            raise DecisionAgentError(
                "The independent plan validator could not complete."
            )
        if not isinstance(execution.result, ValidationResult):
            raise DecisionAgentError(
                "The independent validator returned an unexpected result."
            )
        return execution.result


def _can_regenerate_plan(validation: ValidationResult) -> bool:
    codes = {violation.code for violation in validation.violations}
    return bool(codes) and codes.issubset(_REGENERABLE_VALIDATION_CODES)


def _needs_evidence_refresh(validation: ValidationResult) -> bool:
    return any(
        violation.code in _EVIDENCE_REFRESH_VALIDATION_CODES
        for violation in validation.violations
    )


def _failed_validation(
    case_id: str,
    code: str,
    detail: str,
) -> ValidationResult:
    return ValidationResult(
        valid=False,
        violations=(ValidationViolation(code, detail, (case_id,)),),
    )


def _fallback_interpretation(
    bundle: EvidenceBundle,
    constraints: ConstraintSpec,
    source_ids: set[str],
) -> RequestInterpretation:
    request = bundle.request
    valid_source_ids = {reference.source_id for reference in bundle.evidence_refs}
    return RequestInterpretation(
        case_id=request.case_id,
        requested_objective=request.objective,
        qualifying_outcome=request.success_event,
        required_metrics=(
            request.success_event,
            request.secondary_metric,
            "spend",
            "cost_per_qualifying_outcome",
        ),
        relevant_scope_ids=tuple(
            sorted(scope.scope_id for scope in bundle.scopes if scope.eligible is True)
        ),
        candidate_filters=(),
        additional_question_constraints=(),
        comparison_requirements=(),
        creative_inspection_requirements=(),
        forecast_requirements=(),
        sensitivity_requirements=(),
        required_evidence=(
            "campaign_brief",
            "eligible_scopes",
            "deliveries",
            "outcomes",
            "secondary_metrics",
            "spending_limits",
        ),
        required_deliverables=(),
        evidence_references=tuple(sorted(source_ids & valid_source_ids)),
        unresolved_ambiguities=("Model request interpretation was unavailable.",),
        structured_constraints=constraints,
        unresolved_conditions=(
            UnresolvedCondition(
                code="model_interpretation_unavailable",
                detail="Only the structured request and deterministic constraints were used because model interpretation was unavailable.",
                source_ids=(request.case_id,),
            ),
        ),
    )


def _fallback_review(case_id: str, reason: str) -> PlanReview:
    return PlanReview(
        summary=f"Model plan review was not completed ({reason}).",
        reviewed_rejected_candidates=(),
        observations=(),
        evidence_references=(),
        unresolved_conditions=(
            UnresolvedCondition(
                code="model_plan_review_unavailable",
                detail="Rejected-candidate review and other agentic deliverables remain incomplete.",
                source_ids=(case_id,),
            ),
        ),
        completed=False,
    )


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
    constraints: ConstraintSpec,
    creative_ad_ids: frozenset[str],
    *,
    include_comparisons: bool,
    prepared_visuals: PreparedCreativeInputs | None = None,
    cached_creative_observations: tuple[CachedVisualObservation, ...] = (),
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
    comparisons = (
        _comparison_rows(bundle, constraints) if include_comparisons else []
    )
    creative_metadata = [
        {
            "ad_id": ad.ad_id,
            "ad_copy": ad.ad_copy,
            "cta": ad.cta,
            "source_id": ad.ad_id,
        }
        for ad in bundle.client.ads + bundle.peers.ads
        if ad.ad_id in creative_ad_ids
    ]
    visual_manifest = (
        [
            {
                "ad_variant_id": asset.ad_variant_id,
                "asset_reference": asset.asset_reference,
                "timestamp": asset.timestamp,
                "source_ids": asset.source_ids,
            }
            for asset in prepared_visuals.assets
        ]
        if prepared_visuals is not None
        else []
    )
    cached_observations = [
        {
            "ad_variant_id": item.ad_variant_id,
            "asset_reference": item.asset_reference,
            "timestamp": item.timestamp,
            "observation": item.observation,
            "source_ids": item.source_ids,
        }
        for item in (
            prepared_visuals.cached_observations
            if prepared_visuals is not None
            else cached_creative_observations
        )
    ]
    review_context = {
        "case_id": bundle.request.case_id,
        "as_of": bundle.request.as_of.isoformat(),
        "request": {
            "question": bundle.request.question,
            "objective": bundle.request.objective,
            "success_event": bundle.request.success_event,
            "secondary_metric": bundle.request.secondary_metric,
            "secondary_operator": bundle.request.secondary_operator,
            "secondary_limit_pct": str(bundle.request.secondary_limit_pct),
        },
        "comparison_evidence": comparisons,
        "retrieved_creative_text": creative_metadata,
        "visual_asset_manifest": visual_manifest,
        "cached_visual_observations": cached_observations,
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
            "experiment_proposals",
            "creative_recommendations",
            "creative_observations",
            "creative_hypotheses",
        ],
        "instructions": [
            "List every rejected client candidate in reviewed_rejected_candidates using its exact ad_id and scope_id.",
            "Cite only source IDs shown in this plan or returned by a prior tool.",
            "Do not return allocation, budget, or constraint values beyond the supplied plan.",
            "Describe existing comparisons only as observations; do not claim causation.",
            "Only propose an experiment if the request asks for one. It must have exactly two arms, one varied element, held-fixed variables, the exact success_event, and the secondary metric with its exact operator and limit as a guardrail. The decision_rule must name both. Include an exact source_quote from the request question and valid source_ids.",
            "Do not invent experiment costs, fees, or deadlines. The host will add only values parsed from explicit request text.",
            "For attached images and timestamped frames, report only directly visible observations with the exact asset_reference and timestamp in creative_observations. Put interpretation or expected effects only in creative_hypotheses, never present them as evidence or causal findings. Cite every visual claim with the supplied source_ids.",
            "Creative recommendations may address retrieved copy/CTA or an observed visual asset; visual references must exactly match an observed asset_reference and timestamp. Include an exact source_quote from the request. Never invent visual details.",
            "Return empty arrays for unsupported or unrequested deliverables.",
        ],
    }
    return json.dumps(
        review_context,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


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


def _creative_ad_ids(records: tuple[ToolCallRecord, ...] | list[ToolCallRecord]) -> frozenset[str]:
    return frozenset(
        record.arguments["ad_id"]
        for record in records
        if record.succeeded
        and record.name == "get_creative_metadata"
        and isinstance(record.arguments.get("ad_id"), str)
    )


def _requires_visual_inspection(question: str) -> bool:
    text = question.casefold()
    return any(
        marker in text
        for marker in (
            "inspect creative",
            "review creative",
            "analyze creative",
            "analyse creative",
            "creative inspection",
            "creative review",
            "creative analysis",
            "inspect the image",
            "review the image",
            "analyze the image",
            "analyse the image",
            "inspect the video",
            "review the video",
            "analyze the video",
            "analyse the video",
            "inspect this image",
            "review this image",
            "analyze this image",
            "inspect this video",
            "review this video",
            "analyze this video",
            "what is visible",
            "what's visible",
            "what is shown",
            "visual recommendation",
            "visual analysis",
            "creative recommendation",
            "creative feedback",
            "opening shot",
            "opening-shot",
        )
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
    *,
    visual_required: bool = False,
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
    if visual_required:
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
