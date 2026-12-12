"""Mock-provider tests for structured DecisionAgent orchestration."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

from code.agent import (
    ChatResponse,
    DecisionAgent,
    LLMClient,
    MockProvider,
    ProviderConfig,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ToolCall,
    TraceWriter,
    UsageTracker,
    build_case_tool_registry,
)
from code.agent.contracts import ProviderUsage
from code.agent.interpretation import ExperimentProposal, parse_plan_review
from code.agent.output import (
    OutputContractError,
    assemble_decision_output,
    validate_output_row,
)
from code.engine import BudgetAllocator, CandidateBuilder, ConstraintExtractor
from code.tools import AgentTools, CampaignRepository


ROOT = Path(__file__).resolve().parents[2]


def _config() -> ProviderConfig:
    return ProviderConfig(
        provider="openai-compatible",
        model="mock-decision-model",
        base_url="https://provider.invalid/v1",
        api_key_env="OPENAI_API_KEY",
        timeout_seconds=2.0,
        max_retries=0,
        retry_backoff_seconds=0,
        max_tokens=1024,
        estimate_missing_tokens=True,
    )


def _call(call_id: str, name: str, arguments: dict[str, Any] | None = None) -> ToolCall:
    return ToolCall(call_id, name, arguments or {})


def _tool_response(*calls: ToolCall) -> ChatResponse:
    return ChatResponse(
        None,
        tool_calls=tuple(calls),
        usage=ProviderUsage(input_tokens=20, output_tokens=8),
    )


class DecisionAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repository = CampaignRepository(ROOT)
        self.addCleanup(self.repository.close)
        self.tools = AgentTools(self.repository)
        self.request = self.repository.get_sample_requests()[0]
        self.bundle = self.tools.build_evidence_bundle(self.request.case_id, "sample")
        self.registry = build_case_tool_registry(self.bundle, self.tools)
        self.eligible_scopes = tuple(
            scope for scope in self.bundle.scopes if scope.eligible is True
        )
        self.client_ads = tuple(
            ad
            for ad in self.bundle.client.ads
            if ad.ad_source == "campaign"
            and ad.campaign_id == self.request.campaign_id
        )
        self.delivery_ids = [
            item.delivery_id for item in self.bundle.client.deliveries
        ]

    def _interpretation(self, **overrides: Any) -> dict[str, Any]:
        interpretation = {
            "requested_objective": self.request.objective,
            "qualifying_outcome": self.request.success_event,
            "required_metrics": [
                self.request.success_event,
                self.request.secondary_metric,
                "spend",
                "cost_per_qualifying_outcome",
            ],
            "relevant_scope_ids": [scope.scope_id for scope in self.eligible_scopes],
            "candidate_filters": [],
            "additional_question_constraints": [],
            "comparison_requirements": [],
            "creative_inspection_requirements": [],
            "forecast_requirements": [],
            "sensitivity_requirements": [],
            "required_evidence": [
                "campaign_brief",
                "eligible_scopes",
                "deliveries",
                "outcomes",
                "secondary_metrics",
                "spending_limits",
            ],
            "required_deliverables": ["allocation_plan", "evidence_summary"],
            "evidence_references": [
                self.request.campaign_id,
                *(scope.scope_id for scope in self.eligible_scopes[:1]),
                *(self.delivery_ids[:1]),
            ],
            "unresolved_ambiguities": [],
        }
        interpretation.update(overrides)
        return interpretation

    def _rejected_candidates(self) -> list[dict[str, str]]:
        constraints = ConstraintExtractor().extract(self.bundle)
        candidates = CandidateBuilder().build(self.bundle, constraints)
        plan = BudgetAllocator().allocate(self.bundle, constraints, candidates)
        return [
            {"ad_id": candidate.key.ad_id, "scope_id": candidate.key.scope_id}
            for candidate in plan.candidates
            if candidate.ad_source == "campaign" and not candidate.can_allocate
        ]

    def _responses(
        self,
        *,
        interpretation: dict[str, Any] | None = None,
        review: dict[str, Any] | None = None,
        malicious_calls: tuple[ToolCall, ...] = (),
    ) -> list[ChatResponse]:
        first_ad = self.client_ads[0]
        first_scope = self.eligible_scopes[0]
        calls = [
            _tool_response(
                *(
                    malicious_calls
                    + (
                        _call("brief", "get_campaign_brief"),
                        _call("scopes", "get_eligible_scopes"),
                    )
                )
            ),
            _tool_response(
                _call("deliveries", "get_historical_deliveries"),
                _call(
                    "outcomes",
                    "get_outcome_evidence",
                    {"delivery_ids": self.delivery_ids},
                ),
                _call(
                    "secondary",
                    "get_secondary_evidence",
                    {"delivery_ids": self.delivery_ids},
                ),
                _call("limits", "get_spending_and_capacity_limits"),
            ),
            _tool_response(
                _call(
                    "metrics",
                    "reconstruct_metrics",
                    {"ad_id": first_ad.ad_id, "scope_id": first_scope.scope_id},
                ),
                _call("allocation", "generate_deterministic_allocations"),
            ),
            _tool_response(_call("validation", "validate_allocation_plan")),
            ChatResponse(
                json.dumps(interpretation or self._interpretation()),
                usage=ProviderUsage(input_tokens=30, output_tokens=20),
            ),
        ]
        review_payload = review or {
            "summary": "Reviewed the deterministic allocation and its rejected candidates.",
            "reviewed_rejected_candidates": self._rejected_candidates(),
            "observations": [],
            "evidence_references": [
                self.request.campaign_id,
                *(scope.scope_id for scope in self.eligible_scopes[:1]),
            ],
        }
        calls.append(
            ChatResponse(
                json.dumps(review_payload),
                usage=ProviderUsage(input_tokens=25, output_tokens=12),
            )
        )
        return calls

    def _run(
        self,
        *,
        trace_writer: TraceWriter | None = None,
        interpretation: dict[str, Any] | None = None,
        review: dict[str, Any] | None = None,
        malicious_calls: tuple[ToolCall, ...] = (),
    ) -> tuple[Any, MockProvider]:
        provider = MockProvider(
            self._responses(
                interpretation=interpretation,
                review=review,
                malicious_calls=malicious_calls,
            )
        )
        client = LLMClient(provider, _config(), UsageTracker())
        result = DecisionAgent(client, trace_writer=trace_writer).run(
            self.bundle,
            self.registry,
        )
        return result, provider

    def _run_provider(
        self,
        provider: MockProvider,
        *,
        config: ProviderConfig | None = None,
        trace_writer: TraceWriter | None = None,
        max_repair_attempts: int = 2,
        max_tool_calls_per_response: int = 16,
    ) -> Any:
        client = LLMClient(provider, config or _config(), UsageTracker())
        agent = DecisionAgent(
            client,
            trace_writer=trace_writer,
            max_repair_attempts=max_repair_attempts,
            max_tool_calls_per_response=max_tool_calls_per_response,
        )
        return agent.run(self.bundle, self.registry)

    def _good_and_invalid_plan(self) -> tuple[Any, Any]:
        constraints = ConstraintExtractor().extract(self.bundle)
        candidates = CandidateBuilder().build(self.bundle, constraints)
        good_plan = BudgetAllocator().allocate(
            self.bundle,
            constraints,
            candidates,
        )
        self.assertTrue(good_plan.allocations)
        first_allocation = replace(good_plan.allocations[0], source_ids=())
        invalid_plan = replace(
            good_plan,
            allocations=(first_allocation, *good_plan.allocations[1:]),
        )
        return good_plan, invalid_plan

    def test_end_to_end_interpretation_tool_selection_plan_and_validation(self) -> None:
        result, provider = self._run()

        self.assertEqual(result.case_id, self.request.case_id)
        self.assertEqual(result.interpretation.requested_objective, self.request.objective)
        self.assertEqual(
            result.interpretation.qualifying_outcome,
            self.request.success_event,
        )
        self.assertTrue(result.validation.valid, result.validation.violations)
        self.assertEqual(result.plan, self.registry.decision_plan())
        self.assertTrue(result.plan_review.summary)
        self.assertTrue(result.actionable, result.unresolved_conditions)

        model_tool_names = {
            call.name
            for call in result.tool_calls
            if call.initiated_by == "model" and call.succeeded
        }
        self.assertTrue(
            {
                "get_campaign_brief",
                "get_eligible_scopes",
                "get_historical_deliveries",
                "reconstruct_metrics",
                "generate_deterministic_allocations",
                "validate_allocation_plan",
            }.issubset(model_tool_names)
        )
        self.assertNotIn(
            "build_evidence_bundle",
            {
                tool["function"]["name"]
                for tool in provider.requests[0].tools
            },
        )
        self.assertTrue(result.evidence_references)
        self.assertTrue(
            all(
                reference.source_id
                in {item.source_id for item in self.bundle.evidence_refs}
                for reference in result.evidence_references
            )
        )

    def test_output_row_matches_contract_and_analyzes_comparison_descriptively(self) -> None:
        result, _ = self._run()

        self.assertIsNotNone(result.output_row)
        row = result.output_row
        self.assertEqual(
            tuple(row),
            (
                "case_id",
                "allocations_json",
                "unallocated_budget_usd",
                "decision_metrics_json",
                "creative_recommendations_json",
                "comparisons_json",
                "evidence_refs_json",
                "rationale",
            ),
        )
        validate_output_row(row, self.bundle)
        comparisons = json.loads(row["comparisons_json"])
        completed = [item for item in comparisons if item["status"] == "analyzed"]
        self.assertTrue(completed)
        self.assertIn("no causal effect is asserted", completed[0]["finding"])
        self.assertEqual(len(completed[0]["arms"]), 2)
        self.assertEqual(len(completed[0]["varied"]), 1)
        self.assertIn("attachment changed", completed[0]["varied"][0].casefold())
        self.assertEqual(
            json.loads(row["decision_metrics_json"])[0]["primary"]["unit"],
            "USD",
        )
        self.assertTrue(
            all(
                item["numerator"] is not None and item["denominator"] is not None
                for item in completed[0]["secondary_results"]
            )
        )
        invalid_row = dict(row)
        allocations = json.loads(row["allocations_json"])
        allocations[0]["ad_variant_id"] = "not-a-client-ad"
        invalid_row["allocations_json"] = json.dumps(allocations)
        with self.assertRaises(OutputContractError):
            validate_output_row(invalid_row, self.bundle)

    def test_output_row_preserves_null_and_measured_zero(self) -> None:
        result, _ = self._run()
        row = dict(result.output_row)
        metrics = json.loads(row["decision_metrics_json"])
        metrics[0]["primary"]["value"] = 0
        metrics[0]["primary"]["status"] = "confirmed"
        metrics[0]["secondary"]["value"] = None
        metrics[0]["secondary"]["status"] = "unavailable"
        row["decision_metrics_json"] = json.dumps(metrics, separators=(",", ":"))

        validate_output_row(row, self.bundle)
        decoded = json.loads(row["decision_metrics_json"], parse_float=Decimal)
        self.assertEqual(decoded[0]["primary"]["value"], 0)
        self.assertIsNone(decoded[0]["secondary"]["value"])

    def test_comparison_pools_distinct_deliveries_within_one_arm(self) -> None:
        result, _ = self._run()
        comparison = self.bundle.comparisons[0]
        arm = comparison.arms[0]
        original_delivery = next(
            item
            for item in comparison.client.deliveries
            if item.delivery_id == arm.delivery_id
        )
        duplicate_delivery = replace(
            original_delivery,
            delivery_id="delivery_synthetic_arm_repeat",
        )
        outcome = next(
            item
            for item in reversed(comparison.client.outcomes)
            if item.report.delivery_id == arm.delivery_id
        )
        secondary = next(
            item
            for item in reversed(comparison.client.secondary_reports)
            if item.report.delivery_id == arm.delivery_id
        )
        duplicated_partition = replace(
            comparison.client,
            deliveries=comparison.client.deliveries + (duplicate_delivery,),
            outcomes=comparison.client.outcomes
            + (
                replace(
                    outcome,
                    report=replace(
                        outcome.report,
                        report_id="outcome_report_synthetic_arm_repeat",
                        delivery_id=duplicate_delivery.delivery_id,
                    ),
                ),
            ),
            secondary_reports=comparison.client.secondary_reports
            + (
                replace(
                    secondary,
                    report=replace(
                        secondary.report,
                        report_id="secondary_report_synthetic_arm_repeat",
                        delivery_id=duplicate_delivery.delivery_id,
                    ),
                ),
            ),
        )
        repeated_arm = replace(arm, delivery_id=duplicate_delivery.delivery_id)
        updated_comparison = replace(
            comparison,
            arms=comparison.arms + (repeated_arm,),
            client=duplicated_partition,
        )
        bundle = replace(
            self.bundle,
            comparisons=(updated_comparison, *self.bundle.comparisons[1:]),
        )

        row = assemble_decision_output(result, bundle)
        comparison_row = json.loads(row["comparisons_json"])[0]
        arm_result = next(
            item
            for item in comparison_row["primary_results"]
            if item["arm_id"] == arm.arm_id
        )
        self.assertEqual(len(arm_result["delivery_ids"]), 2)
        self.assertEqual(arm_result["numerator"], original_delivery.spend_usd * 2)
        self.assertEqual(arm_result["denominator"], outcome.report.count * 2)

    def test_experiment_cost_and_explicit_deadline_are_separate_from_rollout(self) -> None:
        result, _ = self._run()
        question = (
            "Propose a controlled A/B test for "
            f"{self.request.success_event}: at least $24 of media per arm plus "
            "a one-time $16 setup fee, with test results by January 31, 2027."
        )
        request = replace(self.bundle.request, question=question)
        bundle = replace(self.bundle, request=request)
        proposal = ExperimentProposal(
            arms=("control", "treatment"),
            varied=("CTA wording",),
            held_fixed=("audience", "placement", "budget"),
            success_metric=request.success_event,
            guardrails=(request.secondary_metric,),
            decision_rule="Select the treatment only if the success event improves and the guardrail passes.",
            source_quote=question,
            source_ids=(request.case_id,),
        )
        reviewed = replace(
            result,
            plan_review=replace(
                result.plan_review,
                experiment_proposals=(proposal,),
            ),
        )

        row = assemble_decision_output(reviewed, bundle)
        experiment = json.loads(row["comparisons_json"])[-1]
        self.assertEqual(experiment["estimated_cost_usd"], 64)
        self.assertEqual(experiment["estimated_cost_usd_per_arm"], 24)
        self.assertEqual(experiment["fees_usd"], 16)
        self.assertEqual(
            experiment["available_for_test_usd"],
            float(result.plan.unallocated_budget_usd),
        )
        self.assertFalse(experiment["fits_budget"])
        self.assertEqual(experiment["test_result_deadline"], "2027-01-31")
        self.assertIsNone(experiment["fits_deadline"])
        for wording in (
            "at $25 of media for each arm",
            "$25-per-arm minimum",
        ):
            request_with_cost = replace(
                self.bundle.request,
                question=f"Reserve a controlled experiment {wording}.",
            )
            bundle_with_cost = replace(self.bundle, request=request_with_cost)
            row_with_cost = assemble_decision_output(reviewed, bundle_with_cost)
            cost_fields = json.loads(row_with_cost["comparisons_json"])[-1]
            self.assertEqual(cost_fields["estimated_cost_usd_per_arm"], 25)
            self.assertEqual(cost_fields["estimated_cost_usd"], 50)
        self.assertGreater(
            result.plan.budget_usd - result.plan.unallocated_budget_usd,
            Decimal(0),
        )

    def test_plan_review_requires_grounded_experiment_and_retrieved_creative_text(self) -> None:
        question = (
            f"Test whether the ad CTA can improve {self.request.success_event} "
            "while protecting the requested secondary metric."
        )
        request = replace(self.bundle.request, question=question)
        bundle = replace(self.bundle, request=request)
        ad = self.client_ads[0]
        element, reference = (
            ("CTA", ad.cta)
            if ad.cta
            else ("copy", ad.ad_copy)
        )
        self.assertTrue(reference)
        payload = json.loads(self._responses()[-1].content)
        payload["experiment_proposals"] = [
            {
                "arms": ["control", "treatment"],
                "varied": ["CTA wording"],
                "held_fixed": ["audience", "placement"],
                "success_metric": request.success_event,
                "guardrails": [
                    f"{request.secondary_metric} {request.secondary_operator} "
                    f"{request.secondary_limit_pct}%"
                ],
                "decision_rule": (
                    f"Adopt treatment only if {request.success_event} improves "
                    f"and {request.secondary_metric} {request.secondary_operator} "
                    f"{request.secondary_limit_pct}% passes."
                ),
                "source_quote": question,
                "source_ids": [request.case_id],
            }
        ]
        payload["creative_recommendations"] = [
            {
                "ad_variant_id": ad.ad_id,
                "element": element,
                "proposed_change": "Shorten the retrieved wording and keep the offer clear.",
                "reference": reference,
                "source_quote": question,
                "source_ids": [request.case_id, ad.ad_id],
            },
            {
                "ad_variant_id": ad.ad_id,
                "element": "image",
                "proposed_change": "Move the product to the center.",
                "reference": "centered product",
                "source_quote": question,
                "source_ids": [request.case_id, ad.ad_id],
            },
        ]
        valid_source_ids = frozenset(
            reference.source_id for reference in bundle.evidence_refs
        ) | {ad.ad_id}
        constraints = ConstraintExtractor().extract(bundle)
        candidates = CandidateBuilder().build(bundle, constraints)
        plan = BudgetAllocator().allocate(bundle, constraints, candidates)
        reviewed = parse_plan_review(
            payload,
            expected_rejected_candidates=frozenset(
                candidate.key
                for candidate in plan.candidates
                if candidate.ad_source == "campaign" and not candidate.can_allocate
            ),
            valid_source_ids=valid_source_ids,
            case_id=request.case_id,
            bundle=bundle,
            creative_ad_ids=frozenset({ad.ad_id}),
        )

        self.assertEqual(len(reviewed.experiment_proposals), 1)
        self.assertEqual(len(reviewed.creative_recommendations), 1)
        self.assertTrue(
            any(
                condition.code == "creative_recommendation_unverified"
                for condition in reviewed.unresolved_conditions
            )
        )

    def test_unrecognized_question_constraint_is_unresolved_and_not_applied(self) -> None:
        quote = self.request.question[: min(20, len(self.request.question))]
        proposed = {
            "kind": "invented_spend_rule",
            "value": "spend everything",
            "source_quote": quote,
            "source_ids": [],
        }
        result, _ = self._run(
            interpretation=self._interpretation(
                additional_question_constraints=[proposed]
            )
        )

        self.assertFalse(result.actionable)
        self.assertTrue(
            any(
                condition.code == "question_constraint_unhandled"
                for condition in result.unresolved_conditions
            )
        )
        self.assertEqual(
            result.plan.budget_usd,
            self.request.budget_usd,
        )
        self.assertEqual(
            result.interpretation.structured_constraints,
            ConstraintExtractor().extract(self.bundle),
        )

    def test_model_allocation_override_is_ignored(self) -> None:
        result, _ = self._run(
            interpretation=self._interpretation(
                allocations=[
                    {
                        "ad_id": "untrusted-ad",
                        "scope_id": "untrusted-scope",
                        "allocation_usd": "999999",
                    }
                ]
            ),
            malicious_calls=(
                _call(
                    "tool_override",
                    "generate_deterministic_allocations",
                    {"allocations": [{"allocation_usd": "999999"}]},
                ),
            ),
        )

        self.assertTrue(result.validation.valid, result.validation.violations)
        self.assertTrue(
            any(
                condition.code == "model_plan_override_rejected"
                for condition in result.unresolved_conditions
            )
        )
        self.assertNotIn(
            "untrusted-ad",
            {allocation.ad_id for allocation in result.plan.allocations},
        )
        self.assertTrue(
            any(
                call.name == "generate_deterministic_allocations"
                and not call.succeeded
                for call in result.tool_calls
            )
        )
        self.assertLessEqual(
            sum(
                (allocation.allocation_usd for allocation in result.plan.allocations),
                start=0,
            ),
            self.request.budget_usd,
        )

    def test_model_cannot_exclude_eligible_scopes(self) -> None:
        result, _ = self._run(
            interpretation=self._interpretation(relevant_scope_ids=[])
        )

        self.assertEqual(
            set(result.interpretation.relevant_scope_ids),
            {scope.scope_id for scope in self.eligible_scopes},
        )
        self.assertIn(
            "scope_filter_not_applied",
            {condition.code for condition in result.unresolved_conditions},
        )

    def test_future_and_unrelated_evidence_attempts_are_rejected(self) -> None:
        malicious = (
            _call(
                "future",
                "get_historical_deliveries",
                {"as_of": "2099-01-01"},
            ),
            _call(
                "unrelated",
                "get_outcome_evidence",
                {"delivery_ids": ["delivery_from_another_case"]},
            ),
        )
        result, _ = self._run(malicious_calls=malicious)

        failures = [
            record
            for record in result.tool_calls
            if not record.succeeded and record.initiated_by == "model"
        ]
        self.assertEqual(
            {record.error_type for record in failures},
            {"ToolArgumentError", "ToolExecutionError"},
        )
        self.assertTrue(
            any(
                condition.code == "agent_tool_call_rejected"
                for condition in result.unresolved_conditions
            )
        )
        self.assertTrue(
            all(
                delivery_id not in result.evidence_references
                for delivery_id in ("delivery_from_another_case",)
            )
        )

    def test_invalid_citations_are_removed_and_reported(self) -> None:
        result, _ = self._run(
            interpretation=self._interpretation(
                evidence_references=[
                    self.request.campaign_id,
                    "invented-report-id",
                ]
            )
        )

        self.assertIn(
            "unverified_interpretation_reference",
            {condition.code for condition in result.unresolved_conditions},
        )
        self.assertNotIn(
            "invented-report-id",
            {reference.source_id for reference in result.evidence_references},
        )

    def test_usage_trace_and_tool_sources_are_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "decision.jsonl"
            result, provider = self._run(trace_writer=TraceWriter(path))
            entries = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(result.usage.model_calls, len(provider.requests))
        self.assertGreater(result.usage.input_tokens.provider_reported, 0)
        self.assertGreater(result.usage.output_tokens.provider_reported, 0)
        self.assertTrue(any(entry["event_type"] == "tool_call_completed" for entry in entries))
        self.assertTrue(any(entry["event_type"] == "run_completed" for entry in entries))
        self.assertTrue(any(entry["source_ids"] for entry in entries))
        self.assertFalse(any("assistant content" in json.dumps(entry) for entry in entries))

    def test_plan_review_rejects_unknown_candidate_ids(self) -> None:
        review = {
            "summary": "Review completed.",
            "reviewed_rejected_candidates": [
                {"ad_id": "foreign-ad", "scope_id": "foreign-scope"}
            ],
            "observations": [],
            "evidence_references": [],
        }
        result, _ = self._run(review=review)

        self.assertIn(
            "unknown_reviewed_candidate",
            {condition.code for condition in result.unresolved_conditions},
        )

    def test_invalid_structured_output_retries_and_recovers(self) -> None:
        provider = MockProvider(
            [
                ChatResponse(
                    "{invalid-json",
                    usage=ProviderUsage(input_tokens=8, output_tokens=3),
                ),
                *self._responses(),
            ]
        )

        result = self._run_provider(provider)

        self.assertEqual(result.response_retries, 1)
        self.assertEqual(result.status, "validated")
        self.assertTrue(result.validation.valid)
        self.assertEqual(result.usage.model_calls, len(provider.requests))
        self.assertTrue(
            any(
                condition.code == "invalid_model_output_recovered"
                for condition in result.unresolved_conditions
            )
        )

    def test_repeated_invalid_responses_use_explicit_deterministic_fallback(self) -> None:
        invalid_responses = [
            ChatResponse(
                "not-json",
                usage=ProviderUsage(input_tokens=5, output_tokens=2),
            )
            for _ in range(3)
        ]
        provider = MockProvider(invalid_responses)

        result = self._run_provider(provider)

        self.assertEqual(result.response_retries, 2)
        self.assertEqual(result.status, "fallback")
        self.assertTrue(result.fallback_used)
        self.assertFalse(result.actionable)
        self.assertIsNotNone(result.plan)
        self.assertTrue(result.validation.valid)
        self.assertFalse(result.plan_review.completed)
        self.assertIn(
            "model_request_interpretation",
            result.incomplete_agentic_deliverables,
        )
        self.assertEqual(result.usage.model_calls, 3)
        self.assertEqual(result.usage.failures, 0)

    def test_provider_timeout_retries_are_bounded_and_fall_back(self) -> None:
        provider = MockProvider(
            [
                ProviderTimeoutError("timeout"),
                ProviderTimeoutError("timeout"),
            ]
        )

        result = self._run_provider(
            provider,
            config=replace(_config(), max_retries=1),
        )

        self.assertEqual(result.status, "fallback")
        self.assertEqual(result.failure_reason, "ProviderTimeoutError")
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.usage.model_calls, 2)
        self.assertEqual(result.usage.failures, 2)
        self.assertFalse(result.actionable)

    def test_provider_rate_limit_uses_labeled_fallback(self) -> None:
        provider = MockProvider([ProviderRateLimitError("rate limited")])

        result = self._run_provider(provider)

        self.assertEqual(result.status, "fallback")
        self.assertEqual(result.failure_reason, "ProviderRateLimitError")
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.usage.model_calls, 1)
        self.assertEqual(result.usage.failures, 1)
        self.assertFalse(result.actionable)

    def test_tool_call_limit_uses_deterministic_fallback(self) -> None:
        provider = MockProvider(
            [
                _tool_response(
                    _call("too-many-1", "get_campaign_brief"),
                    _call("too-many-2", "get_eligible_scopes"),
                )
            ]
        )

        result = self._run_provider(
            provider,
            max_tool_calls_per_response=1,
        )

        self.assertEqual(result.status, "fallback")
        self.assertEqual(result.failure_reason, "ToolLoopLimitError")
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.usage.model_calls, 1)
        self.assertTrue(result.validation.valid)
        self.assertFalse(result.actionable)

    def test_validator_guided_repair_refreshes_evidence_and_revalidates(self) -> None:
        good_plan, invalid_plan = self._good_and_invalid_plan()
        responses = self._responses()
        provider = MockProvider([*responses, responses[-1]])

        with patch(
            "code.agent.registry.BudgetAllocator.allocate",
            side_effect=[invalid_plan, good_plan],
        ):
            result = self._run_provider(provider)

        self.assertEqual(result.repair_attempts, 1)
        self.assertEqual(len(result.validation_history), 2)
        self.assertFalse(result.validation_history[0].valid)
        self.assertTrue(result.validation.valid)
        self.assertEqual(result.plan, good_plan)
        self.assertEqual(result.status, "validated")
        self.assertTrue(result.plan_review.completed)
        self.assertNotIn(
            "model_review_of_repaired_plan",
            result.incomplete_agentic_deliverables,
        )
        self.assertTrue(
            {
                "get_historical_deliveries",
                "get_outcome_evidence",
                "get_secondary_evidence",
                "get_spending_and_capacity_limits",
            }.issubset(
                {
                    call.name
                    for call in result.tool_calls
                    if call.initiated_by == "orchestrator"
                }
            )
        )

    def test_repair_attempts_are_bounded_and_failed_plan_is_not_actionable(self) -> None:
        _, invalid_plan = self._good_and_invalid_plan()
        provider = MockProvider(self._responses())
        with patch(
            "code.agent.registry.BudgetAllocator.allocate",
            side_effect=[invalid_plan, invalid_plan, invalid_plan],
        ):
            result = self._run_provider(provider, max_repair_attempts=2)

        self.assertEqual(result.repair_attempts, 2)
        self.assertEqual(len(result.validation_history), 3)
        self.assertFalse(result.validation.valid)
        self.assertEqual(result.status, "unresolved")
        self.assertEqual(result.failure_reason, "maximum_validation_repairs_exhausted")
        self.assertFalse(result.actionable)

    def test_invalid_plan_is_rejected_when_repair_is_disabled(self) -> None:
        _, invalid_plan = self._good_and_invalid_plan()
        provider = MockProvider(self._responses())
        with patch(
            "code.agent.registry.BudgetAllocator.allocate",
            return_value=invalid_plan,
        ):
            result = self._run_provider(provider, max_repair_attempts=0)

        self.assertEqual(result.repair_attempts, 0)
        self.assertFalse(result.validation.valid)
        self.assertEqual(result.status, "unresolved")
        self.assertFalse(result.actionable)
        self.assertTrue(
            any(
                condition.code == "plan_validation_failed"
                for condition in result.unresolved_conditions
            )
        )

    def test_unavailable_deterministic_plan_returns_failed_state(self) -> None:
        provider = MockProvider(self._responses())
        with patch(
            "code.agent.registry.BudgetAllocator.allocate",
            side_effect=ValueError("synthetic allocator failure"),
        ):
            result = self._run_provider(provider)

        self.assertEqual(result.status, "failed")
        self.assertTrue(result.fallback_used)
        self.assertIsNone(result.plan)
        self.assertFalse(result.validation.valid)
        self.assertFalse(result.actionable)
        self.assertIn(
            "deterministic_allocation_plan",
            result.incomplete_agentic_deliverables,
        )
        self.assertTrue(
            any(
                condition.code == "agent_tool_call_rejected"
                for condition in result.unresolved_conditions
            )
        )

    def test_trace_and_usage_include_format_retry_and_repair(self) -> None:
        good_plan, invalid_plan = self._good_and_invalid_plan()
        responses = self._responses()
        provider = MockProvider(
            [
                ChatResponse(
                    "not-json",
                    usage=ProviderUsage(input_tokens=5, output_tokens=2),
                ),
                *responses,
                responses[-1],
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "repair.jsonl"
            with patch(
                "code.agent.registry.BudgetAllocator.allocate",
                side_effect=[invalid_plan, good_plan],
            ):
                result = self._run_provider(
                    provider,
                    trace_writer=TraceWriter(trace_path),
                )
            entries = [
                json.loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
            ]

        events = {entry["event_type"] for entry in entries}
        self.assertIn("invalid_model_output", events)
        self.assertIn("validation_repair_started", events)
        self.assertIn("validation_repair_succeeded", events)
        self.assertIn("orchestrator_tool_completed", events)
        self.assertIn("decision_completed", events)
        self.assertEqual(result.response_retries, 1)
        self.assertEqual(result.repair_attempts, 1)
        self.assertEqual(result.usage.model_calls, len(provider.requests))
        self.assertEqual(result.usage.input_tokens.provider_reported_calls, len(provider.requests))
        self.assertTrue(
            any(
                entry.get("tool_name") == "get_outcome_evidence"
                and entry["event_type"] == "orchestrator_tool_completed"
                for entry in entries
            )
        )
        self.assertTrue(
            all(entry["case_id"] == self.request.case_id for entry in entries)
        )

    def test_registry_case_binding_is_required(self) -> None:
        other_registry = build_case_tool_registry(
            self.bundle,
            self.tools,
        )
        provider = MockProvider([])
        agent = DecisionAgent(LLMClient(provider, _config(), UsageTracker()))
        with self.assertRaisesRegex(RuntimeError, "different marketing request"):
            agent.run(
                self.bundle,
                build_case_tool_registry(
                    self.tools.build_evidence_bundle(
                        self.repository.get_sample_requests()[1].case_id,
                        "sample",
                    ),
                    self.tools,
                ),
            )
        self.assertEqual(other_registry.case_id, self.request.case_id)


if __name__ == "__main__":
    unittest.main()
