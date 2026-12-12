"""Mock-provider tests for structured DecisionAgent orchestration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from code.agent import (
    ChatResponse,
    DecisionAgent,
    LLMClient,
    MockProvider,
    ProviderConfig,
    ToolCall,
    TraceWriter,
    UsageTracker,
    build_case_tool_registry,
)
from code.agent.contracts import ProviderUsage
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
