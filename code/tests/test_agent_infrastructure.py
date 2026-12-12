"""Tests for provider, tool registry, usage, and trace infrastructure."""

from __future__ import annotations

import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

from code.agent import (
    ChatMessage,
    ChatResponse,
    LLMClient,
    MissingCredentialsError,
    MockProvider,
    OpenAICompatibleProvider,
    ProviderConfig,
    ProviderTimeoutError,
    ToolArgumentError,
    ToolCall,
    ToolCallingAgent,
    ToolExecutionError,
    TraceWriter,
    UsageTracker,
    build_case_tool_registry,
    create_llm_client,
    redact_sensitive,
)
from code.agent.contracts import ChatRequest, ProviderUsage
from code.tools import AgentTools, CampaignRepository


ROOT = Path(__file__).resolve().parents[2]


def _config(**overrides: Any) -> ProviderConfig:
    values: dict[str, Any] = {
        "provider": "openai-compatible",
        "model": "test-model",
        "base_url": "https://provider.invalid/v1",
        "api_key_env": "OPENAI_API_KEY",
        "timeout_seconds": 3.5,
        "max_retries": 0,
        "retry_backoff_seconds": 0,
        "max_tokens": 64,
        "estimate_missing_tokens": True,
        "input_price_per_million": None,
        "output_price_per_million": None,
    }
    values.update(overrides)
    return ProviderConfig(**values)


class AgentInfrastructureTests(unittest.TestCase):
    def test_mock_provider_supports_structured_responses_and_usage(self) -> None:
        provider = MockProvider(
            [
                ChatResponse(
                    '{"ok":true}',
                    usage=ProviderUsage(input_tokens=12, output_tokens=4),
                )
            ]
        )
        tracker = UsageTracker(
            input_price_per_million=Decimal("1.25"),
            output_price_per_million=Decimal("2.50"),
        )
        client = LLMClient(provider, _config(), tracker)
        response = client.complete(
            "case_test",
            (ChatMessage("user", "Return JSON."),),
            response_format={"type": "json_object"},
        )

        self.assertEqual(response.parse_structured(), {"ok": True})
        self.assertEqual(provider.requests[0].response_format, {"type": "json_object"})
        usage = tracker.snapshot("case_test")
        self.assertEqual(usage.input_tokens.provider_reported, 12)
        self.assertEqual(usage.output_tokens.provider_reported, 4)
        self.assertEqual(usage.input_tokens.provenance, "provider_reported")
        self.assertEqual(usage.estimated_cost_usd, Decimal("0.000025"))
        self.assertEqual(usage.cost_status, "estimated")

    def test_openai_compatible_request_parses_tool_calls_and_passes_timeout(self) -> None:
        payload = {
            "model": "test-model",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": '{"scope_id":"scope_1"}',
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }

        class FakeHTTPResponse:
            def __enter__(self) -> FakeHTTPResponse:
                return self

            def __exit__(
                self,
                exception_type: object,
                exception: object,
                traceback: object,
            ) -> None:
                del exception_type, exception, traceback
                return None

            def read(self) -> bytes:
                return json.dumps(payload).encode("utf-8")

        config = _config()
        provider = OpenAICompatibleProvider(
            config,
            environ={"OPENAI_API_KEY": "test-secret-value"},
        )
        request = ChatRequest(
            model="test-model",
            messages=(ChatMessage("user", "Use a tool."),),
            tools=(
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object"},
                    },
                },
            ),
            response_format={"type": "json_object"},
            max_tokens=64,
        )
        with patch("code.agent.provider.urlopen", return_value=FakeHTTPResponse()) as urlopen:
            response = provider.complete(request, timeout_seconds=3.5)
        request = urlopen.call_args.args[0]
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 3.5)
        sent = json.loads(request.data)
        self.assertEqual(sent["model"], "test-model")
        self.assertEqual(sent["tools"][0]["function"]["name"], "lookup")
        self.assertEqual(sent["response_format"], {"type": "json_object"})
        self.assertEqual(response.tool_calls[0], ToolCall("call_1", "lookup", {"scope_id": "scope_1"}))
        self.assertEqual(response.usage, ProviderUsage(20, 5))

    def test_configuration_factory_does_not_require_credentials_until_call(self) -> None:
        values = {
            "LLM_PROVIDER": "openai-compatible",
            "LLM_MODEL": "test-model",
            "OPENAI_API_KEY": "",
            "LLM_MAX_RETRIES": "0",
        }
        client = create_llm_client(environ=values)
        self.assertEqual(client.config.model, "test-model")
        with self.assertRaisesRegex(MissingCredentialsError, "Missing API credentials"):
            client.complete("case_missing_key", (ChatMessage("user", "Hi"),))
        usage = client.usage_tracker.snapshot("case_missing_key")
        self.assertEqual(usage.failures, 1)
        self.assertEqual(usage.input_tokens.unavailable_calls, 1)

    def test_timeout_retry_and_failure_counters_are_recorded(self) -> None:
        provider = MockProvider(
            [
                ProviderTimeoutError("timeout"),
                ChatResponse("done", usage=ProviderUsage(8, 2)),
            ]
        )
        tracker = UsageTracker()
        delays: list[float] = []
        config = _config(max_retries=1, retry_backoff_seconds=0.25)
        client = LLMClient(provider, config, tracker, sleeper=delays.append)
        response = client.complete("case_retry", (ChatMessage("user", "Hi"),))

        self.assertEqual(response.content, "done")
        self.assertEqual(provider.timeouts, [3.5, 3.5])
        self.assertEqual(delays, [0.25])
        usage = tracker.snapshot("case_retry")
        self.assertEqual(usage.model_calls, 2)
        self.assertEqual(usage.retries, 1)
        self.assertEqual(usage.failures, 1)
        self.assertEqual(usage.input_tokens.unavailable_calls, 1)
        self.assertIsNone(usage.estimated_cost_usd)

    def test_missing_provider_usage_is_estimated_and_cost_needs_configured_prices(self) -> None:
        provider = MockProvider([ChatResponse("answer")])
        tracker = UsageTracker(
            input_price_per_million=Decimal("1.25"),
            output_price_per_million=Decimal("2.50"),
        )
        client = LLMClient(provider, _config(), tracker)
        client.complete("case_estimate", (ChatMessage("user", "hello"),))
        usage = tracker.snapshot("case_estimate")

        self.assertGreater(usage.input_tokens.estimated, 0)
        self.assertGreater(usage.output_tokens.estimated, 0)
        self.assertEqual(usage.input_tokens.provenance, "estimated")
        self.assertEqual(usage.cost_status, "estimated")
        self.assertIsNotNone(usage.estimated_cost_usd)

    def test_cache_counters_and_zero_provider_tokens_keep_provenance(self) -> None:
        provider = MockProvider(
            [ChatResponse("empty", usage=ProviderUsage(input_tokens=0, output_tokens=0))]
        )
        tracker = UsageTracker()
        client = LLMClient(provider, _config(), tracker)
        client.complete("case_cache", (ChatMessage("user", "Hi"),))
        tracker.record_cache_hit("case_cache", provider.name, "test-model")
        tracker.record_cache_miss("case_cache", provider.name, "test-model")
        usage = tracker.snapshot("case_cache")

        self.assertEqual(usage.input_tokens.provenance, "provider_reported")
        self.assertEqual(usage.output_tokens.provenance, "provider_reported")
        self.assertEqual((usage.cache_hits, usage.cache_misses), (1, 1))

    def test_case_registry_exposes_tools_and_enforces_case_and_cutoff(self) -> None:
        repo = CampaignRepository(ROOT)
        tools = AgentTools(repo)
        try:
            requests = repo.get_sample_requests()
            request = requests[0]
            bundle = tools.build_evidence_bundle(request.case_id, "sample")
            registry = build_case_tool_registry(bundle, tools)
            expected_tools = {
                "get_campaign_brief",
                "get_eligible_scopes",
                "get_ad_metadata",
                "get_historical_deliveries",
                "get_outcome_evidence",
                "get_secondary_evidence",
                "get_spending_and_capacity_limits",
                "get_ab_comparisons",
                "get_creative_metadata",
                "get_video_segment_evidence",
                "build_evidence_bundle",
                "reconstruct_metrics",
                "generate_deterministic_allocations",
                "validate_allocation_plan",
            }
            self.assertEqual({item.name for item in registry.definitions}, expected_tools)
            self.assertEqual(
                registry.execute("get_campaign_brief", {}).result,
                bundle.campaign_brief,
            )
            self.assertEqual(
                registry.execute("build_evidence_bundle", {}).result,
                bundle,
            )
            eligible = registry.execute("get_eligible_scopes", {}).result
            self.assertTrue(all(scope.eligible is True for scope in eligible))
            self.assertTrue(bundle.client.ads)
            ad_id = bundle.client.ads[0].ad_id
            self.assertEqual(
                registry.execute("get_ad_metadata", {"ad_id": ad_id}).result.ad_id,
                ad_id,
            )
            self.assertEqual(
                registry.execute("get_creative_metadata", {"ad_id": ad_id}).result.ad.ad_id,
                ad_id,
            )
            self.assertEqual(
                registry.execute("get_spending_and_capacity_limits", {}).result.scopes[0].case_id,
                request.case_id,
            )
            with self.assertRaises(ToolArgumentError):
                registry.execute(
                    "get_historical_deliveries",
                    {"as_of": "2099-01-01"},
                )
            with self.assertRaises(ToolExecutionError):
                registry.execute(
                    "get_ad_metadata",
                    {"ad_id": "ad_from_an_unrelated_case"},
                )
            with self.assertRaises(ToolExecutionError):
                registry.execute(
                    "get_outcome_evidence",
                    {"delivery_ids": ["delivery_from_an_unrelated_case"]},
                )

            deliveries = registry.execute("get_historical_deliveries", {}).result
            self.assertTrue(
                all(delivery.delivery_date <= request.as_of for delivery in deliveries)
            )
            delivery_ids = [item.delivery_id for item in deliveries]
            self.assertIsNotNone(
                registry.execute(
                    "get_outcome_evidence",
                    {"delivery_ids": delivery_ids},
                ).result
            )
            self.assertIsNotNone(
                registry.execute(
                    "get_secondary_evidence",
                    {"delivery_ids": delivery_ids},
                ).result
            )
            self.assertIsNotNone(
                registry.execute(
                    "get_ab_comparisons",
                    {"delivery_ids": delivery_ids},
                ).result
            )
        finally:
            repo.close()

    def test_registry_cannot_read_ads_from_another_campaign(self) -> None:
        repo = CampaignRepository(ROOT)
        tools = AgentTools(repo)
        try:
            requests = repo.get_sample_requests()
            first = requests[0]
            other = next(
                request
                for request in requests[1:]
                if request.campaign_id != first.campaign_id
            )
            first_bundle = tools.build_evidence_bundle(first.case_id, "sample")
            other_bundle = tools.build_evidence_bundle(other.case_id, "sample")
            allowed = {
                ad.ad_id
                for ad in first_bundle.client.ads + first_bundle.peers.ads
            }
            foreign = next(
                ad.ad_id
                for ad in other_bundle.client.ads + other_bundle.peers.ads
                if ad.ad_id not in allowed
            )
            registry = build_case_tool_registry(first_bundle, tools)
            with self.assertRaises(ToolExecutionError):
                registry.execute("get_ad_metadata", {"ad_id": foreign})
        finally:
            repo.close()

    def test_case_tools_execute_metrics_allocation_and_independent_validation(self) -> None:
        repo = CampaignRepository(ROOT)
        tools = AgentTools(repo)
        try:
            request = repo.get_sample_requests()[0]
            bundle = tools.build_evidence_bundle(request.case_id, "sample")
            registry = build_case_tool_registry(bundle, tools)
            ads = [
                ad
                for ad in bundle.client.ads
                if ad.ad_source == "campaign"
                and ad.campaign_id == request.campaign_id
            ]
            self.assertTrue(ads)
            self.assertTrue(bundle.scopes)
            ad = ads[0]
            scope = bundle.scopes[0]
            metrics = registry.execute(
                "reconstruct_metrics",
                {"ad_id": ad.ad_id, "scope_id": scope.scope_id},
            )
            self.assertEqual(metrics.name, "reconstruct_metrics")
            plan = registry.execute("generate_deterministic_allocations", {})
            self.assertEqual(plan.result.case_id, request.case_id)
            validation = registry.execute("validate_allocation_plan", {})
            self.assertTrue(validation.result.valid, validation.result.violations)
            self.assertTrue(registry.decision_summary()["validation_valid"])
        finally:
            repo.close()

    def test_trace_records_actions_without_assistant_content_and_redacts_credentials(self) -> None:
        repo = CampaignRepository(ROOT)
        tools = AgentTools(repo)
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "trace.jsonl"
            writer = TraceWriter(trace_path)
            try:
                request = repo.get_sample_requests()[0]
                bundle = tools.build_evidence_bundle(request.case_id, "sample")
                registry = build_case_tool_registry(
                    bundle,
                    tools,
                    model_identifier="mock/test-model",
                )
                provider = MockProvider(
                    [
                        ChatResponse(
                            None,
                            tool_calls=(
                                ToolCall(
                                    "call_brief",
                                    "get_campaign_brief",
                                    {},
                                ),
                            ),
                            usage=ProviderUsage(10, 4),
                        ),
                        ChatResponse(
                            "Final response without trace leakage.",
                            usage=ProviderUsage(7, 3),
                        ),
                    ]
                )
                config = _config()
                client = LLMClient(provider, config, UsageTracker())
                agent = ToolCallingAgent(client, trace_writer=writer)
                result = agent.run(
                    request.case_id,
                    registry,
                    (ChatMessage("user", "Use the campaign brief tool."),),
                )
                self.assertEqual(result.tool_call_count, 1)
                self.assertEqual(result.tool_error_count, 0)
                self.assertEqual(len(result.messages), 4)
                writer.write(
                    case_id=request.case_id,
                    model_identifier="mock/test-model",
                    event_type="redaction_check",
                    arguments={
                        "api_key": "do-not-log-this-key",
                        "token": "do-not-log-this-token",
                    },
                    error="Bearer do-not-log-this-bearer",
                )
                lines = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
                trace_text = trace_path.read_text(encoding="utf-8")
                self.assertTrue(any(line["event_type"] == "tool_call_completed" for line in lines))
                completed = next(line for line in lines if line["event_type"] == "run_completed")
                self.assertIn(bundle.request.campaign_id, completed["source_ids"])
                self.assertNotIn("Final response without trace leakage.", trace_text)
                self.assertNotIn("do-not-log-this-key", trace_text)
                self.assertNotIn("do-not-log-this-token", trace_text)
                self.assertNotIn("do-not-log-this-bearer", trace_text)
                self.assertIn("[REDACTED]", trace_text)
            finally:
                repo.close()

    def test_redaction_handles_credentials_in_nested_values(self) -> None:
        safe = redact_sensitive(
            {
                "nested": {
                    "authorization": "Bearer super-secret-value",
                    "description": "api_key=another-secret-value",
                }
            }
        )
        encoded = json.dumps(safe)
        self.assertNotIn("super-secret-value", encoded)
        self.assertNotIn("another-secret-value", encoded)


if __name__ == "__main__":
    unittest.main()
