from __future__ import annotations

import json
import sqlite3
import unittest
from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import cast

from code.models import (
    AdLimit,
    Delivery,
    EvidenceStatus,
    OutcomeReport,
    SecondaryReport,
)
from code.tools import AgentTools, CampaignRepository, EvidenceRetriever
from code.tools.evidence import (
    applicable_limits,
    latest_outcome_snapshots,
    latest_secondary_snapshots,
    outcome_status,
    secondary_status,
)


ROOT = Path(__file__).resolve().parents[2]


def _outcome(
    report_id: str,
    reported_on: date,
    count: int | None,
    *,
    settles_on: date | None = None,
    definition: str | None = None,
    delivery_id: str = "delivery_x",
) -> OutcomeReport:
    return OutcomeReport(
        report_id=report_id,
        delivery_id=delivery_id,
        event="qualifying_event",
        stage="outcome",
        count=count,
        reported_on=reported_on,
        settles_on=settles_on,
        measurement_definition=definition,
    )


def _secondary(
    report_id: str,
    reported_on: date,
    numerator: int | None,
    denominator: int | None,
    *,
    settles_on: date | None = None,
    window_days: int = 7,
) -> SecondaryReport:
    return SecondaryReport(
        report_id=report_id,
        delivery_id="delivery_x",
        metric="guardrail_rate",
        numerator=numerator,
        denominator=denominator,
        window_days=window_days,
        reported_on=reported_on,
        settles_on=settles_on,
    )


class FixtureRepository:
    def __init__(
        self,
        deliveries: tuple[Delivery, ...],
        outcomes: tuple[OutcomeReport, ...],
    ) -> None:
        self.deliveries = deliveries
        self.outcomes = outcomes

    def get_deliveries_by_scope_ids(self, scope_ids: tuple[str, ...]) -> tuple[Delivery, ...]:
        return tuple(item for item in self.deliveries if item.scope_id in scope_ids)

    def get_deliveries_by_ids(self, delivery_ids: tuple[str, ...]) -> tuple[Delivery, ...]:
        return tuple(item for item in self.deliveries if item.delivery_id in delivery_ids)

    def get_outcomes_by_delivery_ids(
        self,
        delivery_ids: tuple[str, ...],
    ) -> tuple[OutcomeReport, ...]:
        return tuple(item for item in self.outcomes if item.delivery_id in delivery_ids)


class DataPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repository = CampaignRepository(ROOT)
        cls.tools = AgentTools(cls.repository)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.repository.close()

    def test_scored_and_sample_requests_are_loaded_separately(self) -> None:
        scored = self.repository.get_scored_requests()
        sample = self.repository.get_sample_requests()
        self.assertEqual(len(scored), 500)
        self.assertEqual(len(sample), 37)
        self.assertFalse({item.case_id for item in scored} & {item.case_id for item in sample})
        self.assertEqual(self.repository.get_marketing_request("case_01", "sample").case_id, "case_01")
        with self.assertRaises(KeyError):
            self.repository.get_marketing_request("case_01", "scored")

    def test_case_campaign_and_ad_relationships(self) -> None:
        request = self.repository.get_marketing_request("case_01", "sample")
        brief = self.tools.get_campaign_brief(request.campaign_id)
        scopes = self.tools.get_case_scopes(request.case_id)
        self.assertEqual(brief.campaign_id, request.campaign_id)
        self.assertTrue(scopes)
        self.assertTrue(all(scope.case_id == request.case_id for scope in scopes))
        deliveries = self.tools.get_delivery_history(
            [scope.scope_id for scope in scopes],
            request.as_of,
        )
        self.assertTrue(all(delivery.scope_id in {scope.scope_id for scope in scopes} for delivery in deliveries))
        self.assertTrue(all(self.repository.get_ad(delivery.ad_id).ad_id == delivery.ad_id for delivery in deliveries))
        all_briefs = {
            self.repository.get_campaign_brief(item.campaign_id).campaign_id
            for item in self.repository.get_scored_requests()
        }
        self.assertEqual(len(all_briefs), 30)

    def test_all_eight_databases_are_opened_read_only(self) -> None:
        self.assertEqual(len(self.repository._connections), 8)
        for connection in self.repository._connections.values():
            with self.assertRaises(sqlite3.OperationalError):
                connection.execute("CREATE TABLE should_not_be_created (id INTEGER)")

    def test_delivery_and_report_cutoffs_exclude_future_data(self) -> None:
        cutoff = date(2026, 3, 10)
        before = Delivery(
            "delivery_before", "scope_x", date(2026, 3, 10), 10, 1, None, None,
            Decimal("1.00"), "ad_x",
        )
        after = Delivery(
            "delivery_after", "scope_x", date(2026, 3, 11), 10, 1, None, None,
            Decimal("1.00"), "ad_x",
        )
        before_report = _outcome(
            "outcome_before",
            date(2026, 3, 10),
            2,
            delivery_id="delivery_before",
        )
        after_report = _outcome(
            "outcome_after",
            date(2026, 3, 11),
            9,
            delivery_id="delivery_before",
        )
        after_delivery_report = OutcomeReport(
            report_id="outcome_future_delivery",
            delivery_id="delivery_after",
            event="qualifying_event",
            stage="outcome",
            count=50,
            reported_on=date(2026, 3, 9),
            settles_on=None,
            measurement_definition=None,
        )
        stub = cast(
            CampaignRepository,
            FixtureRepository(
                (before, after),
                (before_report, after_report, after_delivery_report),
            ),
        )
        retriever = EvidenceRetriever(stub)
        self.assertEqual(
            [item.delivery_id for item in retriever.deliveries_for_scopes(["scope_x"], cutoff)],
            ["delivery_before"],
        )
        results = retriever.outcome_evidence(
            ["delivery_before", "delivery_after"],
            cutoff,
        )
        self.assertEqual([item.report.report_id for item in results], ["outcome_before"])

    def test_missing_zero_and_pending_report_values_remain_distinct(self) -> None:
        cutoff = date(2026, 4, 1)
        self.assertEqual(
            outcome_status(_outcome("zero", cutoff, 0), cutoff),
            EvidenceStatus.CONFIRMED,
        )
        self.assertEqual(
            outcome_status(_outcome("missing", cutoff, None), cutoff),
            EvidenceStatus.UNAVAILABLE,
        )
        self.assertEqual(
            outcome_status(
                _outcome("pending", cutoff, None, settles_on=date(2026, 4, 3)),
                cutoff,
            ),
            EvidenceStatus.PENDING,
        )
        self.assertEqual(
            secondary_status(_secondary("zero_rate", cutoff, 0, 12), cutoff),
            EvidenceStatus.CONFIRMED,
        )
        self.assertEqual(
            secondary_status(
                _secondary("pending_rate", cutoff, None, 12, settles_on=date(2026, 4, 3)),
                cutoff,
            ),
            EvidenceStatus.PENDING,
        )
        self.assertEqual(
            secondary_status(_secondary("missing_rate", cutoff, None, 12), cutoff),
            EvidenceStatus.UNAVAILABLE,
        )
        self.assertEqual(
            secondary_status(_secondary("zero_denominator", cutoff, 0, 0), cutoff),
            EvidenceStatus.UNAVAILABLE,
        )

    def test_null_eligibility_is_preserved_and_peer_only(self) -> None:
        peer_scope = self.repository.get_scopes_by_ids(("scope_1265",))[0]
        self.assertIsNone(peer_scope.case_id)
        self.assertIsNone(peer_scope.eligible)
        bundle = self.tools.build_evidence_bundle("case_01", "sample")
        self.assertTrue(bundle.peer_scopes)
        self.assertTrue(all(scope.eligible is None for scope in bundle.peer_scopes))
        self.assertTrue(all(scope.eligible is not True for scope in bundle.peer_scopes))
        ineligible_request = next(
            request
            for request in self.repository.get_scored_requests()
            if any(
                scope.eligible is False
                for scope in self.repository.get_case_scopes(request.case_id)
            )
        )
        ineligible_scopes = tuple(
            scope
            for scope in self.repository.get_case_scopes(ineligible_request.case_id)
            if scope.eligible is False
        )
        self.assertTrue(ineligible_scopes)
        ineligible_bundle = self.tools.build_evidence_bundle(
            ineligible_request.case_id,
            "scored",
        )
        self.assertTrue(
            {
                scope.scope_id
                for scope in ineligible_scopes
            }.issubset({scope.scope_id for scope in ineligible_bundle.scopes})
        )

    def test_ad_limits_require_effective_and_reported_dates(self) -> None:
        cutoff = date(2026, 6, 10)
        limits = (
            AdLimit("usable", "scope_x", "ad_x", Decimal("20"), None,
                    date(2026, 6, 1), date(2026, 6, 2), "published and effective"),
            AdLimit("not_effective", "scope_x", "ad_x", Decimal("10"), None,
                    date(2026, 6, 11), date(2026, 6, 2), "future effective"),
            AdLimit("not_reported", "scope_x", "ad_x", Decimal("5"), 0,
                    date(2026, 6, 1), date(2026, 6, 11), "future report"),
        )
        applicable = applicable_limits(limits, cutoff)
        self.assertEqual([limit.limit_id for limit in applicable], ["usable"])
        self.assertIsNone(applicable[0].remaining_capacity)

    def test_multiple_deliveries_per_comparison_arm_are_retained(self) -> None:
        campaign_ids = {request.campaign_id for request in self.repository.get_scored_requests()}
        ad_ids = tuple(
            ad.ad_id
            for campaign_id in campaign_ids
            for ad in self.repository.get_ad_catalog(campaign_id)
        )
        deliveries = self.repository.get_deliveries_by_ad_ids(ad_ids)
        delivery_ids = tuple(delivery.delivery_id for delivery in deliveries)
        raw_arms = self.repository.get_ab_arms_by_delivery_ids(delivery_ids)
        counts_by_arm: dict[tuple[str, str], int] = defaultdict(int)
        for arm in raw_arms:
            counts_by_arm[(arm.comparison_id, arm.arm_id)] += 1
        target = next(key for key, count in counts_by_arm.items() if count > 1)
        target_arms = tuple(
            arm for arm in raw_arms if (arm.comparison_id, arm.arm_id) == target
        )
        request_deliveries = tuple(arm.delivery_id for arm in target_arms[:1])
        comparisons = self.tools.get_ab_comparisons(
            request_deliveries,
            date(2027, 1, 1),
        )
        comparison = next(item for item in comparisons if item.comparison_id == target[0])
        retrieved = tuple(arm for arm in comparison.arms if arm.arm_id == target[1])
        self.assertEqual({arm.delivery_id for arm in retrieved}, {arm.delivery_id for arm in target_arms})
        self.assertTrue(comparison.complete)

    def test_duplicate_snapshots_keep_latest_compatible_record_only(self) -> None:
        first = _outcome(
            "first", date(2026, 1, 1), 8, definition="complete cohort"
        )
        replacement = _outcome(
            "replacement", date(2026, 1, 2), 5, definition="complete cohort"
        )
        different_definition = _outcome(
            "incompatible", date(2026, 1, 3), 9, definition="rolling window"
        )
        selected = latest_outcome_snapshots((first, replacement, different_definition))
        self.assertEqual({report.report_id for report in selected}, {"replacement", "incompatible"})
        self.assertEqual({report.count for report in selected}, {5, 9})

        old_secondary = _secondary("old", date(2026, 1, 1), 2, 10)
        new_secondary = _secondary("new", date(2026, 1, 2), 0, 10)
        latest = latest_secondary_snapshots((old_secondary, new_secondary))
        self.assertEqual(len(latest), 1)
        self.assertEqual(latest[0].report_id, "new")
        self.assertEqual(latest[0].numerator, 0)

    def test_actual_signed_snapshot_history_is_not_added_together(self) -> None:
        evidence = self.tools.get_outcome_evidence(
            ["delivery_1061"],
            date(2026, 1, 30),
        )
        matching = tuple(
            item
            for item in evidence
            if item.report.event == "confirmed_eligible_kit_request"
        )
        self.assertEqual(len(matching), 3)
        self.assertEqual(
            {item.report.count for item in matching},
            {13, 23, 27},
        )
        self.assertTrue(all(item.report.report_id for item in matching))

    def test_worked_examples_ground_null_settlement_handling(self) -> None:
        cutoff = date(2026, 6, 5)
        outcomes = self.tools.get_outcome_evidence(["delivery_01"], cutoff)
        known_outcome = next(
            item for item in outcomes if item.report.report_id == "outcome-report_02"
        )
        self.assertIsNone(known_outcome.report.settles_on)
        self.assertEqual(known_outcome.report.count, 12)
        self.assertEqual(known_outcome.status, EvidenceStatus.CONFIRMED)

        secondary = self.tools.get_secondary_evidence(
            ["delivery_01", "delivery_04"],
            cutoff,
        )
        known_secondary = next(
            item for item in secondary if item.report.report_id == "secondary-report_01"
        )
        pending_secondary = next(
            item for item in secondary if item.report.report_id == "secondary-report_04"
        )
        self.assertIsNone(known_secondary.report.settles_on)
        self.assertEqual(known_secondary.status, EvidenceStatus.CONFIRMED)
        self.assertIsNone(pending_secondary.report.numerator)
        self.assertEqual(pending_secondary.status, EvidenceStatus.PENDING)

    def test_evidence_records_and_references_preserve_source_ids(self) -> None:
        bundle = self.tools.build_evidence_bundle("case_01", "sample")
        reference_ids = {reference.source_id for reference in bundle.evidence_refs}
        self.assertIn(bundle.request.case_id, reference_ids)
        self.assertIn(bundle.campaign_brief.campaign_id, reference_ids)
        self.assertTrue(all(scope.scope_id in reference_ids for scope in bundle.scopes))
        self.assertTrue(
            all(item.report.report_id in reference_ids for item in bundle.client.outcomes)
        )
        self.assertTrue(
            all(
                arm.source_id in reference_ids
                for comparison in bundle.comparisons
                for arm in comparison.arms
            )
        )

    def test_media_paths_are_confined_and_missing_media_is_explicit(self) -> None:
        campaign_ids = {request.campaign_id for request in self.repository.get_scored_requests()}
        ads = tuple(
            ad
            for campaign_id in campaign_ids
            for ad in self.repository.get_ad_catalog(campaign_id)
        )
        ad_with_media = next(ad for ad in ads if ad.media_path)
        metadata = self.tools.get_creative_metadata(ad_with_media.ad_id)
        self.assertTrue(metadata.resolved_media_paths or metadata.missing_media_paths)
        self.assertTrue(
            all(path.is_relative_to(self.repository.media_dir) for path in metadata.resolved_media_paths)
        )
        self.assertTrue(all(path.is_file() for path in metadata.resolved_media_paths))
        empty_path_ad = next(ad for ad in ads if not ad.media_path)
        empty_metadata = self.tools.get_creative_metadata(empty_path_ad.ad_id)
        self.assertFalse(empty_metadata.resolved_media_paths)
        self.assertFalse(empty_metadata.missing_media_paths)
        multi_asset_ad = next(ad for ad in ads if len(ad.media_path.splitlines()) > 1)
        multi_asset_metadata = self.tools.get_creative_metadata(multi_asset_ad.ad_id)
        self.assertEqual(
            len(multi_asset_metadata.resolved_media_paths)
            + len(multi_asset_metadata.missing_media_paths),
            len([path for path in multi_asset_ad.media_path.splitlines() if path.strip()]),
        )
        with self.assertRaises(ValueError):
            self.repository.resolve_media_path("../outside.mp4")
        with self.assertRaises(ValueError):
            self.repository.resolve_media_path("C:\\outside.mp4")
        with self.assertRaises(FileNotFoundError):
            self.repository.resolve_media_path("media/__missing_fixture__.mp4")

    def test_bundle_serializes_to_json_without_losing_status_or_ids(self) -> None:
        bundle = self.tools.build_evidence_bundle("case_01", "sample")
        encoded = json.dumps(bundle.to_dict())
        decoded = json.loads(encoded)
        self.assertEqual(decoded["request"]["case_id"], "case_01")
        self.assertTrue(decoded["evidence_refs"])
        self.assertIn(
            decoded["client"]["outcomes"][0]["status"],
            {status.value for status in EvidenceStatus},
        )
        self.assertIsInstance(decoded["request"]["as_of"], str)


if __name__ == "__main__":
    unittest.main()
