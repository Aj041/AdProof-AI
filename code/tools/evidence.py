"""Point-in-time retrieval and provenance-preserving evidence assembly."""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Iterable, Sequence

from code.models import (
    ABTestArm,
    Ad,
    AdLimit,
    ApplicableLimits,
    ComparisonEvidence,
    Delivery,
    EvidenceBundle,
    EvidenceGap,
    EvidencePartition,
    EvidenceReference,
    EvidenceStatus,
    MarketingRequest,
    OutcomeEvidence,
    OutcomeReport,
    Scope,
    SecondaryEvidence,
    SecondaryReport,
    VideoSegment,
)
from code.tools.repository import CampaignRepository


def latest_outcome_snapshots(
    reports: Iterable[OutcomeReport],
) -> tuple[OutcomeReport, ...]:
    """Keep the newest revision per exact measurement definition, never sum snapshots."""
    selected: dict[tuple[str, str, str, str | None], OutcomeReport] = {}
    for report in reports:
        key = (
            report.delivery_id,
            report.event,
            report.stage,
            report.measurement_definition,
        )
        previous = selected.get(key)
        if previous is None or (report.reported_on, report.report_id) > (
            previous.reported_on,
            previous.report_id,
        ):
            selected[key] = report
    return tuple(
        sorted(
            selected.values(),
            key=lambda report: (
                report.delivery_id,
                report.event,
                report.stage,
                report.measurement_definition or "",
                report.reported_on,
                report.report_id,
            ),
        )
    )


def latest_secondary_snapshots(
    reports: Iterable[SecondaryReport],
) -> tuple[SecondaryReport, ...]:
    """Keep the newest revision for each delivery, metric, and observation window."""
    selected: dict[tuple[str, str, int], SecondaryReport] = {}
    for report in reports:
        key = (report.delivery_id, report.metric, report.window_days)
        previous = selected.get(key)
        if previous is None or (report.reported_on, report.report_id) > (
            previous.reported_on,
            previous.report_id,
        ):
            selected[key] = report
    return tuple(
        sorted(
            selected.values(),
            key=lambda report: (
                report.delivery_id,
                report.metric,
                report.window_days,
                report.reported_on,
                report.report_id,
            ),
        )
    )


def applicable_limits(
    limits: Iterable[AdLimit],
    as_of: date,
) -> tuple[AdLimit, ...]:
    return tuple(
        limit
        for limit in limits
        if limit.effective_on <= as_of and limit.reported_on <= as_of
    )


def _has_open_measurement_note(definition: str | None) -> bool:
    if not definition:
        return False
    normalized = definition.casefold()
    return any(
        marker in normalized
        for marker in (
            "still open",
            "pending",
            "awaiting",
            "not yet settled",
            "review remains open",
        )
    )


def outcome_status(report: OutcomeReport, as_of: date) -> EvidenceStatus:
    if report.settles_on is not None and report.settles_on > as_of:
        return EvidenceStatus.PENDING
    if _has_open_measurement_note(report.measurement_definition):
        return EvidenceStatus.PENDING
    if report.count is None:
        return EvidenceStatus.UNAVAILABLE
    return EvidenceStatus.CONFIRMED


def secondary_status(report: SecondaryReport, as_of: date) -> EvidenceStatus:
    if report.settles_on is not None and report.settles_on > as_of:
        return EvidenceStatus.PENDING
    if report.numerator is None or report.denominator is None or report.denominator == 0:
        return EvidenceStatus.UNAVAILABLE
    return EvidenceStatus.CONFIRMED


class EvidenceRetriever:
    def __init__(self, repository: CampaignRepository) -> None:
        self.repository = repository

    def deliveries_for_scopes(
        self,
        scope_ids: Sequence[str],
        as_of: date,
    ) -> tuple[Delivery, ...]:
        return tuple(
            delivery
            for delivery in self.repository.get_deliveries_by_scope_ids(tuple(scope_ids))
            if delivery.delivery_date <= as_of
        )

    def deliveries_for_ads(
        self,
        ad_ids: Sequence[str],
        as_of: date,
    ) -> tuple[Delivery, ...]:
        return tuple(
            delivery
            for delivery in self.repository.get_deliveries_by_ad_ids(tuple(ad_ids))
            if delivery.delivery_date <= as_of
        )

    def outcome_evidence(
        self,
        delivery_ids: Sequence[str],
        as_of: date,
    ) -> tuple[OutcomeEvidence, ...]:
        visible_ids = self._visible_delivery_ids(delivery_ids, as_of)
        reports = (
            report
            for report in self.repository.get_outcomes_by_delivery_ids(visible_ids)
            if report.reported_on <= as_of
        )
        return tuple(
            OutcomeEvidence(report=report, status=outcome_status(report, as_of))
            for report in latest_outcome_snapshots(reports)
        )

    def secondary_evidence(
        self,
        delivery_ids: Sequence[str],
        as_of: date,
    ) -> tuple[SecondaryEvidence, ...]:
        visible_ids = self._visible_delivery_ids(delivery_ids, as_of)
        reports = (
            report
            for report in self.repository.get_secondary_by_delivery_ids(visible_ids)
            if report.reported_on <= as_of
        )
        return tuple(
            SecondaryEvidence(report=report, status=secondary_status(report, as_of))
            for report in latest_secondary_snapshots(reports)
        )

    def video_segments(
        self,
        delivery_ids: Sequence[str],
        as_of: date,
    ) -> tuple[VideoSegment, ...]:
        visible_ids = self._visible_delivery_ids(delivery_ids, as_of)
        return tuple(
            segment
            for segment in self.repository.get_video_segments_by_delivery_ids(visible_ids)
            if segment.reported_on <= as_of
        )

    def limits_for_case(self, case_id: str, as_of: date) -> ApplicableLimits:
        scopes = self.repository.get_case_scopes(case_id)
        limits = self.repository.get_ad_limits_by_scope_ids(
            tuple(scope.scope_id for scope in scopes)
        )
        return ApplicableLimits(scopes=scopes, ad_limits=applicable_limits(limits, as_of))

    def comparisons_for_deliveries(
        self,
        delivery_ids: Sequence[str],
        as_of: date,
    ) -> tuple[ComparisonEvidence, ...]:
        visible_seed_ids = self._visible_delivery_ids(delivery_ids, as_of)
        seed_arms = tuple(
            arm
            for arm in self.repository.get_ab_arms_by_delivery_ids(visible_seed_ids)
            if arm.reported_on <= as_of
        )
        comparison_ids = tuple(sorted({arm.comparison_id for arm in seed_arms}))
        if not comparison_ids:
            return ()

        all_arms = self.repository.get_ab_arms_by_comparison_ids(comparison_ids)
        visible_arms = tuple(arm for arm in all_arms if arm.reported_on <= as_of)
        arm_delivery_ids = tuple(sorted({arm.delivery_id for arm in visible_arms}))
        visible_deliveries = tuple(
            delivery
            for delivery in self.repository.get_deliveries_by_ids(arm_delivery_ids)
            if delivery.delivery_date <= as_of
        )
        delivery_by_id = {delivery.delivery_id: delivery for delivery in visible_deliveries}
        visible_arms = tuple(
            arm for arm in visible_arms if arm.delivery_id in delivery_by_id
        )

        grouped_arms: dict[str, list[ABTestArm]] = defaultdict(list)
        for arm in visible_arms:
            grouped_arms[arm.comparison_id].append(arm)

        results: list[ComparisonEvidence] = []
        for comparison_id in comparison_ids:
            arms = tuple(grouped_arms.get(comparison_id, ()))
            comparison_deliveries = tuple(
                delivery_by_id[delivery_id]
                for delivery_id in sorted({arm.delivery_id for arm in arms})
            )
            client, peers, unclassified = self._partition(
                comparison_deliveries,
                as_of,
            )
            results.append(
                ComparisonEvidence(
                    comparison_id=comparison_id,
                    arms=arms,
                    client=client,
                    peers=peers,
                    unclassified_delivery_ids=tuple(
                        delivery.delivery_id for delivery in unclassified
                    ),
                    complete=len({arm.arm_id for arm in arms}) >= 2,
                )
            )
        return tuple(results)

    def build_bundle(self, request: MarketingRequest) -> EvidenceBundle:
        scopes = self.repository.get_case_scopes(request.case_id)
        deliveries = self.deliveries_for_scopes(
            tuple(scope.scope_id for scope in scopes),
            request.as_of,
        )
        catalog = self.repository.get_ad_catalog(request.campaign_id)
        peer_ad_ids = tuple(ad.ad_id for ad in catalog if ad.ad_source == "peer")
        peer_deliveries = self.deliveries_for_ads(peer_ad_ids, request.as_of)
        deliveries_by_id = {delivery.delivery_id: delivery for delivery in deliveries}
        deliveries_by_id.update(
            {delivery.delivery_id: delivery for delivery in peer_deliveries}
        )
        all_deliveries = tuple(
            sorted(
                deliveries_by_id.values(),
                key=lambda delivery: (delivery.delivery_date, delivery.delivery_id),
            )
        )
        request_scope_ids = {scope.scope_id for scope in scopes}
        peer_scopes = self.repository.get_scopes_by_ids(
            tuple(
                sorted(
                    {
                        delivery.scope_id
                        for delivery in peer_deliveries
                        if delivery.scope_id not in request_scope_ids
                    }
                )
            )
        )
        client, peers, unclassified = self._partition(
            all_deliveries,
            request.as_of,
            catalog_ads=catalog,
        )
        limits = self.limits_for_case(request.case_id, request.as_of)
        comparisons = self.comparisons_for_deliveries(
            tuple(delivery.delivery_id for delivery in all_deliveries),
            request.as_of,
        )
        evidence_refs = self._collect_references(
            request=request,
            scopes=scopes,
            peer_scopes=peer_scopes,
            client=client,
            peers=peers,
            unclassified=unclassified,
            ad_limits=limits.ad_limits,
            comparisons=comparisons,
        )
        gaps = self._collect_gaps(
            client.deliveries + unclassified,
            client,
            peers,
            unclassified,
            expected_event=request.success_event,
            expected_secondary=request.secondary_metric,
        )
        return EvidenceBundle(
            request=request,
            campaign_brief=self.repository.get_campaign_brief(request.campaign_id),
            scopes=scopes,
            peer_scopes=peer_scopes,
            client=client,
            peers=peers,
            unclassified_deliveries=unclassified,
            ad_limits=limits.ad_limits,
            comparisons=comparisons,
            evidence_gaps=gaps,
            evidence_refs=evidence_refs,
        )

    def _visible_delivery_ids(
        self,
        delivery_ids: Sequence[str],
        as_of: date,
    ) -> tuple[str, ...]:
        deliveries = self.repository.get_deliveries_by_ids(tuple(delivery_ids))
        return tuple(
            delivery.delivery_id
            for delivery in deliveries
            if delivery.delivery_date <= as_of
        )

    def _partition(
        self,
        deliveries: tuple[Delivery, ...],
        as_of: date,
        catalog_ads: tuple[Ad, ...] = (),
    ) -> tuple[EvidencePartition, EvidencePartition, tuple[Delivery, ...]]:
        delivery_ids = tuple(delivery.delivery_id for delivery in deliveries)
        ad_ids = tuple(
            sorted(
                {ad.ad_id for ad in catalog_ads}
                | {delivery.ad_id for delivery in deliveries}
            )
        )
        ads = self.repository.get_ads_by_ids(ad_ids)
        scopes = self.repository.get_scopes_by_ids(
            tuple(sorted({delivery.scope_id for delivery in deliveries}))
        )
        ads_by_id = {ad.ad_id: ad for ad in ads}
        client_ads = tuple(ad for ad in ads if ad.ad_source == "campaign")
        peer_ads = tuple(ad for ad in ads if ad.ad_source == "peer")
        client_deliveries = tuple(
            delivery
            for delivery in deliveries
            if delivery.ad_id in ads_by_id
            and ads_by_id[delivery.ad_id].ad_source == "campaign"
        )
        peer_deliveries = tuple(
            delivery
            for delivery in deliveries
            if delivery.ad_id in ads_by_id
            and ads_by_id[delivery.ad_id].ad_source == "peer"
        )
        classified = {delivery.delivery_id for delivery in client_deliveries + peer_deliveries}
        unclassified = tuple(
            delivery for delivery in deliveries if delivery.delivery_id not in classified
        )

        outcome_items = self.outcome_evidence(delivery_ids, as_of)
        secondary_items = self.secondary_evidence(delivery_ids, as_of)
        video_items = self.video_segments(delivery_ids, as_of)
        client_ids = {delivery.delivery_id for delivery in client_deliveries}
        peer_ids = {delivery.delivery_id for delivery in peer_deliveries}
        client_scope_ids = {delivery.scope_id for delivery in client_deliveries}
        peer_scope_ids = {delivery.scope_id for delivery in peer_deliveries}
        client = EvidencePartition(
            scopes=tuple(scope for scope in scopes if scope.scope_id in client_scope_ids),
            ads=client_ads,
            deliveries=client_deliveries,
            outcomes=tuple(item for item in outcome_items if item.report.delivery_id in client_ids),
            secondary_reports=tuple(
                item for item in secondary_items if item.report.delivery_id in client_ids
            ),
            video_segments=tuple(
                item for item in video_items if item.delivery_id in client_ids
            ),
        )
        peers = EvidencePartition(
            scopes=tuple(scope for scope in scopes if scope.scope_id in peer_scope_ids),
            ads=peer_ads,
            deliveries=peer_deliveries,
            outcomes=tuple(item for item in outcome_items if item.report.delivery_id in peer_ids),
            secondary_reports=tuple(
                item for item in secondary_items if item.report.delivery_id in peer_ids
            ),
            video_segments=tuple(
                item for item in video_items if item.delivery_id in peer_ids
            ),
        )
        return client, peers, unclassified

    @staticmethod
    def _collect_gaps(
        deliveries: tuple[Delivery, ...],
        client: EvidencePartition,
        peers: EvidencePartition,
        unclassified: tuple[Delivery, ...],
        expected_event: str,
        expected_secondary: str,
    ) -> tuple[EvidenceGap, ...]:
        all_outcomes = client.outcomes + peers.outcomes
        all_secondary = client.secondary_reports + peers.secondary_reports
        gaps: list[EvidenceGap] = []
        for delivery in deliveries:
            if delivery in unclassified:
                gaps.append(
                    EvidenceGap(
                        source_type="ad_metadata",
                        delivery_id=delivery.delivery_id,
                        expected_metric="ad_id",
                        status=EvidenceStatus.UNAVAILABLE,
                        detail=f"No ad catalog record found for {delivery.ad_id}.",
                    )
                )
            if not any(
                item.report.delivery_id == delivery.delivery_id
                and item.report.event == expected_event
                and item.report.stage == "outcome"
                for item in all_outcomes
            ):
                gaps.append(
                    EvidenceGap(
                        source_type="outcome_report",
                        delivery_id=delivery.delivery_id,
                        expected_metric=expected_event,
                        status=EvidenceStatus.UNAVAILABLE,
                        detail="No matching outcome report was available by the cutoff.",
                    )
                )
            if not any(
                item.report.delivery_id == delivery.delivery_id
                and item.report.metric == expected_secondary
                for item in all_secondary
            ):
                gaps.append(
                    EvidenceGap(
                        source_type="secondary_report",
                        delivery_id=delivery.delivery_id,
                        expected_metric=expected_secondary,
                        status=EvidenceStatus.UNAVAILABLE,
                        detail="No matching secondary report was available by the cutoff.",
                    )
                )
        return tuple(gaps)

    @staticmethod
    def _collect_references(
        request: MarketingRequest,
        scopes: tuple[Scope, ...],
        peer_scopes: tuple[Scope, ...],
        client: EvidencePartition,
        peers: EvidencePartition,
        unclassified: tuple[Delivery, ...],
        ad_limits: tuple[AdLimit, ...],
        comparisons: tuple[ComparisonEvidence, ...],
    ) -> tuple[EvidenceReference, ...]:
        references: dict[tuple[str, str], EvidenceReference] = {}

        def add(source_id: str, source_type: str, detail: str) -> None:
            references[(source_type, source_id)] = EvidenceReference(
                source_id=source_id,
                source_type=source_type,
                detail=detail,
            )

        add(request.case_id, "marketing_request", "Request fields and evidence cutoff.")
        add(request.campaign_id, "campaign_brief", "Campaign brief.")
        for scope in scopes:
            add(scope.scope_id, "scope", "Case delivery eligibility and scope limits.")
        for scope in peer_scopes:
            add(scope.scope_id, "peer_scope", "Peer benchmark scope; not spend eligibility.")
        for partition in (client, peers):
            for scope in partition.scopes:
                add(
                    scope.scope_id,
                    "scope",
                    "Scope dimensions for associated historical delivery.",
                )
            for ad in partition.ads:
                add(ad.ad_id, "ad", "Creative catalog metadata.")
            for delivery in partition.deliveries:
                add(delivery.delivery_id, "delivery", "Historical delivery and spend.")
            for item in partition.outcomes:
                add(item.report.report_id, "outcome_report", "Outcome snapshot.")
            for item in partition.secondary_reports:
                add(item.report.report_id, "secondary_report", "Secondary metric snapshot.")
            for segment in partition.video_segments:
                add(segment.segment_report_id, "video_segment", "Timestamped video evidence.")
        for delivery in unclassified:
            add(delivery.delivery_id, "delivery", "Historical delivery without ad metadata.")
        for limit in ad_limits:
            add(limit.limit_id, "ad_limit", "Effective, reported ad/scope limit.")
        for comparison in comparisons:
            for arm in comparison.arms:
                add(arm.source_id, "ab_test_arm", "Comparison arm and delivery assignment.")
            for partition in (comparison.client, comparison.peers):
                for scope in partition.scopes:
                    add(
                        scope.scope_id,
                        "scope",
                        "Comparison delivery scope dimensions.",
                    )
                for ad in partition.ads:
                    add(ad.ad_id, "ad", "Creative catalog metadata for comparison evidence.")
                for delivery in partition.deliveries:
                    add(delivery.delivery_id, "delivery", "Completed-comparison delivery.")
                for item in partition.outcomes:
                    add(item.report.report_id, "outcome_report", "Comparison outcome snapshot.")
                for item in partition.secondary_reports:
                    add(
                        item.report.report_id,
                        "secondary_report",
                        "Comparison secondary metric snapshot.",
                    )
                for segment in partition.video_segments:
                    add(segment.segment_report_id, "video_segment", "Comparison video evidence.")
        return tuple(
            sorted(references.values(), key=lambda reference: (reference.source_type, reference.source_id))
        )
