"""Typed, provider-independent tools for later agent invocation."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Sequence

from code.models import (
    Ad,
    ApplicableLimits,
    CampaignBrief,
    ComparisonEvidence,
    CreativeMetadata,
    Delivery,
    EvidenceBundle,
    MarketingRequest,
    OutcomeEvidence,
    Scope,
    SecondaryEvidence,
    VideoSegment,
)
from code.tools.evidence import EvidenceRetriever
from code.tools.repository import CampaignRepository, RequestSource


class AgentTools:
    """Expose reusable data retrieval methods without an LLM dependency."""

    def __init__(self, repository: CampaignRepository) -> None:
        self.repository = repository
        self.evidence = EvidenceRetriever(repository)

    def get_marketing_request(
        self,
        case_id: str,
        source: RequestSource = "scored",
    ) -> MarketingRequest:
        return self.repository.get_marketing_request(case_id, source)

    def get_campaign_brief(self, campaign_id: str) -> CampaignBrief:
        return self.repository.get_campaign_brief(campaign_id)

    def get_case_scopes(self, case_id: str) -> tuple[Scope, ...]:
        return self.repository.get_case_scopes(case_id)

    def get_ad_catalog(
        self,
        campaign_id: str,
        include_peers: bool = True,
    ) -> tuple[Ad, ...]:
        return self.repository.get_ad_catalog(campaign_id, include_peers)

    def get_delivery_history(
        self,
        scope_ids: Sequence[str],
        as_of: date,
        ad_ids: Sequence[str] = (),
    ) -> tuple[Delivery, ...]:
        deliveries = {
            delivery.delivery_id: delivery
            for delivery in self.evidence.deliveries_for_scopes(scope_ids, as_of)
        }
        deliveries.update(
            {
                delivery.delivery_id: delivery
                for delivery in self.evidence.deliveries_for_ads(ad_ids, as_of)
            }
        )
        return tuple(
            sorted(deliveries.values(), key=lambda item: (item.delivery_date, item.delivery_id))
        )

    def get_outcome_evidence(
        self,
        delivery_ids: Sequence[str],
        as_of: date,
    ) -> tuple[OutcomeEvidence, ...]:
        return self.evidence.outcome_evidence(delivery_ids, as_of)

    def get_secondary_evidence(
        self,
        delivery_ids: Sequence[str],
        as_of: date,
    ) -> tuple[SecondaryEvidence, ...]:
        return self.evidence.secondary_evidence(delivery_ids, as_of)

    def get_applicable_limits(self, case_id: str, as_of: date) -> ApplicableLimits:
        return self.evidence.limits_for_case(case_id, as_of)

    def get_ab_comparisons(
        self,
        delivery_ids: Sequence[str],
        as_of: date,
    ) -> tuple[ComparisonEvidence, ...]:
        return self.evidence.comparisons_for_deliveries(delivery_ids, as_of)

    def get_video_segment_evidence(
        self,
        delivery_ids: Sequence[str],
        as_of: date,
    ) -> tuple[VideoSegment, ...]:
        return self.evidence.video_segments(delivery_ids, as_of)

    def get_creative_metadata(self, ad_id: str) -> CreativeMetadata:
        ad = self.repository.get_ad(ad_id)
        resolved_paths: list[Path] = []
        missing_paths: list[str] = []
        for media_path in (part.strip() for part in ad.media_path.splitlines()):
            if not media_path:
                continue
            try:
                resolved = self.repository.resolve_media_path(media_path)
            except FileNotFoundError:
                missing_paths.append(media_path)
            else:
                if resolved is not None:
                    resolved_paths.append(resolved)
        return CreativeMetadata(
            ad=ad,
            resolved_media_paths=tuple(resolved_paths),
            missing_media_paths=tuple(missing_paths),
        )

    def build_evidence_bundle(
        self,
        case_id: str,
        source: RequestSource = "scored",
    ) -> EvidenceBundle:
        request = self.get_marketing_request(case_id, source)
        return self.evidence.build_bundle(request)
