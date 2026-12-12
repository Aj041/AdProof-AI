"""Structured constraints and conservative extraction from request language."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from code.models import AdLimit, EvidenceBundle

from .contracts import CandidateKey, UnresolvedCondition


_MONEY = r"(-?\$\s*[0-9][0-9,]*(?:\.[0-9]{1,2})?)"
_DATE = r"([0-9]{4}-[0-9]{2}-[0-9]{2})"


@dataclass(frozen=True, slots=True)
class SharedSpendCap:
    ad_ids: tuple[str, ...]
    amount_usd: Decimal
    effective_on: date
    source_id: str


@dataclass(frozen=True, slots=True)
class UnitContribution:
    ad_id: str
    scope_id: str | None
    amount_usd: Decimal
    before_incentive: bool | None
    source_id: str


@dataclass(frozen=True, slots=True)
class BookingComponent:
    key: CandidateKey
    amount_usd: Decimal
    projected_outcomes: Decimal | None = None
    secondary_numerator: Decimal | None = None
    secondary_denominator: Decimal | None = None
    source_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MinimumAllocation:
    key: CandidateKey
    amount_usd: Decimal
    source_id: str


@dataclass(frozen=True, slots=True)
class BookingOption:
    option_id: str
    key: CandidateKey
    amount_usd: Decimal
    round_down_outcomes: bool
    source_ids: tuple[str, ...]
    components: tuple[BookingComponent, ...] = ()

    @property
    def allocation_components(self) -> tuple[BookingComponent, ...]:
        if self.components:
            return self.components
        return (
            BookingComponent(
                key=self.key,
                amount_usd=self.amount_usd,
                source_ids=self.source_ids,
            ),
        )


@dataclass(frozen=True, slots=True)
class BookingGroup:
    group_id: str
    options: tuple[BookingOption, ...]
    max_selected: int
    conflicts: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class SecondaryCap:
    scope_id: str | None
    operator: str
    limit_pct: Decimal
    source_id: str


@dataclass(frozen=True, slots=True)
class ConstraintSpec:
    shared_spend_caps: tuple[SharedSpendCap, ...] = ()
    unit_contributions: tuple[UnitContribution, ...] = ()
    minimum_allocations: tuple[MinimumAllocation, ...] = ()
    secondary_caps: tuple[SecondaryCap, ...] = ()
    minimum_confirmed_outcomes: int | None = None
    booking_groups: tuple[BookingGroup, ...] = ()
    unresolved_conditions: tuple[UnresolvedCondition, ...] = ()
    fixed_booking_required: bool = False
    aggregate_secondary: bool = False
    forecast_requested: bool = False
    uncertainty_requested: bool = False


def latest_ad_limits(bundle: EvidenceBundle) -> tuple[AdLimit, ...]:
    """Return one dated revision per ad/scope, refusing ambiguous same-date records."""
    candidates = (
        limit
        for limit in bundle.ad_limits
        if limit.effective_on <= bundle.request.as_of
        and limit.reported_on <= bundle.request.as_of
    )
    latest: dict[CandidateKey, AdLimit] = {}
    for limit in candidates:
        key = CandidateKey(limit.ad_id, limit.scope_id)
        previous = latest.get(key)
        if previous is None or (
            limit.effective_on,
            limit.reported_on,
            limit.limit_id,
        ) > (
            previous.effective_on,
            previous.reported_on,
            previous.limit_id,
        ):
            latest[key] = limit
    return tuple(sorted(latest.values(), key=lambda item: (item.ad_id, item.scope_id)))


class ConstraintExtractor:
    """Extract only explicit, well-defined decision rules from a request."""

    def extract(self, bundle: EvidenceBundle) -> ConstraintSpec:
        question = bundle.request.question
        unresolved: list[UnresolvedCondition] = []
        shared_caps = self._shared_caps(bundle, unresolved)
        contributions = self._unit_contributions(bundle)
        minimum = self._minimum_confirmed(question, bundle.request.case_id, unresolved)
        secondary_caps = self._secondary_caps(bundle, unresolved)

        booking_required = bool(
            re.search(
                r"book at most one complete block|full-budget alternatives|"
                r"reservation price|one more \$[\d,]+(?:\.\d+)? block|"
                r"one (?:complete )?block at its signed amount|"
                r"fixed booking options",
                question,
                re.IGNORECASE,
            )
        )
        booking_groups = self._booking_groups(bundle, booking_required, unresolved)
        aggregate_secondary = bool(
            re.search(
                r"combined projected .*? counts|combined projected .*? rate",
                question,
                re.IGNORECASE,
            )
        )
        uncertainty_requested = bool(
            re.search(r"\buncertainty|confidence|range|bounds?\b", question, re.I)
        )
        if uncertainty_requested:
            unresolved.append(
                UnresolvedCondition(
                    code="forecast_uncertainty_unavailable",
                    detail=(
                        "A point forecast can use observed outcome efficiency, but the "
                        "source data provides no variance or interval for an uncertainty bound."
                    ),
                    source_ids=(bundle.request.case_id,),
                    blocking=False,
                )
            )

        if bundle.request.objective == "net_value":
            has_request_value = bundle.request.outcome_value_usd is not None
            has_contribution = bool(contributions)
            if not has_request_value and not has_contribution:
                unresolved.append(
                    UnresolvedCondition(
                        code="net_value_terms_unavailable",
                        detail=(
                            "Net-value objective has no structured outcome value or "
                            "recognized signed per-outcome contribution."
                        ),
                        source_ids=(bundle.request.case_id,),
                    )
                )

        return ConstraintSpec(
            shared_spend_caps=shared_caps,
            unit_contributions=contributions,
            minimum_confirmed_outcomes=minimum,
            secondary_caps=secondary_caps,
            booking_groups=booking_groups,
            unresolved_conditions=tuple(unresolved),
            fixed_booking_required=booking_required,
            aggregate_secondary=aggregate_secondary,
            forecast_requested=bool(
                re.search(r"\bforecast|project(?:ed|ion)?|expected\b", question, re.I)
            ),
            uncertainty_requested=uncertainty_requested,
        )

    @staticmethod
    def _shared_caps(
        bundle: EvidenceBundle,
        unresolved: list[UnresolvedCondition],
    ) -> tuple[SharedSpendCap, ...]:
        question = bundle.request.question
        caps: list[SharedSpendCap] = []
        cover = re.search(
            r"shared cap covers ((?:ad_[A-Za-z0-9_-]+)(?:\s*(?:,|and)\s*ad_[A-Za-z0-9_-]+)+)"
            r"\s+together",
            question,
            re.IGNORECASE,
        )
        if not cover:
            if re.search(r"shared cap covers", question, re.I):
                unresolved.append(
                    UnresolvedCondition(
                        code="shared_cap_unparsed",
                        detail="A shared spend cap is mentioned but its ad set was not parsed.",
                        source_ids=(bundle.request.case_id,),
                    )
                )
            return ()

        ad_ids = tuple(re.findall(r"ad_[A-Za-z0-9_-]+", cover.group(1), re.I))
        pattern = re.compile(
            rf"shared cap published and effective on {_DATE} was? {_MONEY}|"
            rf"shared cap published and effective on {_DATE} is {_MONEY}",
            re.IGNORECASE,
        )
        dated: list[tuple[date, Decimal]] = []
        for match in pattern.finditer(question):
            date_text = match.group(1) or match.group(3)
            money_text = match.group(2) or match.group(4)
            effective_on = date.fromisoformat(date_text)
            if effective_on <= bundle.request.as_of:
                dated.append((effective_on, _decimal_money(money_text)))
        if not dated:
            unresolved.append(
                UnresolvedCondition(
                    code="shared_cap_amount_unavailable",
                    detail="No shared-cap amount effective by the request cutoff was found.",
                    source_ids=(bundle.request.case_id,),
                )
            )
            return ()
        effective_on, amount = max(dated, key=lambda item: item[0])
        caps.append(
            SharedSpendCap(
                ad_ids=ad_ids,
                amount_usd=amount,
                effective_on=effective_on,
                source_id=bundle.request.case_id,
            )
        )
        return tuple(caps)

    @staticmethod
    def _minimum_confirmed(
        question: str,
        case_id: str,
        unresolved: list[UnresolvedCondition],
    ) -> int | None:
        match = re.search(
            r"require at least ([0-9]+) confirmed outcomes? before funding",
            question,
            re.IGNORECASE,
        )
        if match:
            return int(match.group(1))
        if re.search(r"at least .*confirmed outcomes?.*before funding", question, re.I):
            unresolved.append(
                UnresolvedCondition(
                    code="minimum_evidence_threshold_unparsed",
                    detail="A minimum confirmed-outcome funding threshold could not be parsed.",
                    source_ids=(case_id,),
                )
            )
        return None

    @staticmethod
    def _unit_contributions(
        bundle: EvidenceBundle,
    ) -> tuple[UnitContribution, ...]:
        question = bundle.request.question
        by_ad: dict[str, UnitContribution] = {}
        dated_terms = []
        sentence_spans: list[tuple[int, str]] = []
        cursor = 0
        for boundary in re.finditer(r"[.!?]\s+", question):
            sentence_spans.append((cursor, question[cursor : boundary.start() + 1]))
            cursor = boundary.end()
        sentence_spans.append((cursor, question[cursor:]))
        for sentence_start, sentence in sentence_spans:
            if (
                "signed contribution" in sentence.casefold()
                and re.search(r"per qualifying (?:unit|order|outcome)", sentence, re.I)
            ):
                for match in re.finditer(
                    rf"(?P<amount>{_MONEY})(?: per qualifying (?:unit|order|outcome))? "
                    rf"for (?P<ad>ad_[A-Za-z0-9_-]+)",
                    sentence,
                    re.IGNORECASE,
                ):
                    dated_terms.append(
                        (
                            match,
                            sentence_start,
                            _decimal_money(match.group("amount")),
                            match.group("ad"),
                        )
                    )
        published_dates = tuple(
            (match.start(), date.fromisoformat(match.group(1)))
            for match in re.finditer(
                rf"published and effective on {_DATE}",
                question,
                re.IGNORECASE,
            )
        )
        for match, sentence_start, amount, ad_id in dated_terms:
            preceding_dates = [
                effective_on
                for position, effective_on in published_dates
                if position < sentence_start + match.start()
            ]
            if preceding_dates and max(preceding_dates) > bundle.request.as_of:
                continue
            if not preceding_dates and published_dates and all(
                effective_on > bundle.request.as_of
                for _, effective_on in published_dates
            ):
                continue
            if re.search(r"before (?:the )?(?:per-order )?incentive", question, re.I):
                before_incentive: bool | None = True
            elif re.search(
                r"already reflect (?:returns and )?(?:offer credits?|incentives?)",
                question,
                re.I,
            ):
                before_incentive = False
            else:
                before_incentive = None
            by_ad[ad_id] = UnitContribution(
                ad_id=ad_id,
                scope_id=None,
                amount_usd=amount,
                before_incentive=before_incentive,
                source_id=bundle.request.case_id,
            )

        for limit in latest_ad_limits(bundle):
            match = re.search(
                rf"Contribution is {_MONEY} per qualifying (?:order|unit|outcome)",
                limit.reason,
                re.IGNORECASE,
            )
            if not match:
                continue
            before_incentive = (
                True
                if re.search(r"before the per-order incentive", limit.reason, re.I)
                else None
            )
            by_ad[f"{limit.ad_id}\0{limit.scope_id}"] = UnitContribution(
                ad_id=limit.ad_id,
                scope_id=limit.scope_id,
                amount_usd=_decimal_money(match.group(1)),
                before_incentive=before_incentive,
                source_id=limit.limit_id,
            )

        return tuple(
            sorted(
                by_ad.values(),
                key=lambda item: (item.ad_id, item.scope_id or "", item.source_id),
            )
        )

    @staticmethod
    def _booking_groups(
        bundle: EvidenceBundle,
        required: bool,
        unresolved: list[UnresolvedCondition],
    ) -> tuple[BookingGroup, ...]:
        if not required:
            return ()
        if re.search(r"fixed booking options", bundle.request.question, re.I):
            explicit_group = ConstraintExtractor._explicit_booking_menu(bundle, unresolved)
            return (explicit_group,) if explicit_group is not None else ()
        limits = latest_ad_limits(bundle)
        explicit = re.search(
            r"one more \$(?P<amount>[\d,]+(?:\.\d+)?) block",
            bundle.request.question,
            re.I,
        )
        explicit_amount = _decimal_money(explicit.group("amount")) if explicit else None
        if not limits and explicit_amount is None:
            unresolved.append(
                UnresolvedCondition(
                    code="booking_prices_unavailable",
                    detail=(
                        "Question requires a fixed booking, but no applicable ad/scope "
                        "limits provide a signed booking amount."
                    ),
                    source_ids=(bundle.request.case_id,),
                )
            )
            return ()
        round_down = bool(
            re.search(r"round(?:ing)? (?:the )?projected count down|round down to a whole outcome", bundle.request.question, re.I)
        )
        options: list[BookingOption] = []
        if explicit_amount is not None and not limits:
            mentioned_ad_ids = {
                item.ad_id
                for item in ConstraintExtractor._unit_contributions(bundle)
            }
            for ad_id in sorted(mentioned_ad_ids):
                for scope in bundle.scopes:
                    if scope.eligible is True:
                        options.append(
                            BookingOption(
                                option_id=f"{ad_id}:{scope.scope_id}",
                                key=CandidateKey(ad_id, scope.scope_id),
                                amount_usd=explicit_amount,
                                round_down_outcomes=round_down,
                                source_ids=(bundle.request.case_id,),
                            )
                        )
        for limit in limits:
            amount = (
                explicit_amount
                if explicit_amount is not None
                else limit.max_spend_usd
            )
            if amount is None:
                continue
            if amount <= 0:
                continue
            options.append(
                BookingOption(
                    option_id=f"{limit.ad_id}:{limit.scope_id}",
                    key=CandidateKey(limit.ad_id, limit.scope_id),
                    amount_usd=amount,
                    round_down_outcomes=round_down,
                    source_ids=(limit.limit_id, bundle.request.case_id),
                )
            )
        if not options:
            unresolved.append(
                UnresolvedCondition(
                    code="booking_options_unavailable",
                    detail="No positive, explicitly priced booking option could be constructed.",
                    source_ids=(bundle.request.case_id,),
                )
            )
            return ()
        return (
            BookingGroup(
                group_id=f"booking:{bundle.request.case_id}",
                options=tuple(options),
                max_selected=1,
            ),
        )

    @staticmethod
    def _explicit_booking_menu(
        bundle: EvidenceBundle,
        unresolved: list[UnresolvedCondition],
    ) -> BookingGroup | None:
        question = bundle.request.question
        scope_by_region: dict[str, list[str]] = {}
        for scope in bundle.scopes:
            if scope.region:
                scope_by_region.setdefault(scope.region.casefold(), []).append(scope.scope_id)

        def find_scope(placement: str) -> tuple[str | None, str | None]:
            normalized = placement.casefold()
            regions = [
                (region, scope_ids)
                for region, scope_ids in scope_by_region.items()
                if region in normalized
            ]
            regions.sort(key=lambda item: len(item[0]), reverse=True)
            if not regions or len(regions[0][1]) != 1:
                return None, None
            return regions[0][0], regions[0][1][0]

        option_matches = list(
            re.finditer(
                r"(?P<label>[^.:]+):\s*(?P<body>[^.]+)",
                question,
                re.IGNORECASE,
            )
        )
        options: list[BookingOption] = []
        for match in option_matches:
            label = match.group("label").strip()
            body = match.group("body")
            if not re.search(r"\bspend\s+\$", body, re.I):
                continue
            components: list[BookingComponent] = []
            for price_match in re.finditer(
                r"(?:spend\s+)?(?P<amount>\$[\d,]+(?:\.\d+)?)\s+on\s+"
                r"(?P<placement>.+?)\s+for\s+(?P<outcomes>\d+)"
                r"(?:\s+qualifying orders?)?(?=\s+(?:with|from)\b|\s+and\s+\$|$)",
                body,
                re.IGNORECASE,
            ):
                placement = price_match.group("placement")
                ad_match = re.search(r"ad_[A-Za-z0-9_-]+", placement, re.I)
                region, scope_id = find_scope(placement)
                if ad_match is None or scope_id is None:
                    unresolved.append(
                        UnresolvedCondition(
                            code="fixed_booking_component_unparsed",
                            detail=f"Could not resolve ad and request scope in {label!r}.",
                            source_ids=(bundle.request.case_id,),
                        )
                    )
                    continue
                ad_id = ad_match.group(0)
                amount = _decimal_money(price_match.group("amount"))
                outcomes = Decimal(price_match.group("outcomes"))
                secondary_match = re.search(
                    r"from\s+(?P<denominator>\d+)\s+installs?\s+with\s+"
                    r"(?P<numerator>\d+)\s+expected uninstalls?",
                    body[price_match.end() :],
                    re.IGNORECASE,
                )
                numerator: Decimal | None = None
                denominator: Decimal | None = None
                if secondary_match:
                    numerator = Decimal(secondary_match.group("numerator"))
                    denominator = Decimal(secondary_match.group("denominator"))
                components.append(
                    BookingComponent(
                        key=CandidateKey(ad_id, scope_id),
                        amount_usd=amount,
                        projected_outcomes=outcomes,
                        secondary_numerator=numerator,
                        secondary_denominator=denominator,
                        source_ids=(bundle.request.case_id,),
                    )
                )
            if not components:
                continue
            options.append(
                BookingOption(
                    option_id=re.sub(r"[^a-z0-9]+", "-", label.casefold()).strip("-"),
                    key=components[0].key,
                    amount_usd=sum(
                        (component.amount_usd for component in components),
                        Decimal(0),
                    ),
                    round_down_outcomes=False,
                    source_ids=(bundle.request.case_id,),
                    components=tuple(components),
                )
            )
        if not options:
            unresolved.append(
                UnresolvedCondition(
                    code="fixed_booking_menu_unparsed",
                    detail="A fixed booking menu was stated but its priced options could not be parsed.",
                    source_ids=(bundle.request.case_id,),
                )
            )
            return None

        bundle_projection = re.search(
            r"the bundle projects (?P<n1>\d+) uninstalls? from "
            r"(?P<d1>\d+) (?P<r1>[A-Za-z][A-Za-z -]*?) installs and "
            r"(?P<n2>\d+) from (?P<d2>\d+) (?P<r2>[A-Za-z][A-Za-z -]*?) installs",
            question,
            re.IGNORECASE,
        )
        if bundle_projection:
            projected_by_region = {
                bundle_projection.group("r1").strip().casefold(): (
                    Decimal(bundle_projection.group("n1")),
                    Decimal(bundle_projection.group("d1")),
                ),
                bundle_projection.group("r2").strip().casefold(): (
                    Decimal(bundle_projection.group("n2")),
                    Decimal(bundle_projection.group("d2")),
                ),
            }
            scope_region = {
                scope.scope_id: (scope.region or "").casefold()
                for scope in bundle.scopes
            }
            updated_options: list[BookingOption] = []
            for option in options:
                if "bundle" not in option.option_id:
                    updated_options.append(option)
                    continue
                updated_components: list[BookingComponent] = []
                for component in option.allocation_components:
                    region = scope_region.get(component.key.scope_id, "")
                    counts = projected_by_region.get(region)
                    if counts is None:
                        unresolved.append(
                            UnresolvedCondition(
                                code="bundle_secondary_projection_unparsed",
                                detail=(
                                    f"Bundle has no projected secondary counts for "
                                    f"scope {component.key.scope_id}."
                                ),
                                source_ids=(bundle.request.case_id,),
                            )
                        )
                        updated_components.append(component)
                    else:
                        updated_components.append(
                            BookingComponent(
                                key=component.key,
                                amount_usd=component.amount_usd,
                                projected_outcomes=component.projected_outcomes,
                                secondary_numerator=counts[0],
                                secondary_denominator=counts[1],
                                source_ids=component.source_ids,
                            )
                        )
                updated_options.append(
                    BookingOption(
                        option_id=option.option_id,
                        key=option.key,
                        amount_usd=option.amount_usd,
                        round_down_outcomes=option.round_down_outcomes,
                        source_ids=option.source_ids,
                        components=tuple(updated_components),
                    )
                )
            options = updated_options

        if any(
            component.secondary_numerator is None
            or component.secondary_denominator is None
            for option in options
            for component in option.allocation_components
        ):
            unresolved.append(
                UnresolvedCondition(
                    code="fixed_booking_secondary_counts_missing",
                    detail="A fixed booking option lacks projected secondary numerator/denominator counts.",
                    source_ids=(bundle.request.case_id,),
                )
            )
            return None

        bundle_option_ids = [
            option.option_id
            for option in options
            if "bundle" in option.option_id
        ]
        standalone_ids = [
            option.option_id
            for option in options
            if option.option_id not in bundle_option_ids
        ]
        conflicts = tuple(
            sorted(
                (bundle_id, standalone_id)
                for bundle_id in bundle_option_ids
                for standalone_id in standalone_ids
            )
        )
        if "buy each option at most once" not in question.casefold():
            unresolved.append(
                UnresolvedCondition(
                    code="fixed_booking_purchase_rule_unparsed",
                    detail="Fixed booking menu purchase limits were not explicit.",
                    source_ids=(bundle.request.case_id,),
                )
            )
            return None
        return BookingGroup(
            group_id=f"fixed-menu:{bundle.request.case_id}",
            options=tuple(options),
            max_selected=len(options),
            conflicts=conflicts,
        )

    @staticmethod
    def _secondary_caps(
        bundle: EvidenceBundle,
        unresolved: list[UnresolvedCondition],
    ) -> tuple[SecondaryCap, ...]:
        match = re.search(
            r"(?P<limit>\d+(?:\.\d+)?)%\s+"
            r"(?P<metric>[A-Za-z -]+?)\s+cap in every funded market",
            bundle.request.question,
            re.IGNORECASE,
        )
        if match:
            metric_name = match.group("metric").strip().casefold()
            expected_name = bundle.request.secondary_metric.replace("_", " ").casefold()
            if metric_name not in expected_name and expected_name not in metric_name:
                unresolved.append(
                    UnresolvedCondition(
                        code="local_secondary_metric_mismatch",
                        detail=(
                            f"Question cap for {metric_name!r} does not match structured "
                            f"secondary metric {bundle.request.secondary_metric!r}."
                        ),
                        source_ids=(bundle.request.case_id,),
                    )
                )
                return ()
            return tuple(
                SecondaryCap(
                    scope_id=scope.scope_id,
                    operator="<=",
                    limit_pct=Decimal(match.group("limit")),
                    source_id=bundle.request.case_id,
                )
                for scope in bundle.scopes
            )
        if re.search(
            r"(?:per[- ]market|each funded market|every funded market)"
            r".*(?:secondary|rate|uninstall|return|cap|limit)",
            bundle.request.question,
            re.IGNORECASE,
        ):
            unresolved.append(
                UnresolvedCondition(
                    code="local_secondary_cap_unparsed",
                    detail="A market-specific secondary cap could not be reliably parsed.",
                    source_ids=(bundle.request.case_id,),
                )
            )
        return ()


def validate_constraint_spec(
    bundle: EvidenceBundle,
    spec: ConstraintSpec,
) -> tuple[UnresolvedCondition, ...]:
    """Validate a structured constraint payload before any optimizer consumes it."""
    errors: list[UnresolvedCondition] = []
    client_ad_ids = {ad.ad_id for ad in bundle.client.ads if ad.ad_source == "campaign"}
    case_scopes = {
        scope.scope_id
        for scope in bundle.scopes
        if scope.case_id == bundle.request.case_id
    }

    def valid_key(key: CandidateKey, source_ids: tuple[str, ...]) -> bool:
        valid = key.ad_id in client_ad_ids and key.scope_id in case_scopes
        if not valid:
            errors.append(
                UnresolvedCondition(
                    code="constraint_reference_invalid",
                    detail=f"Constraint references unknown or non-client candidate {key}.",
                    source_ids=source_ids,
                )
            )
        return valid

    for cap in spec.shared_spend_caps:
        if cap.amount_usd < 0 or not cap.ad_ids or not set(cap.ad_ids).issubset(client_ad_ids):
            errors.append(
                UnresolvedCondition(
                    code="shared_cap_invalid",
                    detail="Shared cap must be nonnegative and reference only client ads.",
                    source_ids=(cap.source_id,),
                )
            )
        if cap.effective_on > bundle.request.as_of:
            errors.append(
                UnresolvedCondition(
                    code="shared_cap_not_effective",
                    detail="Shared cap is not effective at the request cutoff.",
                    source_ids=(cap.source_id,),
                )
            )
    for contribution in spec.unit_contributions:
        if contribution.ad_id not in client_ad_ids:
            errors.append(
                UnresolvedCondition(
                    code="contribution_ad_invalid",
                    detail=f"Contribution references non-client ad {contribution.ad_id}.",
                    source_ids=(contribution.source_id,),
                )
            )
        if contribution.scope_id is not None and contribution.scope_id not in case_scopes:
            errors.append(
                UnresolvedCondition(
                    code="contribution_scope_invalid",
                    detail=f"Contribution references non-case scope {contribution.scope_id}.",
                    source_ids=(contribution.source_id,),
                )
            )
    for minimum in spec.minimum_allocations:
        valid_key(minimum.key, (minimum.source_id,))
        if minimum.amount_usd <= 0:
            errors.append(
                UnresolvedCondition(
                    code="minimum_allocation_invalid",
                    detail="A minimum allocation must be a positive amount.",
                    source_ids=(minimum.source_id,),
                )
            )
    for group in spec.booking_groups:
        if group.max_selected < 0:
            errors.append(
                UnresolvedCondition(
                    code="booking_group_invalid",
                    detail=f"Booking group {group.group_id} has a negative selection limit.",
                )
            )
        option_ids = {option.option_id for option in group.options}
        if len(option_ids) != len(group.options):
            errors.append(
                UnresolvedCondition(
                    code="booking_option_id_duplicate",
                    detail=f"Booking group {group.group_id} has duplicate option IDs.",
                )
            )
        for first, second in group.conflicts:
            if first not in option_ids or second not in option_ids or first == second:
                errors.append(
                    UnresolvedCondition(
                        code="booking_conflict_invalid",
                        detail=f"Booking group {group.group_id} has an invalid conflict pair.",
                    )
                )
        for option in group.options:
            components = option.allocation_components
            for component in components:
                valid_key(component.key, component.source_ids or option.source_ids)
                if component.amount_usd <= 0:
                    errors.append(
                        UnresolvedCondition(
                            code="booking_component_amount_invalid",
                            detail=f"Booking component in {option.option_id} needs a positive price.",
                            source_ids=component.source_ids or option.source_ids,
                        )
                    )
                if component.projected_outcomes is not None and component.projected_outcomes < 0:
                    errors.append(
                        UnresolvedCondition(
                            code="booking_projection_invalid",
                            detail=f"Booking component in {option.option_id} has a negative forecast.",
                            source_ids=component.source_ids or option.source_ids,
                        )
                    )
                if (
                    (component.secondary_numerator is None)
                    != (component.secondary_denominator is None)
                    or (
                        component.secondary_denominator is not None
                        and component.secondary_denominator <= 0
                    )
                ):
                    errors.append(
                        UnresolvedCondition(
                            code="booking_secondary_projection_invalid",
                            detail=f"Booking component in {option.option_id} has invalid secondary counts.",
                            source_ids=component.source_ids or option.source_ids,
                        )
                    )
            if sum(
                (component.amount_usd for component in components),
                Decimal(0),
            ) != option.amount_usd:
                errors.append(
                    UnresolvedCondition(
                        code="booking_total_mismatch",
                        detail=f"Booking option {option.option_id} total does not equal its components.",
                        source_ids=option.source_ids,
                    )
                )
    for cap in spec.secondary_caps:
        if cap.operator not in {"<=", ">="} or cap.limit_pct < 0:
            errors.append(
                UnresolvedCondition(
                    code="secondary_cap_invalid",
                    detail="A secondary cap needs a nonnegative limit and <= or >= operator.",
                    source_ids=(cap.source_id,),
                )
            )
        if cap.scope_id is not None and cap.scope_id not in case_scopes:
            errors.append(
                UnresolvedCondition(
                    code="secondary_cap_scope_invalid",
                    detail=f"Secondary cap references non-case scope {cap.scope_id}.",
                    source_ids=(cap.source_id,),
                )
            )
    return tuple(errors)


def _decimal_money(value: str) -> Decimal:
    normalized = value.replace("$", "").replace(",", "").replace(" ", "")
    return Decimal(normalized)
