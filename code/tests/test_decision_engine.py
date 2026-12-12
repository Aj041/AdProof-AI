"""Focused tests for deterministic metrics, optimization, and validation."""

from __future__ import annotations

import csv
import json
import unittest
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal, ROUND_DOWN
from pathlib import Path

from code.engine import (
    BudgetAllocator,
    CandidateBuilder,
    ConstraintExtractor,
    ConstraintSpec,
    MetricsEngine,
    PlanValidator,
)
from code.engine.contracts import (
    CandidateKey,
    DecisionPlan,
    MetricStatus,
    PlanAllocation,
    ValidationResult,
)
from code.engine.constraints import (
    BookingGroup,
    BookingOption,
    MinimumAllocation,
    SharedSpendCap,
)
from code.models import (
    Ad,
    AdLimit,
    CampaignBrief,
    Delivery,
    EvidenceBundle,
    EvidencePartition,
    EvidenceStatus,
    MarketingRequest,
    OutcomeEvidence,
    OutcomeReport,
    Scope,
    SecondaryEvidence,
    SecondaryReport,
)
from code.tools import AgentTools, CampaignRepository
from code.tools.evidence import outcome_status, secondary_status


ROOT = Path(__file__).resolve().parents[2]
AS_OF = date(2026, 6, 30)


@dataclass(frozen=True)
class DeliveryFixture:
    delivery_id: str
    spend_usd: Decimal = Decimal("10")
    outcome_count: int | None = 10
    secondary_numerator: int | None = 1
    secondary_denominator: int | None = 10
    outcome_settles_on: date | None = None
    secondary_settles_on: date | None = None
    outcome_definition: str | None = "complete qualifying cohort"
    secondary_window_days: int = 7


@dataclass(frozen=True)
class CandidateFixture:
    ad_id: str
    scope_id: str
    deliveries: tuple[DeliveryFixture, ...]
    eligible: bool | None = True
    scope_cap: Decimal | None = None
    ad_scope_cap: Decimal | None = None
    remaining_capacity: int | None = None


def _request(
    *,
    objective: str = "max_confirmed_outcomes",
    budget: Decimal = Decimal("20"),
    operator: str = "<=",
    limit: Decimal = Decimal("10"),
    outcome_value: Decimal | None = None,
    incentive: Decimal | None = None,
    question: str = "",
) -> MarketingRequest:
    return MarketingRequest(
        case_id="case_test",
        campaign_id="campaign_test",
        question=question,
        as_of=AS_OF,
        decision_deadline=date(2026, 7, 5),
        budget_usd=budget,
        objective=objective,
        success_event="qualified_order",
        outcome_value_usd=outcome_value,
        incentive_cost_usd=incentive,
        secondary_metric="guardrail_rate",
        secondary_operator=operator,
        secondary_limit_pct=limit,
    )


def _bundle(
    fixtures: tuple[CandidateFixture, ...],
    *,
    request: MarketingRequest | None = None,
) -> EvidenceBundle:
    request = request or _request()
    scope_caps: dict[str, Decimal | None] = {}
    eligibility: dict[str, bool | None] = {}
    ad_ids = sorted({item.ad_id for item in fixtures})
    for fixture in fixtures:
        scope_caps[fixture.scope_id] = fixture.scope_cap
        eligibility[fixture.scope_id] = fixture.eligible
    scopes = tuple(
        Scope(
            scope_id=scope_id,
            case_id=request.case_id,
            country="US",
            region=None,
            audience="test audience",
            platform="test",
            channel="social",
            device=None,
            os=None,
            language="en",
            age_band=None,
            eligible=eligibility[scope_id],
            max_spend_usd=scope_caps[scope_id],
        )
        for scope_id in sorted(scope_caps)
    )
    ads = tuple(
        Ad(
            ad_id=ad_id,
            campaign_id=request.campaign_id,
            ad_copy="Test copy",
            cta="Learn more",
            media_path="",
            ad_source="campaign",
            brand="Test",
        )
        for ad_id in ad_ids
    )
    deliveries: list[Delivery] = []
    outcomes: list[OutcomeEvidence] = []
    secondary: list[SecondaryEvidence] = []
    limits: list[AdLimit] = []
    for fixture in fixtures:
        for item in fixture.deliveries:
            deliveries.append(
                Delivery(
                    delivery_id=item.delivery_id,
                    scope_id=fixture.scope_id,
                    delivery_date=AS_OF,
                    impressions=100,
                    clicks=10,
                    interactions=5,
                    video_starts=20,
                    spend_usd=item.spend_usd,
                    ad_id=fixture.ad_id,
                )
            )
            report = OutcomeReport(
                report_id=f"outcome:{item.delivery_id}",
                delivery_id=item.delivery_id,
                event=request.success_event,
                stage="outcome",
                count=item.outcome_count,
                reported_on=AS_OF,
                settles_on=item.outcome_settles_on,
                measurement_definition=item.outcome_definition,
            )
            outcomes.append(
                OutcomeEvidence(
                    report=report,
                    status=outcome_status(report, AS_OF),
                )
            )
            report_secondary = SecondaryReport(
                report_id=f"secondary:{item.delivery_id}",
                delivery_id=item.delivery_id,
                metric=request.secondary_metric,
                numerator=item.secondary_numerator,
                denominator=item.secondary_denominator,
                window_days=item.secondary_window_days,
                reported_on=AS_OF,
                settles_on=item.secondary_settles_on,
            )
            secondary.append(
                SecondaryEvidence(
                    report=report_secondary,
                    status=secondary_status(report_secondary, AS_OF),
                )
            )
        if fixture.ad_scope_cap is not None or fixture.remaining_capacity is not None:
            limits.append(
                AdLimit(
                    limit_id=f"limit:{fixture.ad_id}:{fixture.scope_id}",
                    scope_id=fixture.scope_id,
                    ad_id=fixture.ad_id,
                    max_spend_usd=fixture.ad_scope_cap,
                    remaining_capacity=fixture.remaining_capacity,
                    effective_on=date(2026, 1, 1),
                    reported_on=date(2026, 1, 1),
                    reason="test cap",
                )
            )
    client = EvidencePartition(
        scopes=scopes,
        ads=ads,
        deliveries=tuple(deliveries),
        outcomes=tuple(outcomes),
        secondary_reports=tuple(secondary),
        video_segments=(),
    )
    empty = EvidencePartition((), (), (), (), (), ())
    return EvidenceBundle(
        request=request,
        campaign_brief=CampaignBrief(
            campaign_id=request.campaign_id,
            title="Test campaign",
            content="",
            source_path=Path("test-brief.md"),
        ),
        scopes=scopes,
        peer_scopes=(),
        client=client,
        peers=empty,
        unclassified_deliveries=(),
        ad_limits=tuple(limits),
        comparisons=(),
        evidence_gaps=(),
        evidence_refs=(),
    )


def _fixture(
    ad_id: str,
    scope_id: str,
    *,
    spend: str = "10",
    outcomes: int | None = 10,
    secondary_num: int | None = 1,
    secondary_den: int | None = 10,
    eligible: bool | None = True,
    scope_cap: str | None = None,
    ad_cap: str | None = None,
    remaining_capacity: int | None = None,
    settles_on: date | None = None,
    secondary_settles_on: date | None = None,
    definition: str | None = "complete qualifying cohort",
    delivery_id: str | None = None,
    window: int = 7,
) -> CandidateFixture:
    return CandidateFixture(
        ad_id=ad_id,
        scope_id=scope_id,
        deliveries=(
            DeliveryFixture(
                delivery_id=delivery_id or f"delivery:{ad_id}:{scope_id}",
                spend_usd=Decimal(spend),
                outcome_count=outcomes,
                secondary_numerator=secondary_num,
                secondary_denominator=secondary_den,
                outcome_settles_on=settles_on,
                secondary_settles_on=secondary_settles_on,
                outcome_definition=definition,
                secondary_window_days=window,
            ),
        ),
        eligible=eligible,
        scope_cap=Decimal(scope_cap) if scope_cap is not None else None,
        ad_scope_cap=Decimal(ad_cap) if ad_cap is not None else None,
        remaining_capacity=remaining_capacity,
    )


def _run(bundle: EvidenceBundle, spec: ConstraintSpec | None = None):
    spec = spec or ConstraintSpec()
    candidates = CandidateBuilder().build(bundle, spec)
    plan = BudgetAllocator().allocate(bundle, spec, candidates)
    return candidates, plan


class DecisionEngineTests(unittest.TestCase):
    def test_cost_and_maximum_outcome_objectives_allocate_supported_results(self) -> None:
        fixtures = (
            _fixture("ad_a", "scope_a", outcomes=10, ad_cap="10"),
            _fixture("ad_b", "scope_b", outcomes=5, ad_cap="20"),
        )
        for objective in ("cost_per_outcome", "max_confirmed_outcomes"):
            with self.subTest(objective=objective):
                bundle = _bundle(
                    fixtures,
                    request=_request(objective=objective, budget=Decimal("20")),
                )
                _candidates, plan = _run(bundle)
                allocations = {item.ad_id: item.allocation_usd for item in plan.allocations}
                self.assertEqual(allocations, {"ad_a": Decimal("10.00"), "ad_b": Decimal("10.00")})
                self.assertTrue(plan.validation.valid)

    def test_net_value_includes_incentive_and_rejects_negative_economics(self) -> None:
        fixtures = (
            _fixture("ad_profitable", "scope_a", outcomes=10, ad_cap="20"),
            _fixture("ad_loss", "scope_b", outcomes=1, ad_cap="20"),
        )
        bundle = _bundle(
            fixtures,
            request=_request(
                objective="net_value",
                budget=Decimal("20"),
                outcome_value=Decimal("3"),
                incentive=Decimal("1"),
            ),
        )
        _candidates, plan = _run(bundle)
        self.assertEqual(
            {(item.ad_id, item.allocation_usd) for item in plan.allocations},
            {("ad_profitable", Decimal("20.00"))},
        )
        self.assertTrue(plan.validation.valid)

    def test_both_secondary_operators_are_enforced(self) -> None:
        fixtures = (
            _fixture("ad_low", "scope_low", secondary_num=1, secondary_den=20),
            _fixture("ad_high", "scope_high", secondary_num=4, secondary_den=20),
        )
        for operator, limit, expected in (
            ("<=", Decimal("10"), "ad_low"),
            (">=", Decimal("15"), "ad_high"),
        ):
            with self.subTest(operator=operator):
                bundle = _bundle(
                    fixtures,
                    request=_request(operator=operator, limit=limit, budget=Decimal("10")),
                )
                candidates, plan = _run(bundle)
                self.assertEqual([item.ad_id for item in plan.allocations], [expected])
                rejected_ad = "ad_high" if expected == "ad_low" else "ad_low"
                rejected_scope = "scope_high" if rejected_ad == "ad_high" else "scope_low"
                rejected = next(
                    item
                    for item in candidates
                    if item.key == CandidateKey(rejected_ad, rejected_scope)
                )
                self.assertIn("secondary_limit_failed", rejected.reasons)

    def test_secondary_rates_pool_counts_not_percentages(self) -> None:
        first = DeliveryFixture("delivery:small", secondary_numerator=1, secondary_denominator=10)
        second = DeliveryFixture("delivery:large", secondary_numerator=18, secondary_denominator=90)
        fixture = CandidateFixture("ad_a", "scope_a", (first, second))
        metrics, issues = MetricsEngine().calculate(
            _bundle((fixture,)),
            CandidateKey("ad_a", "scope_a"),
            ConstraintSpec(),
        )
        rate = metrics.secondary[0]
        self.assertEqual(rate.numerator, Decimal(19))
        self.assertEqual(rate.denominator, Decimal(100))
        self.assertEqual(rate.value, Decimal(19))
        self.assertEqual(rate.status, MetricStatus.CONFIRMED)
        self.assertFalse(issues)

    def test_measured_zero_pending_and_unavailable_counts_stay_distinct(self) -> None:
        fixtures = (
            _fixture("ad_zero", "scope_zero", outcomes=0, secondary_num=0),
            _fixture(
                "ad_pending",
                "scope_pending",
                outcomes=4,
                settles_on=date(2026, 7, 2),
                secondary_num=2,
                secondary_den=10,
                secondary_settles_on=date(2026, 7, 2),
            ),
            _fixture("ad_missing", "scope_missing", outcomes=None, secondary_num=None),
            _fixture("ad_zero_den", "scope_zero_den", secondary_num=0, secondary_den=0),
        )
        bundle = _bundle(fixtures)
        engine = MetricsEngine()
        zero, _ = engine.calculate(bundle, CandidateKey("ad_zero", "scope_zero"), ConstraintSpec())
        pending, _ = engine.calculate(
            bundle,
            CandidateKey("ad_pending", "scope_pending"),
            ConstraintSpec(),
        )
        missing, _ = engine.calculate(
            bundle,
            CandidateKey("ad_missing", "scope_missing"),
            ConstraintSpec(),
        )
        zero_den, _ = engine.calculate(
            bundle,
            CandidateKey("ad_zero_den", "scope_zero_den"),
            ConstraintSpec(),
        )
        self.assertEqual(zero.qualifying_outcomes.value, Decimal(0))
        self.assertEqual(zero.qualifying_outcomes.status, MetricStatus.CONFIRMED)
        self.assertIsNone(zero.cost_per_outcome.value)
        self.assertEqual(pending.qualifying_outcomes.value, Decimal(4))
        self.assertEqual(pending.qualifying_outcomes.status, MetricStatus.PENDING)
        self.assertEqual(pending.secondary[0].value, Decimal(20))
        self.assertEqual(pending.secondary[0].status, MetricStatus.PENDING)
        self.assertIsNone(missing.qualifying_outcomes.value)
        self.assertEqual(missing.qualifying_outcomes.status, MetricStatus.UNAVAILABLE)
        self.assertIsNone(missing.secondary[0].value)
        self.assertEqual(missing.secondary[0].status, MetricStatus.UNAVAILABLE)
        self.assertEqual(zero_den.secondary[0].status, MetricStatus.UNAVAILABLE)

    def test_conflicting_measurement_definitions_are_not_pooled(self) -> None:
        bundle = _bundle((_fixture("ad_a", "scope_a"),))
        delivery_id = bundle.client.deliveries[0].delivery_id
        reports = tuple(
            OutcomeEvidence(
                OutcomeReport(
                    report_id=report_id,
                    delivery_id=delivery_id,
                    event="qualified_order",
                    stage="outcome",
                    count=count,
                    reported_on=AS_OF,
                    settles_on=None,
                    measurement_definition=definition,
                ),
                EvidenceStatus.CONFIRMED,
            )
            for report_id, count, definition in (
                ("report_a", 8, "seven-day first party cohort"),
                ("report_b", 4, "alternate rolling seven-day definition"),
            )
        )
        conflicting = replace(bundle, client=replace(bundle.client, outcomes=reports))
        metrics, issues = MetricsEngine().calculate(
            conflicting,
            CandidateKey("ad_a", "scope_a"),
            ConstraintSpec(),
        )
        self.assertIsNone(metrics.qualifying_outcomes.value)
        self.assertEqual(metrics.qualifying_outcomes.status, MetricStatus.UNAVAILABLE)
        self.assertEqual(issues[0].code, "outcome_definitions_conflict")

    def test_explicit_replacement_snapshot_is_selected_without_double_counting(self) -> None:
        bundle = _bundle((_fixture("ad_a", "scope_a"),))
        delivery_id = bundle.client.deliveries[0].delivery_id
        reports = tuple(
            OutcomeEvidence(
                OutcomeReport(
                    report_id=report_id,
                    delivery_id=delivery_id,
                    event="qualified_order",
                    stage="outcome",
                    count=count,
                    reported_on=reported,
                    settles_on=None,
                    measurement_definition=definition,
                ),
                EvidenceStatus.CONFIRMED,
            )
            for report_id, count, reported, definition in (
                ("old_snapshot", 23, date(2026, 6, 20), "signed cumulative"),
                (
                    "signed_replacement",
                    13,
                    date(2026, 6, 25),
                    "signed seven-day reconciliation replacing cumulative snapshot",
                ),
            )
        )
        replacement = replace(bundle, client=replace(bundle.client, outcomes=reports))
        metrics, issues = MetricsEngine().calculate(
            replacement,
            CandidateKey("ad_a", "scope_a"),
            ConstraintSpec(),
        )
        self.assertEqual(metrics.qualifying_outcomes.value, Decimal(13))
        self.assertEqual(metrics.qualifying_outcomes.source_ids, ("signed_replacement",))
        self.assertEqual(metrics.qualifying_outcomes.excluded_source_ids, ("old_snapshot",))
        self.assertFalse(issues)

    def test_scope_ad_caps_and_shared_spending_cap_are_respected(self) -> None:
        fixtures = (
            _fixture("ad_a", "scope_x", scope_cap="15", ad_cap="7"),
            _fixture("ad_b", "scope_x", scope_cap="15"),
        )
        bundle = _bundle(fixtures, request=_request(budget=Decimal("20")))
        spec = ConstraintSpec(
            shared_spend_caps=(
                SharedSpendCap(
                    ad_ids=("ad_a", "ad_b"),
                    amount_usd=Decimal("12"),
                    effective_on=AS_OF,
                    source_id="case_test",
                ),
            )
        )
        _candidates, plan = _run(bundle, spec)
        allocations = {item.ad_id: item.allocation_usd for item in plan.allocations}
        self.assertEqual(allocations, {"ad_a": Decimal("7.00"), "ad_b": Decimal("5.00")})
        self.assertTrue(plan.validation.valid)

    def test_remaining_fulfillment_capacity_limits_projected_outcomes(self) -> None:
        bundle = _bundle(
            (_fixture("ad_a", "scope_a", outcomes=10, remaining_capacity=2),),
            request=_request(budget=Decimal("20")),
        )
        _candidates, plan = _run(bundle)
        self.assertEqual(plan.allocations[0].allocation_usd, Decimal("2.00"))
        self.assertEqual(plan.allocations[0].projected_outcomes, Decimal("2"))
        self.assertTrue(plan.validation.valid)

    def test_whole_block_and_exclusive_alternatives_are_enumerated(self) -> None:
        bundle = _bundle(
            (
                _fixture("ad_a", "scope_a", outcomes=5),
                _fixture("ad_b", "scope_b", spend="3", outcomes=2),
            ),
            request=_request(budget=Decimal("20")),
        )
        options = (
            BookingOption("option:a", CandidateKey("ad_a", "scope_a"), Decimal("10"), True, ("case_test",)),
            BookingOption("option:b", CandidateKey("ad_b", "scope_b"), Decimal("10"), True, ("case_test",)),
        )
        spec = ConstraintSpec(
            booking_groups=(BookingGroup("exclusive", options, max_selected=1),),
            fixed_booking_required=True,
        )
        _candidates, plan = _run(bundle, spec)
        self.assertEqual(len(plan.allocations), 1)
        self.assertEqual(plan.allocations[0].ad_id, "ad_b")
        self.assertEqual(plan.allocations[0].allocation_usd, Decimal("10.00"))
        self.assertEqual(plan.allocations[0].projected_outcomes, Decimal(6))
        self.assertTrue(plan.validation.valid)

    def test_negative_net_contribution_leaves_budget_unallocated(self) -> None:
        bundle = _bundle(
            (_fixture("ad_a", "scope_a", outcomes=1),),
            request=_request(
                objective="net_value",
                budget=Decimal("20"),
                outcome_value=Decimal("2"),
            ),
        )
        _candidates, plan = _run(bundle)
        self.assertFalse(plan.allocations)
        self.assertEqual(plan.unallocated_budget_usd, Decimal("20.00"))
        self.assertTrue(plan.validation.valid)

    def test_currency_rounding_partial_budget_and_deterministic_ties(self) -> None:
        exact = _bundle(
            (_fixture("ad_a", "scope_a", spend="1", outcomes=1, scope_cap="10.01"),),
            request=_request(budget=Decimal("10.01")),
        )
        _candidates, exact_plan = _run(exact)
        self.assertEqual(exact_plan.allocations[0].allocation_usd, Decimal("10.01"))
        self.assertEqual(exact_plan.unallocated_budget_usd, Decimal("0.00"))

        partial = _bundle(
            (_fixture("ad_a", "scope_a", spend="1", outcomes=1, ad_cap="5"),),
            request=_request(budget=Decimal("10")),
        )
        _candidates, partial_plan = _run(partial)
        self.assertEqual(partial_plan.allocations[0].allocation_usd, Decimal("5.00"))
        self.assertEqual(partial_plan.unallocated_budget_usd, Decimal("5.00"))

        tied = _bundle(
            (
                _fixture("ad_b", "scope_b", spend="1", outcomes=1),
                _fixture("ad_a", "scope_a", spend="1", outcomes=1),
            ),
            request=_request(budget=Decimal("10")),
        )
        _candidates, first = _run(tied)
        _candidates, second = _run(tied)
        self.assertEqual(first.allocations, second.allocations)
        self.assertEqual(first.allocations[0].ad_id, "ad_a")

    def test_ineligible_and_null_eligibility_scopes_never_receive_spend(self) -> None:
        bundle = _bundle(
            (
                _fixture("ad_false", "scope_false", eligible=False),
                _fixture("ad_null", "scope_null", eligible=None),
            ),
            request=_request(budget=Decimal("10")),
        )
        candidates, plan = _run(bundle)
        self.assertFalse(plan.allocations)
        self.assertTrue(plan.validation.valid)
        self.assertTrue(all(not candidate.can_allocate for candidate in candidates))

    def test_minimum_allocation_contract_is_enforced(self) -> None:
        bundle = _bundle(
            (_fixture("ad_a", "scope_a", spend="1", outcomes=1),),
            request=_request(budget=Decimal("10")),
        )
        spec = ConstraintSpec(
            minimum_allocations=(
                MinimumAllocation(CandidateKey("ad_a", "scope_a"), Decimal("4"), "case_test"),
            )
        )
        _candidates, plan = _run(bundle, spec)
        self.assertEqual(plan.allocations[0].allocation_usd, Decimal("10.00"))
        self.assertTrue(plan.validation.valid)

    def test_proposed_test_costs_do_not_reduce_rollout_budget(self) -> None:
        bundle = _bundle(
            (_fixture("ad_a", "scope_a", outcomes=10, ad_cap="12"),),
            request=_request(
                budget=Decimal("20"),
                question="Roll out the approved placement. A future test costs $50 per arm.",
            ),
        )
        _candidates, plan = _run(bundle, ConstraintExtractor().extract(bundle))
        self.assertEqual(plan.allocations[0].allocation_usd, Decimal("12.00"))
        self.assertEqual(plan.unallocated_budget_usd, Decimal("8.00"))
        self.assertTrue(plan.validation.valid)

    def test_validator_rejects_a_deliberately_invalid_plan(self) -> None:
        bundle = _bundle(
            (_fixture("ad_a", "scope_a"),),
            request=_request(budget=Decimal("10")),
        )
        spec = ConstraintSpec()
        candidates, plan = _run(bundle, spec)
        allocation = replace(plan.allocations[0], allocation_usd=Decimal("11.00"))
        invalid = replace(
            plan,
            allocations=(allocation,),
            unallocated_budget_usd=Decimal("0.00"),
        )
        result = PlanValidator().validate(bundle, spec, invalid)
        self.assertFalse(result.valid)
        self.assertIn("request_budget_exceeded", {item.code for item in result.violations})
        self.assertIn("budget_reconciliation_failed", {item.code for item in result.violations})

    def test_request_parser_uses_latest_effective_shared_cap(self) -> None:
        repo = CampaignRepository(ROOT)
        try:
            bundle = AgentTools(repo).build_evidence_bundle("case_82", "scored")
            spec = ConstraintExtractor().extract(bundle)
        finally:
            repo.close()
        self.assertEqual(len(spec.shared_spend_caps), 1)
        self.assertEqual(spec.shared_spend_caps[0].ad_ids, ("ad_135", "ad_136"))
        self.assertEqual(spec.shared_spend_caps[0].amount_usd, Decimal("110"))
        self.assertEqual(spec.shared_spend_caps[0].effective_on, date(2026, 10, 5))

    def test_multi_market_booking_components_and_secondary_caps(self) -> None:
        repo = CampaignRepository(ROOT)
        tools = AgentTools(repo)
        extractor = ConstraintExtractor()
        builder = CandidateBuilder()
        allocator = BudgetAllocator()
        try:
            for case_id in ("case_293", "case_442"):
                with self.subTest(case_id=case_id):
                    bundle = tools.build_evidence_bundle(case_id, "scored")
                    spec = extractor.extract(bundle)
                    self.assertFalse(spec.unresolved_conditions)
                    self.assertTrue(spec.aggregate_secondary)
                    self.assertEqual(len(spec.booking_groups), 1)
                    options = spec.booking_groups[0].options
                    bundle_option = next(
                        option for option in options if "bundle" in option.option_id
                    )
                    self.assertEqual(len(bundle_option.allocation_components), 2)
                    candidates = builder.build(bundle, spec)
                    plan = allocator.allocate(bundle, spec, candidates)
                    self.assertTrue(plan.validation.valid, plan.validation.violations)
                    self.assertTrue(
                        all(check.passed for check in plan.constraint_checks),
                        plan.constraint_checks,
                    )
                    selected_options = {
                        allocation.booking_option_id for allocation in plan.allocations
                    }
                    self.assertEqual(
                        len(selected_options),
                        2 if case_id == "case_293" else 1,
                    )
                    if case_id == "case_442":
                        self.assertEqual(selected_options, {bundle_option.option_id})
                    else:
                        self.assertNotIn(bundle_option.option_id, selected_options)
                    self.assertEqual(
                        sum(
                            (item.allocation_usd for item in plan.allocations),
                            Decimal(0),
                        ),
                        Decimal("120.00")
                        if case_id == "case_293"
                        else Decimal("100.00"),
                    )
                    if case_id == "case_442":
                        self.assertEqual(len(spec.secondary_caps), 2)
        finally:
            repo.close()

    def test_all_worked_sample_allocations_match_and_validate(self) -> None:
        repo = CampaignRepository(ROOT)
        tools = AgentTools(repo)
        extractor = ConstraintExtractor()
        builder = CandidateBuilder()
        allocator = BudgetAllocator()
        validator = PlanValidator()
        output_path = ROOT / "dataset" / "sample_output.csv"
        with output_path.open(encoding="utf-8-sig", newline="") as output_file:
            expected_rows = {
                row["case_id"]: row for row in csv.DictReader(output_file)
            }
        try:
            requests = repo.get_sample_requests()
            self.assertEqual(len(requests), 37)
            self.assertEqual(set(expected_rows), {request.case_id for request in requests})
            for request in requests:
                with self.subTest(case_id=request.case_id):
                    bundle = tools.build_evidence_bundle(request.case_id, "sample")
                    spec = extractor.extract(bundle)
                    candidates = builder.build(bundle, spec)
                    actual = allocator.allocate(bundle, spec, candidates)
                    row = expected_rows[request.case_id]
                    expected = {
                        (item["ad_variant_id"], item["scope"]["scope_id"]): Decimal(
                            str(item["allocation_usd"])
                        )
                        for item in json.loads(row["allocations_json"])
                    }
                    actual_map = {
                        (item.ad_id, item.scope_id): item.allocation_usd
                        for item in actual.allocations
                    }
                    self.assertEqual(actual_map, expected)

                    candidate_by_key = {
                        item.key: item
                        for item in candidates
                        if item.ad_source == "campaign"
                    }
                    option_by_key = {
                        option.key: option
                        for group in spec.booking_groups
                        for option in group.options
                    }
                    expected_allocations: list[PlanAllocation] = []
                    for (ad_id, scope_id), amount in sorted(expected.items()):
                        key = CandidateKey(ad_id, scope_id)
                        candidate = candidate_by_key[key]
                        efficiency = candidate.metrics.outcome_efficiency.value
                        if efficiency is None:
                            self.fail(f"No outcome efficiency for {(ad_id, scope_id)}")
                        projected = efficiency * amount
                        option = option_by_key.get(key)
                        booking_id = None
                        if option is not None and amount == option.amount_usd:
                            booking_id = option.option_id
                            if option.round_down_outcomes:
                                projected = projected.to_integral_value(rounding=ROUND_DOWN)
                        expected_allocations.append(
                            PlanAllocation(
                                ad_id,
                                scope_id,
                                amount,
                                projected,
                                MetricStatus.PROJECTED,
                                candidate.supporting_source_ids,
                                booking_id,
                            )
                        )
                    expected_spend = sum(expected.values(), Decimal(0))
                    expected_unallocated = Decimal(
                        str(row["unallocated_budget_usd"])
                    )
                    reference_plan = DecisionPlan(
                        case_id=request.case_id,
                        objective=request.objective,
                        budget_usd=request.budget_usd,
                        allocations=tuple(expected_allocations),
                        unallocated_budget_usd=expected_unallocated,
                        candidates=candidates,
                        constraint_checks=(),
                        unresolved_conditions=(),
                        validation=ValidationResult(False, ()),
                    )
                    result = validator.validate(bundle, spec, reference_plan)
                    self.assertTrue(result.valid, result.violations)
                    self.assertEqual(
                        expected_unallocated,
                        request.budget_usd - expected_spend,
                    )
        finally:
            repo.close()


if __name__ == "__main__":
    unittest.main()
