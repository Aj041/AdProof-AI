"""Grounded comparison summaries and validated per-case submission rows."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any, Iterable

from code.engine.constraints import ConstraintSpec
from code.engine.contracts import CandidateKey, Metric, MetricStatus
from code.engine.metrics import MetricsEngine
from code.models import ComparisonEvidence, EvidenceBundle, EvidenceReference

from .creative import format_video_timestamp
from .interpretation import ExperimentProposal

if TYPE_CHECKING:
    from .decision_agent import DecisionResult


OUTPUT_COLUMNS = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

_METRIC_STATUSES = frozenset(status.value for status in MetricStatus)
_MONEY = re.compile(r"\$\s*([\d,]+(?:\.\d{1,2})?)")
_MEDIA_PER_ARM = re.compile(
    r"(?:"
    r"(?:at\s+least|minimum(?:\s+of)?|at)\s*\$\s*(?P<amount1>[\d,]+(?:\.\d{1,2})?)"
    r"\s*(?:of\s+(?:media|spend|budget)\s+)?(?:per\s+arm|for\s+each\s+arm)"
    r"|\$\s*(?P<amount2>[\d,]+(?:\.\d{1,2})?)\s*[- ]per[- ]arm(?:\s+minimum)?"
    r")",
    re.IGNORECASE,
)
_ONE_TIME_FEE = re.compile(
    r"(?:one[- ]time\s+)?\$\s*([\d,]+(?:\.\d{1,2})?)"
    r"\s*(?:one[- ]time\s+)?(?:setup\s+)?fee",
    re.IGNORECASE,
)
_DATE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+(\d{1,2})(?:,?\s+(20\d{2}))?\b",
    re.IGNORECASE,
)
_TEST_DURATION = re.compile(
    r"\b(?:takes|requires|run(?:s)?\s+for|settles?\s+in)\s+(\d+)\s+(day|week)s?\b",
    re.IGNORECASE,
)


class OutputContractError(ValueError):
    """A per-case row does not satisfy the published output contract."""


@dataclass(frozen=True, slots=True)
class _ArmMetrics:
    arm_id: str
    partition: str
    primary: Metric
    outcomes: Metric
    spend: Metric
    secondary: Metric
    source_ids: tuple[str, ...]
    definitions: tuple[str, ...]
    assignment_methods: tuple[str, ...]
    delivery_ids: tuple[str, ...]


def assemble_decision_output(
    result: DecisionResult,
    bundle: EvidenceBundle,
) -> dict[str, str] | None:
    """Serialize a validated case result; invalid plans are never output."""
    plan = result.plan
    if plan is None or not result.validation.valid or not plan.validation.valid:
        return None
    if result.case_id != bundle.request.case_id or plan.case_id != result.case_id:
        raise OutputContractError("Decision, plan, and evidence case IDs must match.")

    constraints = result.interpretation.structured_constraints
    comparison_rows = _comparison_rows(bundle, constraints)
    review = result.plan_review
    experiment_rows = _experiment_rows(
        review.experiment_proposals,
        bundle,
        plan.unallocated_budget_usd,
    )
    creative_rows = [
        {
            "ad_variant_id": recommendation.ad_variant_id,
            "element": recommendation.element,
            "proposed_change": recommendation.proposed_change,
            "reference": recommendation.reference,
        }
        for recommendation in review.creative_recommendations
    ]

    metrics_rows = _decision_metrics(bundle, plan.candidates)
    allocation_rows = [
        {
            "ad_variant_id": allocation.ad_id,
            "scope": {"scope_id": allocation.scope_id},
            "allocation_usd": allocation.allocation_usd,
        }
        for allocation in plan.allocations
    ]
    evidence_rows = _evidence_rows(result, bundle, comparison_rows, review)
    rationale = _grounded_rationale(
        bundle,
        plan,
        metrics_rows,
        comparison_rows,
        experiment_rows,
        review,
        result.unresolved_conditions,
        result.reversal_findings,
    )
    row = {
        "case_id": result.case_id,
        "allocations_json": _json_text(allocation_rows),
        "unallocated_budget_usd": _money_text(plan.unallocated_budget_usd),
        "decision_metrics_json": _json_text(metrics_rows),
        "creative_recommendations_json": _json_text(creative_rows),
        "comparisons_json": _json_text(comparison_rows + experiment_rows),
        "evidence_refs_json": _json_text(evidence_rows),
        "rationale": rationale,
    }
    validate_output_row(row, bundle)
    return row


def validate_output_row(row: dict[str, str], bundle: EvidenceBundle) -> None:
    """Validate the exact CSV fields and all embedded JSON before returning a row."""
    if tuple(row) != OUTPUT_COLUMNS:
        raise OutputContractError("Output row columns or column order do not match the contract.")
    if row["case_id"] != bundle.request.case_id:
        raise OutputContractError("Output row case_id does not match the request.")
    parsed: dict[str, Any] = {}
    for column in OUTPUT_COLUMNS:
        if column.endswith("_json"):
            try:
                parsed[column] = json.loads(row[column], parse_float=Decimal)
            except (TypeError, json.JSONDecodeError) as error:
                raise OutputContractError(f"{column} is not valid JSON.") from error
            if not isinstance(parsed[column], list):
                raise OutputContractError(f"{column} must contain a JSON array.")
    allocations = parsed["allocations_json"]
    spent = Decimal("0")
    valid_ads = {
        ad.ad_id
        for ad in bundle.client.ads
        if ad.ad_source == "campaign" and ad.campaign_id == bundle.request.campaign_id
    }
    scopes = {scope.scope_id: scope for scope in bundle.scopes}
    all_scope_ids = set(scopes)
    eligible_scope_ids = {
        scope_id for scope_id, scope in scopes.items() if scope.eligible is True
    }
    allocation_keys: set[tuple[str, str]] = set()
    for allocation in allocations:
        if not isinstance(allocation, dict):
            raise OutputContractError("Each allocation must be a JSON object.")
        if allocation.get("ad_variant_id") not in valid_ads:
            raise OutputContractError("An allocation references a non-client ad.")
        scope = allocation.get("scope")
        if not isinstance(scope, dict) or scope.get("scope_id") not in eligible_scope_ids:
            raise OutputContractError("An allocation references an unknown scope.")
        amount = _decimal(allocation.get("allocation_usd"), "allocation_usd")
        if amount < 0:
            raise OutputContractError("Allocation amounts cannot be negative.")
        key = (allocation["ad_variant_id"], scope["scope_id"])
        if key in allocation_keys:
            raise OutputContractError("An output placement cannot appear twice.")
        allocation_keys.add(key)
        spent += amount
    unallocated = _decimal(row["unallocated_budget_usd"], "unallocated_budget_usd")
    if unallocated < 0 or spent + unallocated != bundle.request.budget_usd:
        raise OutputContractError("Output allocations do not reconcile to the request budget.")

    metric_rows = parsed["decision_metrics_json"]
    for item in metric_rows:
        if not isinstance(item, dict):
            raise OutputContractError("Each decision metric must be a JSON object.")
        scope = item.get("scope")
        if (
            item.get("ad_variant_id") not in valid_ads
            or not isinstance(scope, dict)
            or scope.get("scope_id") not in all_scope_ids
        ):
            raise OutputContractError("A decision metric references an unknown ad or scope.")
        for metric_name in ("primary", "secondary"):
            metric = item.get(metric_name)
            if not isinstance(metric, dict):
                raise OutputContractError(f"{metric_name} metric must be an object.")
            if metric.get("status") not in _METRIC_STATUSES:
                raise OutputContractError(f"{metric_name} has an unknown measurement status.")
            if metric.get("value") is not None:
                _decimal(metric["value"], f"{metric_name}.value")
        if item["secondary"].get("meets_limit") not in (True, False, None):
            raise OutputContractError("Secondary meets_limit must be boolean or null.")

    references = parsed["evidence_refs_json"]
    available_refs = set(_known_bundle_sources(bundle))
    cited_ids: set[str] = set()
    for reference in references:
        if not isinstance(reference, dict) or set(reference) != {"source_id", "detail"}:
            raise OutputContractError("Evidence references require source_id and detail.")
        if reference["source_id"] not in available_refs:
            raise OutputContractError("An output evidence reference is not present in the evidence bundle.")
        if not isinstance(reference["detail"], str) or not reference["detail"]:
            raise OutputContractError("Evidence reference details must be non-empty strings.")
        cited_ids.add(reference["source_id"])

    comparison_ids = {comparison.comparison_id for comparison in bundle.comparisons}
    for item in parsed["comparisons_json"]:
        if not isinstance(item, dict) or item.get("status") not in {
            "analyzed",
            "incomplete",
            "proposed",
        }:
            raise OutputContractError("Comparison entries require a supported status.")
        if not isinstance(item.get("arms"), list) or not isinstance(item.get("varied"), list):
            raise OutputContractError("Comparison entries require arms and varied arrays.")
        if not isinstance(item.get("held_fixed"), list):
            raise OutputContractError("Comparison entries require a held_fixed array.")
        if any(
            source_id not in available_refs or source_id not in cited_ids
            for source_id in item.get("source_ids", [])
        ):
            raise OutputContractError("A comparison cites an unknown evidence source.")
        if item["status"] == "proposed":
            if item.get("comparison_id") is not None or len(item["arms"]) != 2:
                raise OutputContractError("Proposed tests require a null comparison ID and two arms.")
            if not isinstance(item.get("decision_rule"), str) or not item["decision_rule"]:
                raise OutputContractError("Proposed tests require a decision rule.")
        else:
            comparison_id = item.get("comparison_id")
            if comparison_id not in comparison_ids:
                raise OutputContractError("Analyzed comparisons must reference a retrieved comparison.")
            source_comparison = next(
                comparison for comparison in bundle.comparisons
                if comparison.comparison_id == comparison_id
            )
            arm_ids = {arm.arm_id for arm in source_comparison.arms}
            if any(arm_id not in arm_ids for arm_id in item["arms"]):
                raise OutputContractError("A comparison references an unknown arm.")
            for result_key in ("primary_results", "secondary_results"):
                results = item.get(result_key)
                if not isinstance(results, list):
                    raise OutputContractError(f"{result_key} must be an array.")
                for arm_result in results:
                    metric = (
                        arm_result.get("qualifying_outcomes")
                        if result_key == "primary_results"
                        else arm_result
                    )
                    if not isinstance(metric, dict) or metric.get("status") not in _METRIC_STATUSES:
                        raise OutputContractError(f"{result_key} contains an invalid metric status.")
                    if (
                        result_key == "primary_results"
                        and arm_result.get("status") not in _METRIC_STATUSES
                    ):
                        raise OutputContractError("Primary comparison results require a valid status.")
                    if metric.get("value") is not None:
                        _decimal(metric["value"], f"{result_key}.value")
                    if result_key == "secondary_results" and arm_result.get(
                        "meets_limit"
                    ) not in (True, False, None):
                        raise OutputContractError("Comparison meets_limit must be boolean or null.")
    for item in parsed["creative_recommendations_json"]:
        if not isinstance(item, dict) or set(item) != {
            "ad_variant_id",
            "element",
            "proposed_change",
            "reference",
        }:
            raise OutputContractError("Creative recommendations do not match the output contract.")
        ad_id = item["ad_variant_id"]
        if ad_id is not None and ad_id not in valid_ads:
            raise OutputContractError("A creative recommendation references a non-client ad.")
        if ad_id is not None and ad_id not in cited_ids:
            raise OutputContractError("A creative recommendation does not cite its ad metadata.")
        if not all(isinstance(item.get(key), str) and item[key] for key in ("element", "proposed_change")):
            raise OutputContractError("Creative recommendation text fields cannot be empty.")
        if item["reference"] is not None and not isinstance(item["reference"], str):
            raise OutputContractError("Creative recommendation reference must be text or null.")
        if ad_id is None and bundle.request.case_id not in cited_ids:
            raise OutputContractError("A new creative idea must cite the request.")
        if item["element"] == "visual":
            reference = item["reference"]
            if (
                ad_id is None
                or not isinstance(reference, str)
                or reference not in _visual_reference_labels(bundle, ad_id)
            ):
                raise OutputContractError(
                    "Visual creative recommendation does not reference a supplied asset or cutoff-visible frame."
                )
        elif ad_id is not None:
            ad = next(ad for ad in bundle.client.ads if ad.ad_id == ad_id)
            reference = item["reference"]
            if not isinstance(reference, str) or not any(
                reference.casefold() in text.casefold()
                for text in (ad.ad_copy or "", ad.cta or "")
            ):
                raise OutputContractError("Creative recommendation reference is not present in retrieved ad text.")
    if not isinstance(row["rationale"], str) or not row["rationale"].strip():
        raise OutputContractError("Rationale must be a non-empty string.")


def _decision_metrics(bundle: EvidenceBundle, candidates: Iterable[Any]) -> list[dict[str, Any]]:
    rows = []
    request = bundle.request
    for candidate in candidates:
        if candidate.ad_source != "campaign":
            continue
        primary = candidate.metrics.primary
        secondary = next(
            (
                metric
                for metric in candidate.metrics.secondary
                if metric.name == request.secondary_metric
            ),
            Metric(
                name=request.secondary_metric,
                value=None,
                unit="percent",
                status=MetricStatus.UNAVAILABLE,
                detail="No compatible secondary measurement was available.",
            ),
        )
        meets_limit: bool | None = None
        if secondary.status == MetricStatus.CONFIRMED and secondary.value is not None:
            if request.secondary_operator == "<=":
                meets_limit = secondary.value <= request.secondary_limit_pct
            elif request.secondary_operator == ">=":
                meets_limit = secondary.value >= request.secondary_limit_pct
        rows.append(
            {
                "ad_variant_id": candidate.key.ad_id,
                "scope": {"scope_id": candidate.key.scope_id},
                "primary": _contract_metric_row(primary),
                "secondary": {
                    **_contract_metric_row(secondary),
                    "operator": request.secondary_operator,
                    "limit": request.secondary_limit_pct,
                    "meets_limit": meets_limit,
                },
            }
        )
    return rows


def _metric_row(metric: Metric) -> dict[str, Any]:
    result: dict[str, Any] = {
        "name": metric.name,
        "value": metric.value,
        "unit": _output_unit(metric),
        "status": metric.status.value,
    }
    if metric.numerator is not None:
        result["numerator"] = metric.numerator
    if metric.denominator is not None:
        result["denominator"] = metric.denominator
    if metric.window_days is not None:
        result["window_days"] = metric.window_days
    if metric.definitions:
        result["definitions"] = list(metric.definitions)
    return result


def _contract_metric_row(metric: Metric) -> dict[str, Any]:
    return {
        "name": metric.name,
        "value": metric.value,
        "unit": _output_unit(metric),
        "status": metric.status.value,
    }


def _output_unit(metric: Metric) -> str:
    return "USD" if metric.unit == "USD/outcome" else metric.unit


def _comparison_rows(
    bundle: EvidenceBundle,
    constraints: ConstraintSpec,
) -> list[dict[str, Any]]:
    return [
        _comparison_row(comparison, bundle, constraints)
        for comparison in bundle.comparisons
    ]


def _comparison_row(
    comparison: ComparisonEvidence,
    bundle: EvidenceBundle,
    constraints: ConstraintSpec,
) -> dict[str, Any]:
    client_ids = {delivery.delivery_id for delivery in comparison.client.deliveries}
    peer_ids = {delivery.delivery_id for delivery in comparison.peers.deliveries}
    grouped: dict[tuple[str, str], list[Any]] = {}
    visible_arms = tuple(
        arm for arm in comparison.arms if arm.reported_on <= bundle.request.as_of
    )
    has_future_arms = len(visible_arms) != len(comparison.arms)
    for arm in visible_arms:
        partition_name = (
            "client"
            if arm.delivery_id in client_ids
            else "peer"
            if arm.delivery_id in peer_ids
            else "unclassified"
        )
        grouped.setdefault((arm.arm_id, partition_name), []).append(arm)
    summaries: list[_ArmMetrics] = []
    varied: set[str] = set()
    held_fixed: set[str] = set()
    assignment_methods: set[str] = set()
    for (arm_id, partition_name), arms in sorted(grouped.items()):
        varied.update(
            summary
            for arm in arms
            if (summary := _changed_element_summary(arm.changed_element))
        )
        held_fixed.update(
            summary
            for arm in arms
            if (summary := _held_fixed_summary(arm.held_fixed))
        )
        assignment_methods.update(
            arm.assignment_method for arm in arms if arm.assignment_method
        )
        summaries.append(
            _arm_metrics(
                arm_id,
                arms,
                comparison,
                bundle,
                constraints,
                partition_name,
            )
        )

    definitions = {
        summary.definitions
        for summary in summaries
        if summary.outcomes.value is not None
    }
    compatible_definitions = len(definitions) <= 1
    outcome_windows = {
        (summary.outcomes.window_days, summary.outcomes.definitions)
        for summary in summaries
        if summary.outcomes.status != MetricStatus.UNAVAILABLE
    }
    secondary_measurements = {
        (summary.secondary.window_days, summary.secondary.definitions)
        for summary in summaries
        if summary.secondary.status != MetricStatus.UNAVAILABLE
    }
    if not compatible_definitions:
        comparability_note = "Outcome measurement definitions differ across arms."
    elif len({window for window, _ in outcome_windows}) > 1:
        comparability_note = "Outcome observation windows differ across arms."
    elif len(secondary_measurements) > 1:
        comparability_note = "Secondary measurement windows or definitions differ across arms."
    elif has_future_arms:
        comparability_note = "Post-cutoff comparison arms were excluded."
    else:
        comparability_note = ""

    primary_results = [
        {
            "arm_id": summary.arm_id,
            "evidence_partition": summary.partition,
            "delivery_ids": list(summary.delivery_ids),
            **_metric_row(summary.primary),
            "spend_usd": summary.spend.value,
            "qualifying_outcomes": _metric_row(summary.outcomes),
            "assignment_methods": list(summary.assignment_methods),
        }
        for summary in summaries
    ]
    secondary_results = [
        {
            "arm_id": summary.arm_id,
            "evidence_partition": summary.partition,
            **_metric_row(summary.secondary),
            "operator": bundle.request.secondary_operator,
            "limit": bundle.request.secondary_limit_pct,
            "meets_limit": _meets_limit(summary.secondary, bundle),
        }
        for summary in summaries
    ]
    if (
        not comparison.complete
        or not compatible_definitions
        or len({window for window, _ in outcome_windows}) > 1
        or len(secondary_measurements) > 1
        or has_future_arms
    ):
        status = "incomplete"
        finding = (
            "Comparison data are incomplete or not measurement-compatible; "
            "no cross-arm result is treated as supported."
        )
    else:
        status = "analyzed"
        finding = _comparison_finding(
            summaries,
            assignment_methods,
            comparability_note,
            bundle,
        )
    source_ids = {comparison.comparison_id}
    source_ids.update(
        arm.delivery_id for arms in grouped.values() for arm in arms
    )
    source_ids.update(
        source_id for summary in summaries for source_id in summary.source_ids
    )
    return {
        "status": status,
        "comparison_id": comparison.comparison_id,
        "arms": sorted({summary.arm_id for summary in summaries}),
        "varied": sorted(varied),
        "held_fixed": sorted(held_fixed),
        "assignment_methods": sorted(assignment_methods),
        "primary_results": primary_results,
        "secondary_results": secondary_results,
        "finding": finding,
        "source_ids": sorted(source_ids),
    }


def _arm_metrics(
    arm_id: str,
    arms: list[Any],
    comparison: ComparisonEvidence,
    bundle: EvidenceBundle,
    constraints: ConstraintSpec,
    partition_name: str,
) -> _ArmMetrics:
    records: list[tuple[Metric, Metric, Metric, Metric]] = []
    source_ids: set[str] = set()
    delivery_ids: set[str] = set()
    for arm in arms:
        peer = partition_name == "peer"
        partition = comparison.peers if peer else comparison.client
        delivery = next(
            (
                item
                for item in partition.deliveries
                if item.delivery_id == arm.delivery_id
                and item.delivery_date <= bundle.request.as_of
            ),
            None,
        )
        if delivery is None:
            continue
        source_ids.update((arm.comparison_id, arm.delivery_id, delivery.delivery_id))
        delivery_ids.add(delivery.delivery_id)
        scoped_partition = replace(
            partition,
            deliveries=(delivery,),
            outcomes=tuple(
                item
                for item in partition.outcomes
                if item.report.delivery_id == delivery.delivery_id
                and item.report.reported_on <= bundle.request.as_of
            ),
            secondary_reports=tuple(
                item
                for item in partition.secondary_reports
                if item.report.delivery_id == delivery.delivery_id
                and item.report.reported_on <= bundle.request.as_of
            ),
            video_segments=tuple(
                item
                for item in partition.video_segments
                if item.delivery_id == delivery.delivery_id
                and item.reported_on <= bundle.request.as_of
            ),
        )
        scoped_bundle = replace(
            bundle,
            client=bundle.client if peer else scoped_partition,
            peers=scoped_partition if peer else bundle.peers,
        )
        metrics, _ = MetricsEngine().calculate(
            scoped_bundle,
            CandidateKey(delivery.ad_id, delivery.scope_id),
            constraints,
            peers=peer,
        )
        outcome = metrics.qualifying_outcomes
        secondary = _one_secondary(metrics.secondary, bundle.request.secondary_metric)
        records.append(
            (
                outcome,
                metrics.spend,
                secondary,
                metrics.primary,
            )
        )
        source_ids.update(outcome.source_ids)
        source_ids.update(secondary.source_ids)

    outcomes = [record[0] for record in records]
    spends = [record[1] for record in records]
    secondaries = [record[2] for record in records]
    primaries = [record[3] for record in records]
    definitions = {definition for metric in outcomes for definition in metric.definitions}
    outcome_metric = _sum_metrics(
        outcomes,
        name=bundle.request.success_event,
        unit="count",
        definitions=tuple(sorted(definitions)),
    )
    spend_metric = _sum_metrics(spends, name="spend", unit="USD")
    if len(definitions) > 1:
        outcome_metric = replace(
            outcome_metric,
            value=None,
            status=MetricStatus.UNAVAILABLE,
            detail="Outcome reports use incompatible measurement definitions.",
        )
    if bundle.request.objective == "cost_per_outcome":
        if outcome_metric.value is None or outcome_metric.value <= 0:
            primary = Metric(
                "cost_per_outcome",
                None,
                "USD/outcome",
                outcome_metric.status,
                source_ids=outcome_metric.source_ids + spend_metric.source_ids,
                detail="Cost per outcome is undefined without a positive measured outcome count.",
            )
        else:
            primary = Metric(
                "cost_per_outcome",
                spend_metric.value / outcome_metric.value,
                "USD/outcome",
                outcome_metric.status,
                numerator=spend_metric.value,
                denominator=outcome_metric.value,
                definitions=outcome_metric.definitions,
                source_ids=outcome_metric.source_ids + spend_metric.source_ids,
            )
    elif bundle.request.objective == "max_confirmed_outcomes":
        primary = outcome_metric
    else:
        primary = _sum_metrics(
            primaries,
            name="net_value",
            unit="USD",
        )
    secondary_metric = _aggregate_secondary(
        secondaries,
        bundle.request.secondary_metric,
    )
    methods = tuple(sorted({arm.assignment_method for arm in arms if arm.assignment_method}))
    source_ids.update(
        source_id for metric in (*outcomes, *spends, *secondaries, *primaries)
        for source_id in metric.source_ids
    )
    return _ArmMetrics(
        arm_id=arm_id,
        partition=partition_name,
        primary=primary,
        outcomes=outcome_metric,
        spend=spend_metric,
        secondary=secondary_metric,
        source_ids=tuple(sorted(source_ids)),
        definitions=tuple(sorted(definitions)),
        assignment_methods=methods,
        delivery_ids=tuple(sorted(delivery_ids)),
    )


def _one_secondary(metrics: tuple[Metric, ...], metric_name: str) -> Metric:
    matches = tuple(metric for metric in metrics if metric.name == metric_name)
    if len(matches) == 1:
        return matches[0]
    if not matches:
        return Metric(metric_name, None, "percent", MetricStatus.UNAVAILABLE)
    windows = {metric.window_days for metric in matches}
    if len(windows) != 1:
        return Metric(
            metric_name,
            None,
            "percent",
            MetricStatus.UNAVAILABLE,
            source_ids=tuple(sorted({source_id for m in matches for source_id in m.source_ids})),
            detail="Multiple observation windows cannot be pooled.",
        )
    return _aggregate_secondary(matches, metric_name)


def _aggregate_secondary(metrics: list[Metric], metric_name: str) -> Metric:
    if not metrics:
        return Metric(metric_name, None, "percent", MetricStatus.UNAVAILABLE)
    windows = {metric.window_days for metric in metrics}
    definitions = {metric.definitions for metric in metrics}
    if len(windows) != 1 or len(definitions) > 1:
        return Metric(
            metric_name,
            None,
            "percent",
            MetricStatus.UNAVAILABLE,
            source_ids=tuple(sorted({source_id for metric in metrics for source_id in metric.source_ids})),
            detail="Secondary measurements use incompatible windows or definitions.",
        )
    numerator = _sum_available(metric.numerator for metric in metrics)
    denominator = _sum_available(metric.denominator for metric in metrics)
    status = _combined_status(metrics)
    value = (
        Decimal(100) * numerator / denominator
        if numerator is not None and denominator is not None and denominator > 0
        else None
    )
    if denominator == 0:
        status = MetricStatus.UNAVAILABLE
    return Metric(
        metric_name,
        value,
        "percent",
        status,
        numerator=numerator,
        denominator=denominator,
        window_days=next(iter(windows)),
        definitions=next(iter(definitions)),
        source_ids=tuple(sorted({source_id for metric in metrics for source_id in metric.source_ids})),
    )


def _sum_metrics(
    metrics: list[Metric],
    *,
    name: str,
    unit: str,
    definitions: tuple[str, ...] = (),
) -> Metric:
    if not metrics:
        return Metric(name, None, unit, MetricStatus.UNAVAILABLE, definitions=definitions)
    value = _sum_available(metric.value for metric in metrics)
    return Metric(
        name,
        value,
        unit,
        _combined_status(metrics),
        definitions=definitions or tuple(
            sorted({definition for metric in metrics for definition in metric.definitions})
        ),
        source_ids=tuple(sorted({source_id for metric in metrics for source_id in metric.source_ids})),
    )


def _combined_status(metrics: list[Metric]) -> MetricStatus:
    statuses = {metric.status for metric in metrics}
    if MetricStatus.PENDING in statuses:
        return MetricStatus.PENDING
    if MetricStatus.PROJECTED in statuses:
        return MetricStatus.PROJECTED
    if MetricStatus.PARTIAL_WINDOW in statuses or (
        MetricStatus.UNAVAILABLE in statuses
        and any(metric.value is not None for metric in metrics)
    ):
        return MetricStatus.PARTIAL_WINDOW
    if MetricStatus.UNAVAILABLE in statuses:
        return MetricStatus.UNAVAILABLE
    return MetricStatus.CONFIRMED


def _sum_available(values: Iterable[Decimal | None]) -> Decimal | None:
    materialized = tuple(value for value in values if value is not None)
    if not materialized:
        return None
    return sum(materialized, Decimal(0))


def _meets_limit(metric: Metric, bundle: EvidenceBundle) -> bool | None:
    if metric.status != MetricStatus.CONFIRMED or metric.value is None:
        return None
    if bundle.request.secondary_operator == "<=":
        return metric.value <= bundle.request.secondary_limit_pct
    return metric.value >= bundle.request.secondary_limit_pct


def _comparison_finding(
    summaries: list[_ArmMetrics],
    assignment_methods: set[str],
    comparability_note: str,
    bundle: EvidenceBundle,
) -> str:
    details = []
    for arm in summaries:
        count = "unavailable" if arm.outcomes.value is None else str(arm.outcomes.value)
        spend = "unavailable" if arm.spend.value is None else f"${_money_text(arm.spend.value)}"
        primary_value = (
            "unavailable"
            if arm.primary.value is None
            else f"{arm.primary.value} {arm.primary.unit}"
        )
        secondary_value = (
            "unavailable"
            if arm.secondary.value is None
            else f"{arm.secondary.value}%"
        )
        meets = _metric_limit_text(arm.secondary, bundle)
        arm_label = f"{arm.arm_id} ({arm.partition})"
        details.append(
            f"{arm_label}: {spend} spend, {count} qualifying outcomes, "
            f"primary {primary_value} ({arm.primary.status.value}), "
            f"secondary {secondary_value} ({arm.secondary.status.value}; {meets})"
        )
    method_text = ", ".join(sorted(assignment_methods)) or "not recorded"
    message = (
        "Descriptive comparison only; no causal effect is asserted. "
        f"Assignment method(s): {method_text}. " + "; ".join(details) + "."
    )
    if comparability_note:
        message += f" {comparability_note}"
    return message


def _changed_element_summary(value: str) -> str:
    sentences = [sentence.strip() for sentence in value.split(".") if sentence.strip()]
    for sentence in sentences:
        if re.search(r"\b(changed|variation|difference|differs)\b", sentence, re.IGNORECASE):
            return sentence.rstrip(".") + "."
    return value.strip()


def _held_fixed_summary(value: str) -> str:
    match = re.search(
        r"\b(?:both arms shared|held fixed were|held constant were)\s+([^.;]+)",
        value,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    sentences = [sentence.strip() for sentence in value.split(".") if sentence.strip()]
    return sentences[0] if sentences else value.strip()


def _metric_limit_text(metric: Metric, bundle: EvidenceBundle) -> str:
    if metric.status != MetricStatus.CONFIRMED or metric.value is None:
        return "limit not established"
    meets = _meets_limit(metric, bundle)
    if meets is None:
        return "limit not established"
    return "meets limit" if meets else "fails limit"


def _experiment_rows(
    proposals: tuple[ExperimentProposal, ...],
    bundle: EvidenceBundle,
    available_budget: Decimal,
) -> list[dict[str, Any]]:
    rows = []
    for proposal in proposals:
        row: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": list(proposal.arms),
            "varied": list(proposal.varied),
            "held_fixed": list(proposal.held_fixed),
            "success_metric": proposal.success_metric,
            "guardrails": list(proposal.guardrails),
            "decision_rule": proposal.decision_rule,
            "source_ids": list(proposal.source_ids),
        }
        question = bundle.request.question
        per_arm = _MEDIA_PER_ARM.search(question)
        fees = _ONE_TIME_FEE.findall(question)
        if _MONEY.search(question):
            if per_arm or fees:
                media_text = (
                    (per_arm.group("amount1") or per_arm.group("amount2"))
                    if per_arm
                    else None
                )
                media = _decimal_text(media_text) if media_text else Decimal(0)
                fee_total = sum((_decimal_text(value) for value in fees), Decimal(0))
                estimated = media * len(proposal.arms) + fee_total
                available_per_arm = (
                    max(available_budget - fee_total, Decimal(0))
                    / len(proposal.arms)
                    if media_text
                    else None
                )
                row.update(
                    {
                        "estimated_cost_usd_per_arm": media if media_text else None,
                        "fees_usd": fee_total,
                        "estimated_cost_usd": estimated,
                        "cost_basis": (
                            "Stated minimum media per arm plus explicitly stated fees."
                            if per_arm
                            else "Explicitly stated fees; media cost was not specified."
                        ),
                        "available_for_test_usd": available_budget,
                        "fits_budget": available_budget >= estimated,
                        "available_per_arm_usd": available_per_arm,
                        "budget_margin_usd": available_budget - estimated,
                        "shortfall_usd": max(estimated - available_budget, Decimal(0)),
                    }
                )
            else:
                row["cost_unresolved"] = True
        deadline = _explicit_test_deadline(question, bundle.request.as_of)
        if deadline is not None:
            row["test_result_deadline"] = deadline.isoformat()
            duration = _TEST_DURATION.search(question)
            if duration is None:
                row["fits_deadline"] = None
                row["deadline_note"] = "No test duration or settling window was stated."
            else:
                amount = int(duration.group(1))
                days = amount * (7 if duration.group(2).casefold() == "week" else 1)
                earliest_result = bundle.request.as_of.toordinal() + days
                row["fits_deadline"] = (
                    False if earliest_result > deadline.toordinal() else None
                )
                if row["fits_deadline"] is None:
                    row["deadline_note"] = (
                        "A start date is unstated, so a possible fit from the cutoff cannot be confirmed."
                    )
                else:
                    row["deadline_note"] = (
                        "The stated duration exceeds the time remaining even if the test starts at the cutoff."
                    )
        rows.append(row)
    return rows


def _explicit_test_deadline(question: str, as_of: date) -> date | None:
    lowered = question.casefold()
    for match in _DATE.finditer(question):
        context_start = max(0, match.start() - 50)
        context_end = min(len(question), match.end() + 50)
        context = lowered[context_start:context_end]
        if not any(term in context for term in ("test", "experiment")) or not any(
            term in context for term in ("result", "settle")
        ):
            continue
        month = match.group(1).casefold()
        day = int(match.group(2))
        year = int(match.group(3)) if match.group(3) else as_of.year
        try:
            candidate = date(year, _month_number(month), day)
        except ValueError:
            continue
        if match.group(3) is None and candidate < as_of:
            try:
                candidate = candidate.replace(year=year + 1)
            except ValueError:
                continue
        return candidate
    return None


def _month_number(month: str) -> int:
    return (
        "january february march april may june july august september october november december"
        .split()
        .index(month)
        + 1
    )


def _evidence_rows(
    result: DecisionResult,
    bundle: EvidenceBundle,
    comparisons: list[dict[str, Any]],
    review: Any,
) -> list[dict[str, str]]:
    known = _known_bundle_sources(bundle)
    details: dict[str, set[str]] = {}

    def cite(source_ids: Iterable[str], detail: str) -> None:
        for source_id in source_ids:
            if source_id not in known:
                raise OutputContractError(
                    f"Decision source ID {source_id!r} is absent from the evidence bundle."
                )
            details.setdefault(source_id, set()).add(detail)

    cite(
        (reference.source_id for reference in result.evidence_references),
        "Retrieved evidence used during request interpretation and decision review.",
    )
    if result.plan is not None:
        for allocation in result.plan.allocations:
            cite(
                allocation.source_ids,
                f"Supports the allocation to ad {allocation.ad_id} in scope {allocation.scope_id}.",
            )
        for candidate in result.plan.candidates:
            cite(
                candidate.supporting_source_ids,
                f"Supports candidate metrics and eligibility for ad {candidate.key.ad_id} in scope {candidate.key.scope_id}.",
            )
    for comparison in comparisons:
        cite(
            comparison.get("source_ids", ()),
            f"Supports comparison {comparison.get('comparison_id') or 'proposal'}.",
        )
    for recommendation in review.creative_recommendations:
        cite(
            recommendation.source_ids,
            "Supports a grounded text or observed-asset creative recommendation.",
        )
    for finding in result.reversal_findings:
        cite(
            finding.source_ids,
            f"Supports hypothetical sensitivity scenario {finding.scenario}; it is not confirmed evidence.",
        )
    for observation in review.creative_observations:
        cite(
            observation.source_ids,
            f"Visual observation for {observation.ad_variant_id} at {observation.reference_label}: {observation.observation}",
        )
    for hypothesis in review.creative_hypotheses:
        cite(
            hypothesis.source_ids,
            f"Hypothesis for {hypothesis.ad_variant_id} at {hypothesis.reference_label}: {hypothesis.hypothesis}",
        )
    for proposal in review.experiment_proposals:
        cite(
            proposal.source_ids,
            "Supports the requested controlled experiment proposal.",
        )
    return [
        {
            "source_id": source_id,
            "detail": "; ".join(sorted(source_details)),
        }
        for source_id, source_details in sorted(details.items())
    ]


def _known_bundle_sources(
    bundle: EvidenceBundle,
) -> dict[str, EvidenceReference]:
    known = {reference.source_id: reference for reference in bundle.evidence_refs}

    def add(source_id: str, source_type: str, detail: str) -> None:
        known.setdefault(source_id, EvidenceReference(source_id, source_type, detail))

    add(bundle.request.case_id, "marketing_request", "Marketing request and cutoff.")
    add(bundle.request.campaign_id, "campaign_brief", "Campaign brief.")
    for partition_name, partition in (
        ("client", bundle.client),
        ("peer", bundle.peers),
    ):
        for scope in partition.scopes:
            add(scope.scope_id, f"{partition_name}_scope", "Retrieved scope record.")
        for ad in partition.ads:
            add(ad.ad_id, f"{partition_name}_ad", "Retrieved ad metadata.")
        for delivery in partition.deliveries:
            add(delivery.delivery_id, "delivery", "Retrieved delivery record.")
        for outcome in partition.outcomes:
            add(outcome.report.report_id, "outcome_report", "Retrieved outcome report.")
        for secondary in partition.secondary_reports:
            add(secondary.report.report_id, "secondary_report", "Retrieved secondary report.")
        for segment in partition.video_segments:
            add(segment.segment_report_id, "video_segment", "Retrieved video segment report.")
    for limit in bundle.ad_limits:
        add(limit.limit_id, "ad_limit", "Retrieved effective spending or capacity limit.")
    for comparison in bundle.comparisons:
        add(comparison.comparison_id, "ab_comparison", "Retrieved A/B comparison metadata.")
        for arm in comparison.arms:
            add(arm.delivery_id, "comparison_delivery", "Delivery assigned to a comparison arm.")
        for partition in (comparison.client, comparison.peers):
            for delivery in partition.deliveries:
                add(delivery.delivery_id, "comparison_delivery", "Delivery assigned to a comparison arm.")
            for outcome in partition.outcomes:
                add(outcome.report.report_id, "outcome_report", "Retrieved comparison outcome report.")
            for secondary in partition.secondary_reports:
                add(secondary.report.report_id, "secondary_report", "Retrieved comparison secondary report.")
            for segment in partition.video_segments:
                add(segment.segment_report_id, "video_segment", "Retrieved comparison video report.")
    return known


def _visual_reference_labels(
    bundle: EvidenceBundle,
    ad_id: str,
) -> frozenset[str]:
    ad = next(
        (item for item in bundle.client.ads if item.ad_id == ad_id),
        None,
    )
    if ad is None:
        return frozenset()
    media_paths = tuple(
        item.strip().replace("\\", "/")
        for item in ad.media_path.splitlines()
        if item.strip()
    )
    labels = {
        path
        for path in media_paths
        if path.casefold().endswith((".jpg", ".jpeg", ".png", ".webp"))
    }
    video_paths = tuple(
        path
        for path in media_paths
        if path.casefold().endswith((".mp4", ".mov", ".webm"))
    )
    if len(video_paths) == 1:
        delivery_ids = {
            delivery.delivery_id
            for delivery in bundle.client.deliveries
            if delivery.ad_id == ad_id
        }
        for segment in bundle.client.video_segments:
            if (
                segment.delivery_id in delivery_ids
                and segment.reported_on <= bundle.request.as_of
                and segment.segment_start_ms >= 0
                and segment.segment_end_ms >= segment.segment_start_ms
            ):
                timestamp_ms = (
                    segment.segment_start_ms + segment.segment_end_ms
                ) // 2
                labels.add(
                    f"{video_paths[0]} @ {format_video_timestamp(timestamp_ms)}"
                )
    return frozenset(labels)


def _grounded_rationale(
    bundle: EvidenceBundle,
    plan: Any,
    metric_rows: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    experiments: list[dict[str, Any]],
    review: Any,
    unresolved: tuple[Any, ...],
    reversal_findings: tuple[Any, ...] = (),
) -> str:
    request = bundle.request
    spent = plan.budget_usd - plan.unallocated_budget_usd
    parts = [
        f"Objective: {plan.objective} for the qualifying event {request.success_event}.",
        f"The validated plan allocates ${_money_text(spent)} of ${_money_text(plan.budget_usd)}; "
        f"${_money_text(plan.unallocated_budget_usd)} remains unallocated.",
        "Independent validation confirmed the modeled eligibility, spending and capacity constraints, and exact budget reconciliation.",
    ]
    if plan.allocations:
        placements = "; ".join(
            f"{allocation.ad_id}/{allocation.scope_id}: "
            f"${_money_text(allocation.allocation_usd)} ({allocation.status.value})"
            for allocation in plan.allocations
        )
        parts.append("Funded placements: " + placements + ".")
    rejected = [
        candidate
        for candidate in plan.candidates
        if candidate.ad_source == "campaign" and not candidate.can_allocate
    ]
    if rejected:
        reasons = sorted(
            {
                reason
                for candidate in rejected
                for reason in candidate.reasons
            }
        )
        examples = ", ".join(
            f"{candidate.key.ad_id}/{candidate.key.scope_id}"
            for candidate in rejected[:6]
        )
        parts.append(
            f"{len(rejected)} client candidate placement(s) were rejected; "
            f"principal reasons: {', '.join(reasons) or 'insufficient support'}. "
            f"Examples: {examples}. All candidates and metrics remain in decision_metrics_json."
        )
    if request.secondary_metric:
        parts.append(
            f"Secondary guardrail: {request.secondary_metric} "
            f"{request.secondary_operator} {request.secondary_limit_pct}%."
        )
    funded_metrics = [
        row
        for row in metric_rows
        if any(
            allocation.ad_id == row["ad_variant_id"]
            and allocation.scope_id == row["scope"]["scope_id"]
            for allocation in plan.allocations
        )
    ]
    if funded_metrics:
        details = []
        for row in funded_metrics:
            primary = row["primary"]
            secondary = row["secondary"]
            primary_value = (
                "unavailable"
                if primary["value"] is None
                else f"{primary['value']} {primary['unit']}"
            )
            secondary_value = (
                "unavailable"
                if secondary["value"] is None
                else f"{secondary['value']} {secondary['unit']}"
            )
            meets = secondary["meets_limit"]
            guardrail = (
                "not established"
                if meets is None
                else "passes"
                if meets
                else "fails"
            )
            details.append(
                f"{row['ad_variant_id']}/{row['scope']['scope_id']}: "
                f"primary {primary_value} ({primary['status']}), "
                f"secondary {secondary_value} ({secondary['status']}; {guardrail})"
            )
        parts.append("Funded-candidate metrics: " + "; ".join(details) + ".")
    for comparison in comparisons:
        if comparison.get("status") in {"analyzed", "incomplete"}:
            parts.append(comparison["finding"])
    if experiments:
        parts.append(
            f"{len(experiments)} controlled experiment proposal(s) are listed separately; "
            "their costs are not deducted from rollout allocations."
        )
    if review.creative_recommendations:
        parts.append(
            f"{len(review.creative_recommendations)} creative recommendation(s) "
            "are grounded in retrieved ad copy, CTA metadata, or observed assets."
        )
    if review.creative_observations:
        parts.append(
            "Visual observations: "
            + "; ".join(
                f"{item.reference_label} ({', '.join(item.source_ids)}): {item.observation}"
                for item in review.creative_observations
            )
            + "."
        )
    if review.creative_hypotheses:
        parts.append(
            "Creative hypotheses, not confirmed effects: "
            + "; ".join(
                f"{item.reference_label}: {item.hypothesis}"
                for item in review.creative_hypotheses
            )
            + "."
        )
    for finding in reversal_findings:
        if finding.decision_changed is None:
            parts.append(
                f"Hypothetical sensitivity {finding.scenario} is unavailable: {finding.assumption}"
            )
            continue
        after = (
            "; ".join(
                f"{item.ad_variant_id}/{item.scope_id} ${_money_text(item.allocation_usd)}"
                for item in finding.after
            )
            or "no placements"
        )
        change = (
            "changes"
            if finding.decision_changed
            else "does not change"
        )
        parts.append(
            f"Hypothetical sensitivity {finding.scenario} {change} the deterministic allocation: "
            f"{finding.assumption} Counterfactual placements: {after}. "
            "This scenario is separate from confirmed evidence and the submitted plan."
        )
    if any(item.get("cost_unresolved") for item in experiments):
        parts.append(
            "Experiment pricing was stated but could not be parsed safely; no test-budget fit is claimed."
        )
    if any(item.get("fits_deadline") is None for item in experiments):
        parts.append(
            "A stated test-result deadline could not be evaluated because no test duration or settling window was supplied."
        )
    if plan.unallocated_budget_usd > 0:
        parts.append(
            "The remaining budget is not assigned without additional supported, eligible capacity."
        )
    if unresolved:
        codes = sorted({condition.code for condition in unresolved})
        parts.append("Unresolved conditions: " + ", ".join(codes[:8]) + ".")
    if not parts:
        return "No supported decision rationale is available."
    return " ".join(parts)


def _json_text(value: Any) -> str:
    return json.dumps(_jsonable(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise OutputContractError("Non-finite numeric values are not allowed.")
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _money_text(value: Decimal) -> str:
    return f"{value.quantize(Decimal('0.01')):.2f}"


def _decimal(value: Any, label: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise OutputContractError(f"{label} must be a decimal number.")
    try:
        parsed = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise OutputContractError(f"{label} must be a decimal number.") from error
    if not parsed.is_finite():
        raise OutputContractError(f"{label} must be finite.")
    return parsed


def _decimal_text(value: str) -> Decimal:
    return Decimal(value.replace(",", ""))
