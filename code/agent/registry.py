"""Validated, case-bound tools for evidence retrieval and deterministic decisions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Mapping

from code.engine import (
    BudgetAllocator,
    CandidateBuilder,
    ConstraintExtractor,
    ConstraintSpec,
    MetricsEngine,
    PlanValidator,
)
from code.engine.contracts import CandidateKey, DecisionPlan
from code.models import EvidenceBundle
from code.tools import AgentTools

from .serialization import to_json_value


class ToolError(RuntimeError):
    pass


class ToolArgumentError(ToolError, ValueError):
    pass


class ToolExecutionError(ToolError):
    pass


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    name: str
    arguments: dict[str, Any]
    result: Any
    source_ids: tuple[str, ...]
    summary: dict[str, Any]

    def to_model_json(self) -> str:
        return json.dumps(
            {
                "result": to_json_value(self.result),
                "source_ids": self.source_ids,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )


ToolHandler = Callable[[dict[str, Any]], Any]


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler

    def provider_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(
        self,
        *,
        case_id: str,
        model_identifier: str = "unconfigured",
        decision_summary: Callable[[], dict[str, Any] | None] | None = None,
        decision_plan: Callable[[], DecisionPlan | None] | None = None,
    ) -> None:
        self.case_id = case_id
        self.model_identifier = model_identifier
        self._definitions: dict[str, ToolDefinition] = {}
        self._decision_summary = decision_summary or (lambda: None)
        self._decision_plan = decision_plan or (lambda: None)

    @property
    def definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(self._definitions.values())

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
    ) -> None:
        if not name.isidentifier():
            raise ValueError(f"Invalid tool name {name!r}.")
        if name in self._definitions:
            raise ValueError(f"Tool {name!r} is already registered.")
        if (
            parameters.get("type") != "object"
            or not isinstance(parameters.get("properties"), dict)
            or parameters.get("additionalProperties") is not False
        ):
            raise ValueError("Tool schemas must be closed JSON objects.")
        self._definitions[name] = ToolDefinition(
            name,
            description,
            parameters,
            handler,
        )

    def provider_tools(
        self,
        allowed_names: frozenset[str] | None = None,
    ) -> tuple[dict[str, Any], ...]:
        if allowed_names is not None:
            unknown = allowed_names - self._definitions.keys()
            if unknown:
                raise ValueError(
                    f"Unknown tool name(s): {', '.join(sorted(unknown))}."
                )
        return tuple(
            definition.provider_schema()
            for name, definition in self._definitions.items()
            if allowed_names is None or name in allowed_names
        )

    def validate_arguments(self, name: str, arguments: Any) -> dict[str, Any]:
        definition = self._definitions.get(name)
        if definition is None:
            raise ToolArgumentError(f"Unknown tool {name!r}.")
        if not isinstance(arguments, dict) or not all(
            isinstance(key, str) for key in arguments
        ):
            raise ToolArgumentError("Tool arguments must be a JSON object.")
        properties: dict[str, Any] = definition.parameters["properties"]
        unknown = set(arguments) - set(properties)
        if unknown:
            raise ToolArgumentError(
                f"Unexpected argument(s) for {name}: {', '.join(sorted(unknown))}."
            )
        required = definition.parameters.get("required", [])
        missing = set(required) - set(arguments)
        if missing:
            raise ToolArgumentError(
                f"Missing required argument(s) for {name}: {', '.join(sorted(missing))}."
            )
        for key, value in arguments.items():
            _validate_value(name, key, value, properties[key])
        return dict(arguments)

    def execute(self, name: str, arguments: Any) -> ToolExecutionResult:
        validated = self.validate_arguments(name, arguments)
        definition = self._definitions[name]
        try:
            result = definition.handler(validated)
        except ToolError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise ToolExecutionError(
                f"Tool {name!r} could not complete: {type(error).__name__}."
            ) from error
        source_ids = tuple(sorted(_extract_source_ids(result)))
        return ToolExecutionResult(
            name=name,
            arguments=validated,
            result=result,
            source_ids=source_ids,
            summary=_safe_summary(result),
        )

    def decision_summary(self) -> dict[str, Any] | None:
        return self._decision_summary()

    def decision_plan(self) -> DecisionPlan | None:
        return self._decision_plan()


@dataclass(slots=True)
class _CaseContext:
    bundle: EvidenceBundle
    agent_tools: AgentTools
    allowed_scopes: frozenset[str]
    allowed_ads: frozenset[str]
    allowed_client_ads: frozenset[str]
    known_delivery_ids: set[str]
    constraints: ConstraintSpec | None = None
    plan: DecisionPlan | None = None


def build_case_tool_registry(
    bundle: EvidenceBundle,
    agent_tools: AgentTools,
    *,
    model_identifier: str = "unconfigured",
) -> ToolRegistry:
    """Create tools whose case, campaign, and evidence cutoff are immutable."""

    delivery_ids = {
        item.delivery_id
        for partition in (bundle.client, bundle.peers)
        for item in partition.deliveries
    }
    delivery_ids.update(item.delivery_id for item in bundle.unclassified_deliveries)
    all_ads = bundle.client.ads + bundle.peers.ads
    context = _CaseContext(
        bundle=bundle,
        agent_tools=agent_tools,
        allowed_scopes=frozenset(
            scope.scope_id for scope in bundle.scopes + bundle.peer_scopes
        ),
        allowed_ads=frozenset(ad.ad_id for ad in all_ads),
        allowed_client_ads=frozenset(
            ad.ad_id
            for ad in bundle.client.ads
            if ad.ad_source == "campaign"
            and ad.campaign_id == bundle.request.campaign_id
        ),
        known_delivery_ids=delivery_ids,
    )
    registry = ToolRegistry(
        case_id=bundle.request.case_id,
        model_identifier=model_identifier,
        decision_summary=lambda: _decision_summary(context.plan),
        decision_plan=lambda: context.plan,
    )
    request = bundle.request

    def register(
        name: str,
        description: str,
        properties: dict[str, Any],
        handler: ToolHandler,
        required: tuple[str, ...] = (),
    ) -> None:
        registry.register(
            name,
            description,
            {
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": False,
            },
            handler,
        )

    register(
        "get_campaign_brief",
        "Retrieve the brief for the campaign attached to this case.",
        {},
        lambda args: _no_argument_result(args, bundle.campaign_brief),
    )
    register(
        "get_eligible_scopes",
        "List only scopes explicitly eligible for this case.",
        {},
        lambda args: _no_argument_result(
            args,
            tuple(scope for scope in bundle.scopes if scope.eligible is True),
        ),
    )
    register(
        "get_ad_metadata",
        "Retrieve metadata for an ad present in this case's evidence bundle.",
        {"ad_id": {"type": "string"}},
        lambda args: _require_ad(context, args["ad_id"]),
        ("ad_id",),
    )

    def get_deliveries(args: dict[str, Any]) -> tuple[Any, ...]:
        scope_ids = args.get("scope_ids", sorted(context.allowed_scopes))
        ad_ids = args.get("ad_ids", sorted(context.allowed_ads))
        _require_allowed_ids(scope_ids, context.allowed_scopes, "scope")
        _require_allowed_ids(ad_ids, context.allowed_ads, "ad")
        scope_set = set(scope_ids)
        ad_set = set(ad_ids)
        found = agent_tools.get_delivery_history(
            tuple(sorted(scope_set)),
            request.as_of,
            (),
        )
        found = tuple(
            delivery
            for delivery in found
            if delivery.scope_id in scope_set and delivery.ad_id in ad_set
        )
        context.known_delivery_ids.update(item.delivery_id for item in found)
        return found

    register(
        "get_historical_deliveries",
        "Retrieve deliveries for this case's scopes or ads, filtered at its fixed as_of date.",
        {
            "scope_ids": {"type": "array", "items": {"type": "string"}},
            "ad_ids": {"type": "array", "items": {"type": "string"}},
        },
        get_deliveries,
    )

    def get_outcomes(args: dict[str, Any]) -> tuple[Any, ...]:
        _require_known_deliveries(context, args["delivery_ids"])
        return agent_tools.get_outcome_evidence(args["delivery_ids"], request.as_of)

    register(
        "get_outcome_evidence",
        "Retrieve cutoff-visible outcome reports for deliveries in this case.",
        {"delivery_ids": {"type": "array", "items": {"type": "string"}}},
        get_outcomes,
        ("delivery_ids",),
    )

    def get_secondary(args: dict[str, Any]) -> tuple[Any, ...]:
        _require_known_deliveries(context, args["delivery_ids"])
        return agent_tools.get_secondary_evidence(args["delivery_ids"], request.as_of)

    register(
        "get_secondary_evidence",
        "Retrieve cutoff-visible secondary reports for deliveries in this case.",
        {"delivery_ids": {"type": "array", "items": {"type": "string"}}},
        get_secondary,
        ("delivery_ids",),
    )
    register(
        "get_spending_and_capacity_limits",
        "Retrieve effective spending and fulfillment limits for this case at its fixed as_of date.",
        {},
        lambda args: _no_argument_result(
            args,
            agent_tools.get_applicable_limits(request.case_id, request.as_of),
        ),
    )

    def get_comparisons(args: dict[str, Any]) -> tuple[Any, ...]:
        _require_known_deliveries(context, args["delivery_ids"])
        return agent_tools.get_ab_comparisons(args["delivery_ids"], request.as_of)

    register(
        "get_ab_comparisons",
        "Retrieve completed cutoff-visible comparisons linked to this case's deliveries.",
        {"delivery_ids": {"type": "array", "items": {"type": "string"}}},
        get_comparisons,
        ("delivery_ids",),
    )

    def get_creative(args: dict[str, Any]) -> Any:
        ad_id = args["ad_id"]
        _require_allowed_ids([ad_id], context.allowed_ads, "ad")
        return agent_tools.get_creative_metadata(ad_id)

    register(
        "get_creative_metadata",
        "Retrieve creative metadata and confined media paths for an ad in this case.",
        {"ad_id": {"type": "string"}},
        get_creative,
        ("ad_id",),
    )
    register(
        "get_video_segment_evidence",
        "Retrieve cutoff-visible video segment evidence for deliveries in this case.",
        {"delivery_ids": {"type": "array", "items": {"type": "string"}}},
        lambda args: _get_video_segments(context, args["delivery_ids"], request.as_of),
        ("delivery_ids",),
    )
    register(
        "build_evidence_bundle",
        "Return the already-built, point-in-time evidence bundle for this case.",
        {},
        lambda args: _no_argument_result(args, bundle),
    )

    def reconstruct_metrics(args: dict[str, Any]) -> Any:
        key = CandidateKey(args["ad_id"], args["scope_id"])
        _require_allowed_ids([key.ad_id], context.allowed_client_ads, "client ad")
        _require_allowed_ids([key.scope_id], frozenset(s.scope_id for s in bundle.scopes), "scope")
        if context.constraints is None:
            context.constraints = ConstraintExtractor().extract(bundle)
        return MetricsEngine().calculate(bundle, key, context.constraints)

    register(
        "reconstruct_metrics",
        "Reconstruct deterministic metrics for a client ad and scope in this case.",
        {
            "ad_id": {"type": "string"},
            "scope_id": {"type": "string"},
        },
        reconstruct_metrics,
        ("ad_id", "scope_id"),
    )

    def generate_allocations(args: dict[str, Any]) -> DecisionPlan:
        _require_no_arguments(args)
        if context.constraints is None:
            context.constraints = ConstraintExtractor().extract(bundle)
        candidates = CandidateBuilder().build(bundle, context.constraints)
        context.plan = BudgetAllocator().allocate(
            bundle,
            context.constraints,
            candidates,
        )
        return context.plan

    register(
        "generate_deterministic_allocations",
        "Generate an allocation using only the deterministic engine and this case's constraints.",
        {},
        generate_allocations,
    )

    def validate_plan(args: dict[str, Any]) -> Any:
        _require_no_arguments(args)
        if context.plan is None or context.constraints is None:
            raise ToolExecutionError(
                "Generate a deterministic allocation before validating a plan."
            )
        return PlanValidator().validate(bundle, context.constraints, context.plan)

    register(
        "validate_allocation_plan",
        "Independently validate the deterministic plan previously generated for this case.",
        {},
        validate_plan,
    )
    return registry


def _validate_value(
    tool_name: str,
    key: str,
    value: Any,
    schema: Mapping[str, Any],
) -> None:
    expected_type = schema.get("type")
    validators: dict[str, Callable[[Any], bool]] = {
        "string": lambda item: isinstance(item, str),
        "array": lambda item: isinstance(item, list),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
        "boolean": lambda item: isinstance(item, bool),
        "object": lambda item: isinstance(item, dict),
    }
    is_valid = validators.get(expected_type)
    if is_valid is None or not is_valid(value):
        raise ToolArgumentError(
            f"Argument {key!r} for {tool_name} must be {expected_type}."
        )
    if isinstance(value, str) and len(value) > int(schema.get("maxLength", 512)):
        raise ToolArgumentError(f"Argument {key!r} for {tool_name} is too long.")
    if isinstance(value, list):
        if len(value) > int(schema.get("maxItems", 200)):
            raise ToolArgumentError(f"Argument {key!r} for {tool_name} has too many items.")
        item_schema = schema.get("items")
        if item_schema:
            for item in value:
                _validate_value(tool_name, f"{key}[]", item, item_schema)
    if "enum" in schema and value not in schema["enum"]:
        raise ToolArgumentError(f"Argument {key!r} for {tool_name} has an invalid value.")


def _require_allowed_ids(
    values: list[str],
    allowed: frozenset[str],
    label: str,
) -> None:
    invalid = sorted(set(values) - allowed)
    if invalid:
        raise ToolExecutionError(
            f"Unknown {label} identifier(s) for the bound case: {', '.join(invalid)}."
        )


def _require_no_arguments(arguments: dict[str, Any]) -> None:
    if arguments:
        raise ToolArgumentError("This tool takes no arguments.")


def _no_argument_result(arguments: dict[str, Any], result: Any) -> Any:
    _require_no_arguments(arguments)
    return result


def _require_known_deliveries(context: _CaseContext, delivery_ids: list[str]) -> None:
    _require_allowed_ids(delivery_ids, frozenset(context.known_delivery_ids), "delivery")


def _get_video_segments(
    context: _CaseContext,
    delivery_ids: list[str],
    as_of: date,
) -> tuple[Any, ...]:
    _require_known_deliveries(context, delivery_ids)
    return context.agent_tools.get_video_segment_evidence(delivery_ids, as_of)


def _require_ad(context: _CaseContext, ad_id: str) -> Any:
    if ad_id not in context.allowed_ads:
        raise ToolExecutionError("The ad is not present in the bound case evidence.")
    for ad in context.bundle.client.ads + context.bundle.peers.ads:
        if ad.ad_id == ad_id:
            return ad
    raise ToolExecutionError("The ad metadata is unavailable in the bound evidence.")


def _extract_source_ids(value: Any) -> set[str]:
    serialized = to_json_value(value)
    result: set[str] = set()

    def visit(item: Any, key: str = "") -> None:
        if isinstance(item, dict):
            for child_key, child_value in item.items():
                if child_key == "source_ids" and isinstance(child_value, list):
                    result.update(source for source in child_value if isinstance(source, str))
                elif child_key in {
                    "report_id",
                    "delivery_id",
                    "limit_id",
                    "comparison_id",
                    "segment_report_id",
                    "source_id",
                    "ad_id",
                    "scope_id",
                    "case_id",
                    "campaign_id",
                    "arm_id",
                } and isinstance(child_value, str):
                    result.add(child_value)
                else:
                    visit(child_value, child_key)
        elif isinstance(item, list):
            for child in item:
                visit(child, key)

    visit(serialized)
    return result


def _safe_summary(value: Any) -> dict[str, Any]:
    if hasattr(value, "validation") and hasattr(value, "allocations"):
        return {
            "type": type(value).__name__,
            "allocation_count": len(value.allocations),
            "validation_valid": bool(value.validation.valid),
        }
    if isinstance(value, (tuple, list)):
        return {"type": type(value).__name__, "record_count": len(value)}
    if isinstance(value, dict):
        return {"type": "dict", "field_count": len(value)}
    return {"type": type(value).__name__}


def _decision_summary(plan: DecisionPlan | None) -> dict[str, Any] | None:
    if plan is None:
        return None
    return {
        "case_id": plan.case_id,
        "allocations": tuple(
            {
                "ad_id": allocation.ad_id,
                "scope_id": allocation.scope_id,
                "allocation_usd": str(allocation.allocation_usd),
                "projected_outcomes": (
                    str(allocation.projected_outcomes)
                    if allocation.projected_outcomes is not None
                    else None
                ),
                "source_ids": allocation.source_ids,
            }
            for allocation in plan.allocations
        ),
        "allocation_count": len(plan.allocations),
        "spent_usd": str(plan.budget_usd - plan.unallocated_budget_usd),
        "unallocated_budget_usd": str(plan.unallocated_budget_usd),
        "validation_valid": plan.validation.valid,
        "validation_violation_count": len(plan.validation.violations),
        "validation_violation_codes": tuple(
            violation.code for violation in plan.validation.violations
        ),
    }
