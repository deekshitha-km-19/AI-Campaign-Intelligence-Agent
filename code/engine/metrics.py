"""Deterministic primary and secondary metric calculations for campaign deliveries."""

from __future__ import annotations

from tools.performance import (
    get_outcome_reports,
    get_secondary_reports,
    group_deliveries_by_scope_ad,
)


def compute_cost_per_outcome(
    spend_usd: float | None,
    outcomes: int | None,
    status: str = "confirmed",
) -> dict:
    """Compute cost per qualifying outcome without treating missing or zero as valid."""
    if status != "confirmed" or spend_usd is None or outcomes is None:
        return {
            "name": "cost_per_outcome",
            "value": None,
            "unit": "USD",
            "status": status if status in ("pending", "unavailable") else "unavailable",
        }
    if outcomes <= 0:
        return {
            "name": "cost_per_outcome",
            "value": None,
            "unit": "USD",
            "status": "unavailable",
        }
    return {
        "name": "cost_per_outcome",
        "value": round(float(spend_usd) / float(outcomes), 2),
        "unit": "USD",
        "status": "confirmed",
    }


def compute_max_confirmed_outcomes(
    outcomes: int | None,
    status: str = "confirmed",
) -> dict:
    """Build primary metric dictionary for max_confirmed_outcomes objective."""
    if status != "confirmed" or outcomes is None:
        return {
            "name": "max_confirmed_outcomes",
            "value": None,
            "unit": "count",
            "status": status if status in ("pending", "unavailable") else "unavailable",
        }
    return {
        "name": "max_confirmed_outcomes",
        "value": int(outcomes),
        "unit": "count",
        "status": "confirmed",
    }


def compute_net_value(
    spend_usd: float | None,
    outcomes: int | None,
    unit_value_usd: float | None,
    incentive_cost_usd: float = 0.0,
    status: str = "confirmed",
) -> dict:
    """Compute observed net value: outcomes * (unit_value - incentive) - spend."""
    if (
        status != "confirmed"
        or spend_usd is None
        or outcomes is None
        or unit_value_usd is None
    ):
        return {
            "name": "net_value",
            "value": None,
            "unit": "USD",
            "status": status if status in ("pending", "unavailable") else "unavailable",
        }
    net = float(outcomes) * (float(unit_value_usd) - float(incentive_cost_usd)) - float(spend_usd)
    return {
        "name": "net_value",
        "value": round(net, 2),
        "unit": "USD",
        "status": "confirmed",
    }


def check_secondary_limit(
    value_pct: float | None,
    operator: str,
    limit_pct: float,
    strict_boundary: bool = False,
) -> bool | None:
    """Check whether a percentage metric satisfies <= or >= (with optional strict boundary)."""
    if value_pct is None:
        return None
    if operator == "<=":
        return value_pct < limit_pct if strict_boundary else value_pct <= limit_pct
    if operator == ">=":
        return value_pct > limit_pct if strict_boundary else value_pct >= limit_pct
    raise ValueError(f"Unsupported secondary operator: {operator}")


def compute_secondary_metric(
    metric_name: str,
    numerator: int | None,
    denominator: int | None,
    operator: str,
    limit_pct: float,
    status: str | None = None,
    strict_boundary: bool = False,
) -> dict:
    """Compute percentage secondary metric and check against limit without treating None as 0."""
    if status in ("pending", "unavailable") and numerator is None:
        resolved_status = status
    elif numerator is None or denominator is None or denominator <= 0:
        resolved_status = "pending" if status == "pending" else "unavailable"
    else:
        resolved_status = "confirmed"

    if resolved_status != "confirmed":
        return {
            "name": metric_name,
            "value": None,
            "unit": "percent",
            "numerator": numerator,
            "denominator": denominator,
            "status": resolved_status,
            "operator": operator,
            "limit": float(limit_pct),
            "meets_limit": None,
        }

    pct = round(100.0 * float(numerator) / float(denominator), 2)
    meets = check_secondary_limit(
        pct, operator=operator, limit_pct=float(limit_pct), strict_boundary=strict_boundary
    )
    return {
        "name": metric_name,
        "value": pct,
        "unit": "percent",
        "numerator": int(numerator),
        "denominator": int(denominator),
        "status": "confirmed",
        "operator": operator,
        "limit": float(limit_pct),
        "meets_limit": meets,
    }


def compute_primary_metric(
    objective: str,
    spend_usd: float | None,
    outcomes: int | None,
    status: str = "confirmed",
    unit_value_usd: float | None = None,
    incentive_cost_usd: float = 0.0,
) -> dict:
    """Dispatch primary metric computation by request objective."""
    if objective == "cost_per_outcome":
        return compute_cost_per_outcome(spend_usd=spend_usd, outcomes=outcomes, status=status)
    if objective == "max_confirmed_outcomes":
        return compute_max_confirmed_outcomes(outcomes=outcomes, status=status)
    if objective == "net_value":
        return compute_net_value(
            spend_usd=spend_usd,
            outcomes=outcomes,
            unit_value_usd=unit_value_usd,
            incentive_cost_usd=incentive_cost_usd,
            status=status,
        )
    raise ValueError(f"Unsupported objective: {objective}")


def aggregate_deliveries_metrics(
    deliveries: list[dict],
    success_event: str,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    objective: str,
    as_of: str,
    unit_value_usd: float | None = None,
    incentive_cost_usd: float = 0.0,
    strict_boundary: bool = False,
    delivery_reports_map: dict[str, dict] | None = None,
) -> dict:
    """Aggregate spend, qualifying outcomes, and secondary counts across one or more deliveries."""
    if not deliveries:
        return {
            "delivery_ids": [],
            "spend_usd": None,
            "qualifying_outcomes": None,
            "primary": compute_primary_metric(objective, None, None, status="unavailable"),
            "secondary": compute_secondary_metric(
                secondary_metric, None, None, secondary_operator, secondary_limit_pct, status="unavailable"
            ),
            "source_ids": [],
        }

    total_spend = 0.0
    total_outcomes = 0
    outcome_status = "confirmed"
    sec_num = 0
    sec_den = 0
    sec_status = "confirmed"
    source_ids: list[str] = []
    delivery_ids: list[str] = []

    for dl in deliveries:
        did = dl["delivery_id"]
        delivery_ids.append(did)
        source_ids.append(did)
        total_spend += float(dl["spend_usd"])

        if delivery_reports_map and did in delivery_reports_map:
            oc_rows = delivery_reports_map[did]["outcome_reports"]
            sr_rows = delivery_reports_map[did]["secondary_reports"]
        else:
            oc_rows = get_outcome_reports(did, as_of=as_of)
            sr_rows = get_secondary_reports(did, as_of=as_of)

        oc_match = next(
            (r for r in oc_rows if r["stage"] == "outcome" and r["event"] == success_event),
            None,
        )
        if oc_match is None:
            outcome_status = "unavailable"
        else:
            source_ids.append(oc_match["report_id"])
            if oc_match["count"] is None:
                outcome_status = "pending" if oc_match.get("settles_on") else "unavailable"
            else:
                total_outcomes += int(oc_match["count"])

        sr_match = next((r for r in sr_rows if r["metric"] == secondary_metric), None)
        if sr_match is None:
            sec_status = "unavailable"
        else:
            source_ids.append(sr_match["report_id"])
            if sr_match["numerator"] is None or sr_match["denominator"] is None:
                if sec_status != "unavailable":
                    sec_status = "pending" if sr_match.get("settles_on") else "unavailable"
            else:
                sec_num += int(sr_match["numerator"])
                sec_den += int(sr_match["denominator"])

    resolved_outcomes = total_outcomes if outcome_status == "confirmed" else None
    resolved_sec_num = sec_num if sec_status == "confirmed" else None
    resolved_sec_den = sec_den if sec_status == "confirmed" else None

    primary = compute_primary_metric(
        objective=objective,
        spend_usd=round(total_spend, 2),
        outcomes=resolved_outcomes,
        status=outcome_status,
        unit_value_usd=unit_value_usd,
        incentive_cost_usd=incentive_cost_usd,
    )
    secondary = compute_secondary_metric(
        metric_name=secondary_metric,
        numerator=resolved_sec_num,
        denominator=resolved_sec_den,
        operator=secondary_operator,
        limit_pct=secondary_limit_pct,
        status=sec_status,
        strict_boundary=strict_boundary,
    )

    return {
        "delivery_ids": delivery_ids,
        "spend_usd": round(total_spend, 2),
        "qualifying_outcomes": resolved_outcomes,
        "primary": primary,
        "secondary": secondary,
        "source_ids": source_ids,
    }


def evaluate_case_candidates(
    request: dict,
    evidence_bundle: dict,
    unit_values_by_ad: dict[str, float] | None = None,
    strict_boundary: bool = False,
) -> list[dict]:
    """Evaluate every (scope_id, ad_id) delivery pair in a case bundle."""
    as_of = request["as_of"]
    objective = request["objective"]
    success_event = request["success_event"]
    secondary_metric = request["secondary_metric"]
    secondary_operator = request["secondary_operator"]
    secondary_limit_pct = float(request["secondary_limit_pct"])
    incentive_cost = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") else 0.0
    default_unit_val = (
        float(request["outcome_value_usd"]) if request.get("outcome_value_usd") else None
    )

    scopes_by_id = {s["scope_id"]: s for s in evidence_bundle["scopes"]["all"]}
    active_limits_map = {
        (lim["scope_id"], lim["ad_id"]): lim
        for lim in evidence_bundle["ad_limits"]["active"]
    }
    grouped = group_deliveries_by_scope_ad(evidence_bundle["deliveries"])

    candidates: list[dict] = []
    for (scope_id, ad_id), dls in sorted(grouped.items()):
        scope = scopes_by_id.get(scope_id)
        if scope is None:
            continue
        unit_val = (
            unit_values_by_ad[ad_id]
            if unit_values_by_ad and ad_id in unit_values_by_ad
            else default_unit_val
        )
        metrics = aggregate_deliveries_metrics(
            deliveries=dls,
            success_event=success_event,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            objective=objective,
            as_of=as_of,
            unit_value_usd=unit_val,
            incentive_cost_usd=incentive_cost,
            strict_boundary=strict_boundary,
            delivery_reports_map=evidence_bundle.get("delivery_reports"),
        )
        active_limit = active_limits_map.get((scope_id, ad_id))
        candidates.append(
            {
                "ad_variant_id": ad_id,
                "scope_id": scope_id,
                "scope": scope,
                "eligible_scope": scope["eligible"] == 1,
                "scope_max_spend_usd": scope["max_spend_usd"],
                "ad_limit": active_limit,
                "ad_max_spend_usd": active_limit["max_spend_usd"] if active_limit else None,
                "unit_value_usd": unit_val,
                "incentive_cost_usd": incentive_cost,
                **metrics,
            }
        )
    return candidates
