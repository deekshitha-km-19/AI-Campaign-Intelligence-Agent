"""Budget allocation, cap reconciliation, and whole-block / fractional-block constraints."""

from __future__ import annotations

import math


def project_block_outcomes(
    block_price_usd: float,
    historical_spend_usd: float | None,
    historical_outcomes: int | None,
) -> int | None:
    """Project whole qualifying outcomes: floor(block_price / hist_spend * hist_outcomes)."""
    if (
        historical_spend_usd is None
        or historical_spend_usd <= 0
        or historical_outcomes is None
    ):
        return None
    return math.floor((float(block_price_usd) / float(historical_spend_usd)) * float(historical_outcomes))


def project_block_net_value(
    projected_outcomes: int | None,
    unit_value_usd: float | None,
    block_price_usd: float,
    incentive_cost_usd: float = 0.0,
) -> float | None:
    """Compute projected net value for a block reservation."""
    if projected_outcomes is None or unit_value_usd is None:
        return None
    net = float(projected_outcomes) * (float(unit_value_usd) - float(incentive_cost_usd)) - float(block_price_usd)
    return round(net, 2)


def _candidate_rank_key(candidate: dict, objective: str) -> tuple:
    """Deterministic ranking key aligned with objective (smaller tuple = better)."""
    prim_val = candidate["primary"]["value"]
    spend = float(candidate.get("spend_usd") or 0.0)
    if objective == "cost_per_outcome":
        return (float(prim_val), candidate["scope_id"], candidate["ad_variant_id"])
    if objective == "net_value":
        # Prefer higher net value per historical spend dollar, then higher net value.
        nv_per_dollar = float(prim_val) / spend if spend > 0 else float(prim_val)
        return (-nv_per_dollar, -float(prim_val), candidate["scope_id"], candidate["ad_variant_id"])
    if objective == "max_confirmed_outcomes":
        return (-float(prim_val), candidate["scope_id"], candidate["ad_variant_id"])
    raise ValueError(f"Unsupported objective: {objective}")


def is_candidate_fundable(
    candidate: dict,
    min_confirmed_outcomes: int | None = None,
) -> bool:
    """Check eligibility, confirmed primary metric, and confirmed secondary limit pass."""
    if not candidate.get("eligible_scope"):
        return False
    prim = candidate.get("primary") or {}
    sec = candidate.get("secondary") or {}
    if prim.get("status") != "confirmed" or prim.get("value") is None:
        return False
    if sec.get("status") != "confirmed" or sec.get("meets_limit") is not True:
        return False
    if min_confirmed_outcomes is not None:
        qo = candidate.get("qualifying_outcomes")
        if qo is None or qo < min_confirmed_outcomes:
            return False
    return True


def _effective_room(
    candidate: dict,
    remaining_budget: float,
    remaining_scope_cap: dict[str, float | None],
) -> float:
    """Return max additional USD allocatable to candidate given budget, scope cap, and ad limit."""
    caps = [remaining_budget]
    s_cap = remaining_scope_cap.get(candidate["scope_id"])
    if s_cap is not None:
        caps.append(max(0.0, float(s_cap)))
    ad_cap = candidate.get("ad_max_spend_usd")
    if ad_cap is not None:
        caps.append(max(0.0, float(ad_cap)))
    return max(0.0, round(min(caps), 2))


def allocate_budget(
    candidates: list[dict],
    budget_usd: float,
    objective: str,
    campaign_testing_allowance_usd: float | None = None,
    campaign_total_budget_usd: float | None = None,
    whole_block_only: bool = False,
    exclusive_choice: bool = False,
    require_positive_net_value: bool = False,
    block_prices_by_scope_ad: dict[tuple[str, str], float] | None = None,
    min_confirmed_outcomes: int | None = None,
) -> dict:
    """Allocate budget across eligible passing candidates while enforcing all caps."""
    effective_budget = float(budget_usd)
    if campaign_total_budget_usd is not None:
        effective_budget = min(effective_budget, float(campaign_total_budget_usd))

    fundable = [
        c
        for c in candidates
        if is_candidate_fundable(c, min_confirmed_outcomes=min_confirmed_outcomes)
    ]

    if whole_block_only:
        return _allocate_whole_blocks(
            fundable=fundable,
            budget_usd=effective_budget,
            request_budget_usd=float(budget_usd),
            objective=objective,
            exclusive_choice=exclusive_choice,
            require_positive_net_value=require_positive_net_value,
            block_prices_by_scope_ad=block_prices_by_scope_ad or {},
        )

    ranked = sorted(fundable, key=lambda c: _candidate_rank_key(c, objective))
    remaining_budget = effective_budget
    remaining_scope_cap: dict[str, float | None] = {}
    for c in candidates:
        sid = c["scope_id"]
        if sid not in remaining_scope_cap:
            remaining_scope_cap[sid] = (
                float(c["scope_max_spend_usd"])
                if c["scope_max_spend_usd"] is not None
                else None
            )

    allocations: list[dict] = []
    allocated_pairs: set[tuple[str, str]] = set()
    for c in ranked:
        if remaining_budget <= 0:
            break
        pair = (c["scope_id"], c["ad_variant_id"])
        if pair in allocated_pairs:
            continue
        room = _effective_room(c, remaining_budget, remaining_scope_cap)
        if room <= 0:
            continue

        amount = int(room) if float(room).is_integer() else round(room, 2)
        allocations.append(
            {
                "ad_variant_id": c["ad_variant_id"],
                "scope": {"scope_id": c["scope_id"]},
                "allocation_usd": amount,
            }
        )
        allocated_pairs.add(pair)
        remaining_budget = round(remaining_budget - amount, 2)
        if remaining_scope_cap[c["scope_id"]] is not None:
            remaining_scope_cap[c["scope_id"]] = round(
                float(remaining_scope_cap[c["scope_id"]]) - amount, 2
            )

    total_allocated = round(sum(a["allocation_usd"] for a in allocations), 2)
    unallocated = round(float(budget_usd) - total_allocated, 2)
    unallocated_val: int | float = int(unallocated) if unallocated.is_integer() else unallocated

    return {
        "allocations": allocations,
        "total_allocated_usd": total_allocated,
        "unallocated_budget_usd": unallocated_val,
        "testing_allowance_usd": campaign_testing_allowance_usd,
    }


def _allocate_whole_blocks(
    fundable: list[dict],
    budget_usd: float,
    request_budget_usd: float,
    objective: str,
    exclusive_choice: bool,
    require_positive_net_value: bool,
    block_prices_by_scope_ad: dict[tuple[str, str], float],
) -> dict:
    """Allocate indivisible whole-block reservations using projected whole outcomes/net value."""
    scored: list[tuple[tuple, dict, float]] = []
    for c in fundable:
        pair = (c["scope_id"], c["ad_variant_id"])
        block_price = block_prices_by_scope_ad.get(pair)
        if block_price is None:
            ad_cap = c.get("ad_max_spend_usd")
            s_cap = c.get("scope_max_spend_usd")
            caps = [x for x in (ad_cap, s_cap, budget_usd) if x is not None]
            block_price = float(min(caps)) if caps else budget_usd

        if block_price <= 0 or block_price > budget_usd:
            continue
        if c.get("scope_max_spend_usd") is not None and block_price > float(c["scope_max_spend_usd"]):
            continue
        if c.get("ad_max_spend_usd") is not None and block_price > float(c["ad_max_spend_usd"]):
            continue

        proj_out = project_block_outcomes(
            block_price_usd=block_price,
            historical_spend_usd=c.get("spend_usd"),
            historical_outcomes=c.get("qualifying_outcomes"),
        )
        if proj_out is None:
            continue

        if objective == "net_value":
            proj_nv = project_block_net_value(
                projected_outcomes=proj_out,
                unit_value_usd=c.get("unit_value_usd"),
                block_price_usd=block_price,
                incentive_cost_usd=float(c.get("incentive_cost_usd") or 0.0),
            )
            if proj_nv is None:
                continue
            if require_positive_net_value and proj_nv <= 0:
                continue
            rank = (-proj_nv, -proj_out, c["scope_id"], c["ad_variant_id"])
        elif objective == "max_confirmed_outcomes":
            rank = (-proj_out, block_price, c["scope_id"], c["ad_variant_id"])
        else:
            cpo = block_price / proj_out if proj_out > 0 else float("inf")
            rank = (cpo, c["scope_id"], c["ad_variant_id"])

        scored.append((rank, c, block_price))

    scored.sort(key=lambda item: item[0])
    allocations: list[dict] = []
    remaining = budget_usd
    for _, c, block_price in scored:
        if block_price > remaining:
            continue
        amount = int(block_price) if float(block_price).is_integer() else round(block_price, 2)
        allocations.append(
            {
                "ad_variant_id": c["ad_variant_id"],
                "scope": {"scope_id": c["scope_id"]},
                "allocation_usd": amount,
            }
        )
        remaining = round(remaining - amount, 2)
        if exclusive_choice:
            break

    total_allocated = round(sum(a["allocation_usd"] for a in allocations), 2)
    unallocated = round(request_budget_usd - total_allocated, 2)
    unallocated_val: int | float = int(unallocated) if unallocated.is_integer() else unallocated
    return {
        "allocations": allocations,
        "total_allocated_usd": total_allocated,
        "unallocated_budget_usd": unallocated_val,
    }
