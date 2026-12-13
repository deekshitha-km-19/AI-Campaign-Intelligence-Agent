"""Independent deterministic verifier for proposed campaign plans."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class VerificationResult:
    """Outcome of running deterministic checks on a proposed campaign plan."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks_run: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "checks_run": list(self.checks_run),
        }


def collect_valid_source_ids(request: dict, evidence_bundle: dict) -> set[str]:
    """Collect every legitimate source_id visible on or before request['as_of']."""
    valid: set[str] = {request["case_id"]}
    for s in evidence_bundle["scopes"]["all"]:
        valid.add(s["scope_id"])
    for ad in evidence_bundle["campaign_ads"]:
        valid.add(ad["ad_id"])
    for dl in evidence_bundle["deliveries"]:
        valid.add(dl["delivery_id"])
    for drep in evidence_bundle["delivery_reports"].values():
        for oc in drep["outcome_reports"]:
            valid.add(oc["report_id"])
        for sr in drep["secondary_reports"]:
            valid.add(sr["report_id"])
        for vs in drep["video_segments"]:
            valid.add(vs["segment_report_id"])
    for lim in evidence_bundle["ad_limits"]["all_visible"]:
        valid.add(lim["limit_id"])
    for ab in evidence_bundle["ab_tests"]:
        valid.add(ab["comparison_id"])
        for arm_id in ab["arms"]:
            valid.add(arm_id)
    for peer in evidence_bundle["peer_records"]:
        valid.add(peer["ad"]["ad_id"])
        if peer.get("scope"):
            valid.add(peer["scope"]["scope_id"])
        valid.add(peer["delivery"]["delivery_id"])
        for oc in peer["outcome_reports"]:
            valid.add(oc["report_id"])
        for sr in peer["secondary_reports"]:
            valid.add(sr["report_id"])
        for vs in peer["video_segments"]:
            valid.add(vs["segment_report_id"])
    return valid


def verify_plan(
    plan: dict,
    request: dict,
    evidence_bundle: dict,
    candidates: list[dict],
    block_constraints: dict,
) -> VerificationResult:
    """Independently verify allocations, constraints, metric statuses, citations, and comparisons."""
    errors: list[str] = []
    warnings: list[str] = []
    checks_run: list[str] = []

    budget_usd = float(request["budget_usd"])
    allocations = plan.get("allocations_json") or []
    unallocated = plan.get("unallocated_budget_usd")

    # 1. Budget reconciliation
    checks_run.append("budget_reconciliation")
    if unallocated is None or float(unallocated) < 0:
        errors.append(f"Invalid unallocated_budget_usd: {unallocated}")
    alloc_total = 0.0
    for idx, item in enumerate(allocations):
        amt = item.get("allocation_usd")
        if amt is None or float(amt) <= 0:
            errors.append(f"Allocation[{idx}] has non-positive amount: {amt}")
        else:
            alloc_total += float(amt)
    if unallocated is not None and abs((alloc_total + float(unallocated)) - budget_usd) > 1e-6:
        errors.append(
            f"Budget mismatch: sum(allocations)={alloc_total} + unallocated={unallocated} != budget={budget_usd}"
        )

    brief = evidence_bundle.get("campaign_brief") or {}
    camp_cap = brief.get("total_budget_usd")
    if camp_cap is not None and alloc_total > float(camp_cap) + 1e-6:
        errors.append(f"Total allocation {alloc_total} exceeds campaign total_budget_usd {camp_cap}")

    # 2. Scope eligibility, scope caps, ad limits, secondary limits, and block rules
    checks_run.append("eligibility_caps_and_secondary_limits")
    scopes_by_id = {s["scope_id"]: s for s in evidence_bundle["scopes"]["all"]}
    cand_by_pair = {(c["scope_id"], c["ad_variant_id"]): c for c in candidates}
    active_limits = {
        (l["scope_id"], l["ad_id"]): l for l in evidence_bundle["ad_limits"]["active"]
    }
    scope_spend_totals: dict[str, float] = defaultdict(float)

    for idx, item in enumerate(allocations):
        ad_id = item.get("ad_variant_id")
        scope_obj = item.get("scope") or {}
        scope_id = scope_obj.get("scope_id")
        amt = float(item.get("allocation_usd") or 0.0)

        scope = scopes_by_id.get(scope_id)
        if scope is None:
            errors.append(f"Allocation[{idx}] references unknown or non-case scope_id={scope_id}")
            continue
        if scope["eligible"] != 1:
            errors.append(f"Allocation[{idx}] funds ineligible scope_id={scope_id}")

        scope_spend_totals[scope_id] += amt
        if scope["max_spend_usd"] is not None and scope_spend_totals[scope_id] > float(scope["max_spend_usd"]) + 1e-6:
            errors.append(
                f"Scope {scope_id} spend {scope_spend_totals[scope_id]} exceeds scope max_spend_usd {scope['max_spend_usd']}"
            )

        lim = active_limits.get((scope_id, ad_id))
        if lim is not None and lim["max_spend_usd"] is not None and amt > float(lim["max_spend_usd"]) + 1e-6:
            errors.append(
                f"Allocation[{idx}] ({ad_id}, {scope_id}) amount {amt} exceeds active ad_limit {lim['max_spend_usd']}"
            )

        cand = cand_by_pair.get((scope_id, ad_id))
        if cand is None:
            errors.append(f"Allocation[{idx}] ({ad_id}, {scope_id}) has no supporting delivery evidence as of {request['as_of']}")
            continue

        prim = cand["primary"]
        sec = cand["secondary"]
        if prim["status"] != "confirmed" or prim["value"] is None:
            errors.append(
                f"Allocation[{idx}] ({ad_id}, {scope_id}) primary metric status is '{prim['status']}' (must be confirmed)"
            )
        if sec["status"] != "confirmed" or sec["meets_limit"] is not True:
            errors.append(
                f"Allocation[{idx}] ({ad_id}, {scope_id}) fails or has non-confirmed secondary limit (status={sec['status']}, meets_limit={sec['meets_limit']})"
            )

        min_qo = block_constraints.get("min_confirmed_outcomes")
        if min_qo is not None and (cand.get("qualifying_outcomes") is None or cand["qualifying_outcomes"] < min_qo):
            errors.append(
                f"Allocation[{idx}] ({ad_id}, {scope_id}) qualifying_outcomes={cand.get('qualifying_outcomes')} below required {min_qo}"
            )

    # 3. Whole-block / exclusive-choice checks
    checks_run.append("block_and_exclusivity_constraints")
    if block_constraints.get("exclusive_choice") and len(allocations) > 1:
        errors.append("Exclusive choice constraint violated: more than 1 allocation returned")
    if block_constraints.get("whole_block_only"):
        block_prices = block_constraints.get("block_prices_by_scope_ad") or {}
        for idx, item in enumerate(allocations):
            pair = (item.get("scope", {}).get("scope_id"), item.get("ad_variant_id"))
            if pair in block_prices and abs(float(item["allocation_usd"]) - float(block_prices[pair])) > 1e-6:
                errors.append(
                    f"Partial allocation {item['allocation_usd']} not allowed for indivisible block price {block_prices[pair]}"
                )

    # 4. Metric status integrity
    checks_run.append("decision_metrics_status_integrity")
    for dm in plan.get("decision_metrics_json") or []:
        for key in ("primary", "secondary"):
            m = dm.get(key) or {}
            st = m.get("status")
            if st in ("pending", "unavailable") and m.get("value") is not None:
                errors.append(f"Metric {key} with status='{st}' must have value=None")
            if key == "secondary" and st in ("pending", "unavailable") and m.get("meets_limit") is not None:
                errors.append(f"Secondary metric with status='{st}' must have meets_limit=None")

    # 5. Evidence citation cutoff and existence check
    checks_run.append("evidence_citations_cutoff_check")
    valid_sources = collect_valid_source_ids(request, evidence_bundle)
    for ref in plan.get("evidence_refs_json") or []:
        sid = ref.get("source_id")
        if sid not in valid_sources:
            errors.append(f"Invalid or post-cutoff evidence source_id cited: '{sid}'")

    # 6. Comparisons schema & completeness check
    checks_run.append("comparisons_schema_check")
    valid_ab_ids = {t["comparison_id"] for t in evidence_bundle["ab_tests"]}
    analyzed_ab_ids: set[str] = set()
    for comp in plan.get("comparisons_json") or []:
        st = comp.get("status")
        if st == "analyzed":
            cid = comp.get("comparison_id")
            if cid not in valid_ab_ids:
                errors.append(f"Analyzed comparison_id '{cid}' not found by as_of={request['as_of']}")
            else:
                analyzed_ab_ids.add(cid)
        elif st == "proposed":
            if comp.get("comparison_id") is not None:
                errors.append("Proposed comparison must have comparison_id=None")
            if not comp.get("decision_rule"):
                warnings.append("Proposed comparison is missing decision_rule")
        else:
            errors.append(f"Invalid comparison status: {st}")

    for missing_cid in sorted(valid_ab_ids - analyzed_ab_ids):
        errors.append(
            f"Missing analyzed comparison_id '{missing_cid}' available as of {request['as_of']}"
        )

    return VerificationResult(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        checks_run=checks_run,
    )
