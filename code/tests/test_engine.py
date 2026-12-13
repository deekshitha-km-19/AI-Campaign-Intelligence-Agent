"""Comprehensive pytest suite for Step 3B deterministic math and constraint engine."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from engine import (  # noqa: E402
    allocate_budget,
    compute_cost_per_outcome,
    compute_max_confirmed_outcomes,
    compute_net_value,
    compute_secondary_metric,
    evaluate_case_candidates,
    evaluate_test_feasibility,
    extract_block_constraints,
    extract_signed_unit_contributions,
    extract_test_spec,
    max_tolerable_failures,
    project_block_net_value,
    project_block_outcomes,
    reversed_outcome_impact,
    stress_test_additional_failure,
    stress_test_verified_downgrade,
)
from tools import (  # noqa: E402
    DatasetPaths,
    get_case_evidence_bundle,
    get_request_by_case_id,
    load_requests,
)


def _load_sample_outputs() -> dict[str, dict]:
    path = DatasetPaths().csv_path("sample_output.csv")
    with path.open("r", encoding="utf-8", newline="") as fh:
        return {row["case_id"]: row for row in csv.DictReader(fh)}


def test_primary_and_secondary_metric_edge_cases() -> None:
    # Pending and missing values never collapse to 0
    assert compute_cost_per_outcome(50.0, None, status="pending") == {
        "name": "cost_per_outcome",
        "value": None,
        "unit": "USD",
        "status": "pending",
    }
    assert compute_cost_per_outcome(50.0, 0, status="confirmed")["status"] == "unavailable"
    assert compute_max_confirmed_outcomes(None, status="pending")["value"] is None
    assert compute_max_confirmed_outcomes(0, status="confirmed")["value"] == 0

    # Net value with incentive deduction
    nv = compute_net_value(spend_usd=71.0, outcomes=19, unit_value_usd=42.0, incentive_cost_usd=2.0)
    assert nv["value"] == 689.0

    # Secondary <= and >= and strict boundary
    s_pass = compute_secondary_metric("rate", 1, 20, "<=", 5.0)
    assert s_pass["value"] == 5.0 and s_pass["meets_limit"] is True

    s_strict_fail = compute_secondary_metric("rate", 47, 50, ">=", 94.0, strict_boundary=True)
    assert s_strict_fail["value"] == 94.0 and s_strict_fail["meets_limit"] is False

    s_pending = compute_secondary_metric("rate", None, 25, "<=", 10.0, status="pending")
    assert s_pending["value"] is None and s_pending["meets_limit"] is None and s_pending["status"] == "pending"

    s_zero = compute_secondary_metric("rate", 0, 25, "<=", 10.0, status="confirmed")
    assert s_zero["value"] == 0.0 and s_zero["meets_limit"] is True


def test_multi_delivery_pooling_confirmed_and_pending() -> None:
    # case_412 has 2 deliveries on (scope_135, ad_146)
    req_412 = get_request_by_case_id("case_412")
    assert req_412 is not None
    b_412 = get_case_evidence_bundle("case_412", req_412["campaign_id"], req_412["as_of"])
    cands_412 = evaluate_case_candidates(req_412, b_412)
    pair_412 = next(c for c in cands_412 if c["scope_id"] == "scope_135" and c["ad_variant_id"] == "ad_146")
    assert len(pair_412["delivery_ids"]) == 2
    assert pair_412["spend_usd"] == 880.16
    assert pair_412["qualifying_outcomes"] == 192
    assert pair_412["primary"]["value"] == 4.58
    assert pair_412["secondary"]["numerator"] == 64
    assert pair_412["secondary"]["denominator"] == 720
    assert pair_412["secondary"]["value"] == 8.89

    # case_58 has 2 deliveries on (scope_241, ad_184) where outcomes are NULL/pending (with settles_on)
    req_58 = get_request_by_case_id("case_58")
    assert req_58 is not None
    b_58 = get_case_evidence_bundle("case_58", req_58["campaign_id"], req_58["as_of"])
    cands_58 = evaluate_case_candidates(req_58, b_58)
    pair_58 = next(c for c in cands_58 if c["scope_id"] == "scope_241" and c["ad_variant_id"] == "ad_184")
    assert pair_58["qualifying_outcomes"] is None
    assert pair_58["primary"]["status"] == "pending"


def test_all_37_sample_allocations_and_budget_reconciliation() -> None:
    sample_reqs = load_requests("sample_marketing_requests.csv")
    sample_outs = _load_sample_outputs()
    assert len(sample_reqs) == 37

    for req in sample_reqs:
        cid = req["case_id"]
        bundle = get_case_evidence_bundle(cid, req["campaign_id"], req["as_of"])
        blocks = extract_block_constraints(req, bundle["ad_limits"]["active"])
        contribs = extract_signed_unit_contributions(req, bundle["ad_limits"]["active"])
        candidates = evaluate_case_candidates(
            req,
            bundle,
            unit_values_by_ad=contribs,
            strict_boundary=blocks["strict_boundary"],
        )
        plan = allocate_budget(
            candidates=candidates,
            budget_usd=float(req["budget_usd"]),
            objective=req["objective"],
            campaign_testing_allowance_usd=bundle["campaign_brief"]["testing_allowance_usd"],
            campaign_total_budget_usd=bundle["campaign_brief"]["total_budget_usd"],
            whole_block_only=blocks["whole_block_only"],
            exclusive_choice=blocks["exclusive_choice"],
            require_positive_net_value=blocks["require_positive_net_value"],
            block_prices_by_scope_ad=blocks["block_prices_by_scope_ad"],
            min_confirmed_outcomes=blocks["min_confirmed_outcomes"],
        )

        got_map = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
            for a in plan["allocations"]
        }
        exp_map = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
            for a in json.loads(sample_outs[cid]["allocations_json"])
        }
        exp_unalloc = float(sample_outs[cid]["unallocated_budget_usd"])
        assert got_map == exp_map, f"Allocation mismatch on {cid}"
        assert float(plan["unallocated_budget_usd"]) == exp_unalloc, f"Unallocated mismatch on {cid}"
        assert round(plan["total_allocated_usd"] + plan["unallocated_budget_usd"], 2) == float(
            req["budget_usd"]
        )


def test_signed_contributions_and_whole_block_constraints() -> None:
    # case_36: signed contribution effective 2026-12-15 <= as_of 2026-12-16
    req_36 = get_request_by_case_id("case_36")
    assert req_36 is not None
    b_36 = get_case_evidence_bundle("case_36", req_36["campaign_id"], req_36["as_of"])
    contribs_36 = extract_signed_unit_contributions(req_36, b_36["ad_limits"]["active"])
    assert contribs_36 == {"ad_09": 22.0, "ad_11": 25.0}

    # Effective-date guard: future effective date must NOT be extracted
    future_req = dict(req_36, as_of="2026-12-14")
    assert extract_signed_unit_contributions(future_req, []) == {}

    # case_54: whole-block max_confirmed_outcomes projection
    req_54 = get_request_by_case_id("case_54")
    assert req_54 is not None
    b_54 = get_case_evidence_bundle("case_54", req_54["campaign_id"], req_54["as_of"])
    blocks_54 = extract_block_constraints(req_54, b_54["ad_limits"]["active"])
    assert blocks_54["whole_block_only"] is True
    assert blocks_54["exclusive_choice"] is True
    assert blocks_54["block_prices_by_scope_ad"][("scope_336", "ad_41")] == 150.0
    assert blocks_54["block_prices_by_scope_ad"][("scope_336", "ad_42")] == 71.0
    assert project_block_outcomes(150.0, 64.0, 15) == 35

    # case_59: net_value with incentive_cost_usd=0.55 and per-ad limits
    req_59 = get_request_by_case_id("case_59")
    assert req_59 is not None
    b_59 = get_case_evidence_bundle("case_59", req_59["campaign_id"], req_59["as_of"])
    contribs_59 = extract_signed_unit_contributions(req_59, b_59["ad_limits"]["active"])
    assert contribs_59["ad_101"] == 9.20
    assert contribs_59["ad_102"] == 6.30
    proj_nv = project_block_net_value(20, 9.20, 135.0, incentive_cost_usd=0.55)
    assert proj_nv == round(20 * (9.20 - 0.55) - 135.0, 2)


def test_sensitivity_stress_tests() -> None:
    # case_03: Chicago ad_06 has 24 reviewed gifts, <= 6% limit -> max 1 late order (4.17%)
    assert max_tolerable_failures(denominator=24, limit_pct=6.0) == 1
    assert max_tolerable_failures(denominator=50, limit_pct=4.0, strict_boundary=True) == 1

    # case_28: 1 of 21 (4.76%), adding 1 substitution -> 2 of 21 = 9.52% > 9% limit
    st = stress_test_additional_failure(1, 21, "<=", 9.0, additional_failures=1)
    assert st["new_rate_pct"] == 9.52
    assert st["passes_limit"] is False

    # case_25: >= 94% floor, 47/50 passes (94.0%), 1 fewer verified -> 46/50 = 92.0% (fails)
    dg = stress_test_verified_downgrade(47, 50, ">=", 94.0, downgraded_count=1)
    assert dg["new_rate_pct"] == 92.0
    assert dg["passes_limit"] is False
    dg_exact = stress_test_verified_downgrade(48, 50, ">=", 94.0, downgraded_count=1, strict_boundary=True)
    assert dg_exact["new_rate_pct"] == 94.0
    assert dg_exact["passes_limit"] is False

    # case_27: reversed order impact
    assert reversed_outcome_impact(unit_value_usd=42.0, reversed_count=1) == 42.0


def test_test_budget_capacity_and_deadline_feasibility() -> None:
    # case_50: $22 per arm + $6 setup = $50; 15 min <= 34 avail; 18/day -> 1 delivery day + 2 review = 3 days
    req_50 = get_request_by_case_id("case_50")
    assert req_50 is not None
    b_50 = get_case_evidence_bundle("case_50", req_50["campaign_id"], req_50["as_of"])
    spec_50 = extract_test_spec(req_50, b_50["ad_limits"]["active"])
    assert spec_50["estimated_cost_usd"] == 50.0
    assert spec_50["min_recipients_per_arm"] == 15
    assert spec_50["available_per_arm"] == 34
    assert spec_50["daily_capacity_per_arm"] == 18
    assert spec_50["review_days"] == 2

    feas_50 = evaluate_test_feasibility(
        available_for_test_usd=51.0,
        per_arm_cost_usd=spec_50["per_arm_cost_usd"],
        setup_fee_usd=spec_50["setup_fee_usd"],
        min_recipients_per_arm=spec_50["min_recipients_per_arm"],
        available_per_arm=spec_50["available_per_arm"],
        daily_capacity_per_arm=spec_50["daily_capacity_per_arm"],
        review_days=spec_50["review_days"],
        start_date_iso="2026-01-28",
        deadline_date_iso="2026-01-31",
    )
    assert feas_50["fits_budget"] is True
    assert feas_50["fits_capacity"] is True
    assert feas_50["expected_report_date"] == "2026-01-31"
    assert feas_50["fits_deadline"] is True

    # case_637 shortfall check: $25/arm -> $50 needed, $30 remaining -> $20 shortfall, $15/arm affordable
    req_637 = get_request_by_case_id("case_637", csv_name="sample_marketing_requests.csv")
    assert req_637 is not None
    b_637 = get_case_evidence_bundle("case_637", req_637["campaign_id"], req_637["as_of"])
    spec_637 = extract_test_spec(req_637, b_637["ad_limits"]["active"])
    assert spec_637["per_arm_cost_usd"] == 25.0
    assert spec_637["estimated_cost_usd"] == 50.0

    feas_637 = evaluate_test_feasibility(
        available_for_test_usd=30.0,
        per_arm_cost_usd=spec_637["per_arm_cost_usd"],
        setup_fee_usd=spec_637["setup_fee_usd"],
    )
    assert feas_637["estimated_cost_usd"] == 50.0
    assert feas_637["available_for_test_usd"] == 30.0
    assert feas_637["fits_budget"] is False
    assert feas_637["shortfall_usd"] == 20.0
    assert feas_637["per_arm_affordable_usd"] == 15.0

    # Additional per-arm phrasing variations & non-matching contribution text
    assert extract_test_spec({"question": "Reserve an experiment at $25 of media for each arm."}, [])["per_arm_cost_usd"] == 25.0
    assert extract_test_spec({"question": "The agreed media floor is $40 per arm."}, [])["per_arm_cost_usd"] == 40.0
    assert extract_test_spec({"question": "Test cost is $30/arm with a setup fee of $10."}, [])["estimated_cost_usd"] == 70.0
    assert extract_test_spec({"question": "Budget is $15 per-arm floor."}, [])["per_arm_cost_usd"] == 15.0
    assert extract_test_spec({"question": "Contribution is $10 per qualifying order for ad_01."}, [])["per_arm_cost_usd"] is None
