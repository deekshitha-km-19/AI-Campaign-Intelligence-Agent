"""Sensitivity stress tests, cohort bounds, and A/B test feasibility calculators."""

from __future__ import annotations

import math
from datetime import date, timedelta

from .metrics import check_secondary_limit


def stress_test_additional_failure(
    numerator: int,
    denominator: int,
    operator: str,
    limit_pct: float,
    additional_failures: int = 1,
    strict_boundary: bool = False,
) -> dict:
    """Stress-test a rate when additional failures occur within the same cohort denominator."""
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    new_num = numerator + additional_failures
    if new_num > denominator:
        raise ValueError("new numerator cannot exceed cohort denominator")
    new_rate = round(100.0 * float(new_num) / float(denominator), 2)
    passes = check_secondary_limit(
        new_rate, operator=operator, limit_pct=float(limit_pct), strict_boundary=strict_boundary
    )
    return {
        "original_numerator": numerator,
        "new_numerator": new_num,
        "denominator": denominator,
        "new_rate_pct": new_rate,
        "limit_pct": float(limit_pct),
        "operator": operator,
        "passes_limit": passes,
    }


def stress_test_verified_downgrade(
    numerator: int,
    denominator: int,
    operator: str,
    limit_pct: float,
    downgraded_count: int = 1,
    strict_boundary: bool = False,
) -> dict:
    """Stress-test a success-rate floor when verified items fail review at fixed cohort size."""
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    new_num = max(0, numerator - downgraded_count)
    new_rate = round(100.0 * float(new_num) / float(denominator), 2)
    passes = check_secondary_limit(
        new_rate, operator=operator, limit_pct=float(limit_pct), strict_boundary=strict_boundary
    )
    return {
        "original_numerator": numerator,
        "new_numerator": new_num,
        "denominator": denominator,
        "new_rate_pct": new_rate,
        "limit_pct": float(limit_pct),
        "operator": operator,
        "passes_limit": passes,
    }


def max_tolerable_failures(
    denominator: int,
    limit_pct: float,
    strict_boundary: bool = False,
) -> int:
    """Compute largest integer count k in a cohort of size denominator meeting <= limit_pct."""
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    raw = (float(limit_pct) / 100.0) * float(denominator)
    k = math.floor(raw + 1e-12)
    if strict_boundary and math.isclose(100.0 * k / denominator, float(limit_pct), rel_tol=0, abs_tol=1e-9):
        k = max(0, k - 1)
    return k


def reversed_outcome_impact(
    unit_value_usd: float,
    incentive_cost_usd: float = 0.0,
    reversed_count: int = 1,
) -> float:
    """Return USD net value lost if reversed_count credited outcomes are reversed."""
    return round(float(reversed_count) * (float(unit_value_usd) - float(incentive_cost_usd)), 2)


def evaluate_test_feasibility(
    available_for_test_usd: float,
    per_arm_cost_usd: float | None = None,
    setup_fee_usd: float = 0.0,
    num_arms: int = 2,
    min_recipients_per_arm: int | None = None,
    available_per_arm: int | None = None,
    daily_capacity_per_arm: int | None = None,
    review_days: int | None = None,
    start_date_iso: str | None = None,
    deadline_date_iso: str | None = None,
) -> dict:
    """Check test budget fit, shortfall, sample capacity, and reporting deadline fit."""
    estimated_cost: float | None = None
    fits_budget: bool | None = None
    shortfall_usd: float | None = None
    per_arm_affordable: float | None = None

    if per_arm_cost_usd is not None:
        estimated_cost = round(float(num_arms) * float(per_arm_cost_usd) + float(setup_fee_usd), 2)
        fits_budget = float(available_for_test_usd) >= estimated_cost
        shortfall_usd = round(max(0.0, estimated_cost - float(available_for_test_usd)), 2)
        per_arm_affordable = round(
            max(0.0, (float(available_for_test_usd) - float(setup_fee_usd)) / float(num_arms)),
            2,
        )

    fits_capacity: bool | None = None
    if min_recipients_per_arm is not None and available_per_arm is not None:
        fits_capacity = available_per_arm >= min_recipients_per_arm

    delivery_days: int | None = None
    total_days: int | None = None
    expected_report_date: str | None = None
    fits_deadline: bool | None = None

    if min_recipients_per_arm is not None and daily_capacity_per_arm and daily_capacity_per_arm > 0:
        delivery_days = math.ceil(float(min_recipients_per_arm) / float(daily_capacity_per_arm))
        if review_days is not None:
            total_days = delivery_days + int(review_days)
            if start_date_iso:
                start_d = date.fromisoformat(start_date_iso)
                rep_d = start_d + timedelta(days=total_days)
                expected_report_date = rep_d.isoformat()
                if deadline_date_iso:
                    fits_deadline = rep_d <= date.fromisoformat(deadline_date_iso)

    return {
        "estimated_cost_usd": estimated_cost,
        "available_for_test_usd": round(float(available_for_test_usd), 2),
        "fits_budget": fits_budget,
        "shortfall_usd": shortfall_usd,
        "per_arm_affordable_usd": per_arm_affordable,
        "fits_capacity": fits_capacity,
        "delivery_days": delivery_days,
        "total_days": total_days,
        "expected_report_date": expected_report_date,
        "fits_deadline": fits_deadline,
    }
