"""Deterministic parsers for signed contributions, block constraints, and test specs."""

from __future__ import annotations

import re

_PUBLISHED_EFFECTIVE_RE = re.compile(
    r"published and effective on\s+(\d{4}-\d{2}-\d{2})", re.IGNORECASE
)
_PER_AD_VALUE_RE = re.compile(
    r"\$(\d+(?:\.\d+)?)\s*(?:per\s+qualifying\s+(?:unit|order)\s+)?for\s+(ad_\d+)",
    re.IGNORECASE,
)
_LIMIT_CONTRIB_RE = re.compile(
    r"Contribution is \$(\d+(?:\.\d+)?)\s+per qualifying", re.IGNORECASE
)
_LIMIT_BLOCK_PRICE_RE = re.compile(
    r"(?:Signed indivisible booking[^$]*\$(\d+(?:\.\d+)?)\s+total|full\s+\$(\d+(?:\.\d+)?)\s+booking)",
    re.IGNORECASE,
)
_MIN_CONFIRMED_RE = re.compile(
    r"at least\s+(\d+)\s+confirmed\s+outcomes?", re.IGNORECASE
)
_TEST_PER_ARM_RE = re.compile(
    r"(?:(?:agreed\s+media\s+floor\s+is|reserve\s+an\s+experiment\s+at|against\s+the|at)\s*)?"
    r"\$(\d+(?:\.\d+)?)\s*(?:of\s+media\s*)?(?:[- ]*(?:for\s+each\s+arm|per[- ]arm)|/\s*arm)",
    re.IGNORECASE,
)
_TEST_SETUP_FEE_RE = re.compile(
    r"(?:experiment readout setup|setup fee|one-time fee)\s*(?:is|of)?\s*\$(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_TEST_MIN_RECIPIENTS_RE = re.compile(
    r"book\s+(\d+)\s+distinct eligible recipients", re.IGNORECASE
)
_TEST_AVAIL_RE = re.compile(
    r"(\d+)\s+available per arm in total", re.IGNORECASE
)
_TEST_DAILY_RE = re.compile(
    r"(\d+)\s+assigned per arm per day", re.IGNORECASE
)
_TEST_REVIEW_DAYS_RE = re.compile(
    r"Allow\s+(two|\d+)\s+days after delivery", re.IGNORECASE
)

_WORD_TO_INT = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}


def extract_signed_unit_contributions(
    request: dict,
    active_limits: list[dict],
) -> dict[str, float]:
    """Extract per-ad signed unit contributions from question text and active ad_limits."""
    as_of = request["as_of"]
    question = request["question"]
    result: dict[str, float] = {}

    eff_match = _PUBLISHED_EFFECTIVE_RE.search(question)
    effective_ok = eff_match is None or eff_match.group(1) <= as_of

    if effective_ok:
        for val_str, ad_id in _PER_AD_VALUE_RE.findall(question):
            result[ad_id] = float(val_str)

    for lim in active_limits:
        reason = lim.get("reason") or ""
        m = _LIMIT_CONTRIB_RE.search(reason)
        if m:
            result[lim["ad_id"]] = float(m.group(1))

    return result


def extract_block_constraints(
    request: dict,
    active_limits: list[dict],
) -> dict:
    """Detect whole-block / indivisible placement rules, quoted prices, and min outcome gates."""
    question = request["question"]
    q_lower = question.lower()

    whole_block_only = any(
        phrase in q_lower
        for phrase in (
            "no partial blocks",
            "no partial placement",
            "complete block at its signed amount",
            "full-budget alternatives",
            "reservations are full-budget",
        )
    )
    exclusive_choice = any(
        phrase in q_lower
        for phrase in (
            "use at most one",
            "book at most one",
            "book just one",
            "which signed booking",
            "full-budget alternatives",
        )
    )
    require_positive_net_value = "positive net value" in q_lower or "pay for itself" in q_lower

    block_prices: dict[tuple[str, str], float] = {}
    for lim in active_limits:
        reason = lim.get("reason") or ""
        if "no partial" in reason.lower() or "indivisible" in reason.lower():
            whole_block_only = True
        m = _LIMIT_BLOCK_PRICE_RE.search(reason)
        if m:
            val = m.group(1) or m.group(2)
            block_prices[(lim["scope_id"], lim["ad_id"])] = float(val)

    min_match = _MIN_CONFIRMED_RE.search(question)
    min_confirmed = int(min_match.group(1)) if min_match else None

    return {
        "whole_block_only": whole_block_only,
        "exclusive_choice": exclusive_choice,
        "require_positive_net_value": require_positive_net_value,
        "block_prices_by_scope_ad": block_prices,
        "min_confirmed_outcomes": min_confirmed,
        "strict_boundary": False,
    }


def extract_test_spec(
    request: dict,
    active_limits: list[dict],
) -> dict:
    """Extract A/B test pricing, setup fee, sample capacity, and reporting delay parameters."""
    combined_texts = [request["question"]] + [lim.get("reason") or "" for lim in active_limits]
    joined = "\n".join(combined_texts)

    per_arm = _TEST_PER_ARM_RE.search(joined)
    setup = _TEST_SETUP_FEE_RE.search(joined)
    min_rec = _TEST_MIN_RECIPIENTS_RE.search(joined)
    avail = _TEST_AVAIL_RE.search(joined)
    daily = _TEST_DAILY_RE.search(joined)
    rev = _TEST_REVIEW_DAYS_RE.search(joined)

    per_arm_cost = float(per_arm.group(1)) if per_arm else None
    setup_fee = float(setup.group(1)) if setup else 0.0
    estimated_cost = round(2.0 * per_arm_cost + setup_fee, 2) if per_arm_cost is not None else None

    review_days: int | None = None
    if rev:
        raw_d = rev.group(1).lower()
        review_days = _WORD_TO_INT.get(raw_d, int(raw_d) if raw_d.isdigit() else None)

    return {
        "per_arm_cost_usd": per_arm_cost,
        "setup_fee_usd": setup_fee,
        "estimated_cost_usd": estimated_cost,
        "min_recipients_per_arm": int(min_rec.group(1)) if min_rec else None,
        "available_per_arm": int(avail.group(1)) if avail else None,
        "daily_capacity_per_arm": int(daily.group(1)) if daily else None,
        "review_days": review_days,
    }
