"""Deterministic math, constraint, and sensitivity engine for campaign planning."""

from .constraints import (
    allocate_budget,
    is_candidate_fundable,
    project_block_net_value,
    project_block_outcomes,
)
from .metrics import (
    aggregate_deliveries_metrics,
    check_secondary_limit,
    compute_cost_per_outcome,
    compute_max_confirmed_outcomes,
    compute_net_value,
    compute_primary_metric,
    compute_secondary_metric,
    evaluate_case_candidates,
)
from .parsers import (
    extract_block_constraints,
    extract_signed_unit_contributions,
    extract_test_spec,
)
from .sensitivity import (
    evaluate_test_feasibility,
    max_tolerable_failures,
    reversed_outcome_impact,
    stress_test_additional_failure,
    stress_test_verified_downgrade,
)

__all__ = [
    "aggregate_deliveries_metrics",
    "allocate_budget",
    "check_secondary_limit",
    "compute_cost_per_outcome",
    "compute_max_confirmed_outcomes",
    "compute_net_value",
    "compute_primary_metric",
    "compute_secondary_metric",
    "evaluate_case_candidates",
    "evaluate_test_feasibility",
    "extract_block_constraints",
    "extract_signed_unit_contributions",
    "extract_test_spec",
    "is_candidate_fundable",
    "max_tolerable_failures",
    "project_block_net_value",
    "project_block_outcomes",
    "reversed_outcome_impact",
    "stress_test_additional_failure",
    "stress_test_verified_downgrade",
]
