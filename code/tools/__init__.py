"""Read-only dataset retrieval tools for HackerRank Orchestrate December 2026."""

from .ads import get_ad, get_campaign_ads, get_peer_ads, parse_media_paths
from .briefs import get_campaign_brief, load_all_campaign_briefs
from .db import (
    DatasetPaths,
    get_request_by_case_id,
    load_requests,
    open_readonly_sqlite,
    readonly_connection,
)
from .performance import (
    get_ab_test,
    get_ab_tests_for_case,
    get_ad_limits_for_case,
    get_ad_limits_for_scope,
    get_case_evidence_bundle,
    get_deliveries_for_case,
    get_deliveries_for_scope,
    get_delivery,
    get_outcome_reports,
    get_peer_deliveries_and_reports,
    get_secondary_reports,
    get_video_segment_metrics,
    group_deliveries_by_scope_ad,
)
from .scopes import get_case_scopes, get_peer_archive_scopes, get_scope

__all__ = [
    "DatasetPaths",
    "get_ab_test",
    "get_ab_tests_for_case",
    "get_ad",
    "get_ad_limits_for_case",
    "get_ad_limits_for_scope",
    "get_campaign_ads",
    "get_campaign_brief",
    "get_case_evidence_bundle",
    "get_case_scopes",
    "get_deliveries_for_case",
    "get_deliveries_for_scope",
    "get_delivery",
    "get_outcome_reports",
    "get_peer_ads",
    "get_peer_archive_scopes",
    "get_peer_deliveries_and_reports",
    "get_request_by_case_id",
    "get_scope",
    "get_secondary_reports",
    "get_video_segment_metrics",
    "group_deliveries_by_scope_ad",
    "load_all_campaign_briefs",
    "load_requests",
    "open_readonly_sqlite",
    "parse_media_paths",
    "readonly_connection",
]
