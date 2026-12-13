"""Comprehensive pytest suite for Step 3A read-only database retrieval tools."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from tools import (  # noqa: E402
    DatasetPaths,
    get_ab_test,
    get_ab_tests_for_case,
    get_ad,
    get_ad_limits_for_case,
    get_ad_limits_for_scope,
    get_campaign_ads,
    get_campaign_brief,
    get_case_evidence_bundle,
    get_case_scopes,
    get_deliveries_for_case,
    get_deliveries_for_scope,
    get_delivery,
    get_outcome_reports,
    get_peer_ads,
    get_peer_archive_scopes,
    get_peer_deliveries_and_reports,
    get_request_by_case_id,
    get_scope,
    get_secondary_reports,
    get_video_segment_metrics,
    group_deliveries_by_scope_ad,
    load_all_campaign_briefs,
    load_requests,
    parse_media_paths,
    readonly_connection,
)


def test_readonly_sqlite_blocks_writes() -> None:
    with readonly_connection("ads") as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE temp_hack (x INTEGER)")


def test_load_requests_and_briefs() -> None:
    scored = load_requests("marketing_requests.csv")
    samples = load_requests("sample_marketing_requests.csv")
    assert len(scored) == 500
    assert len(samples) == 37

    req = get_request_by_case_id("case_01", "sample_marketing_requests.csv")
    assert req is not None
    assert req["campaign_id"] == "campaign_03"
    assert get_request_by_case_id("case_nonexistent") is None

    briefs = load_all_campaign_briefs()
    assert len(briefs) == 30
    sbux = get_campaign_brief("campaign_03")
    assert sbux is not None
    assert sbux["total_budget_usd"] == 580.0
    assert sbux["testing_allowance_usd"] == 280.0
    assert get_campaign_brief("campaign_999") is None


def test_case_scopes_and_missing_or_ineligible() -> None:
    # case_15 has both eligible and ineligible scopes
    scopes_15 = get_case_scopes("case_15")
    assert len(scopes_15["all"]) >= 2
    assert all(s["eligible"] == 1 for s in scopes_15["eligible"])
    assert all(s["eligible"] == 0 for s in scopes_15["ineligible"])
    assert len(scopes_15["ineligible"]) >= 1

    # Missing case returns empty lists
    missing = get_case_scopes("case_does_not_exist")
    assert missing["all"] == []
    assert missing["eligible"] == []
    assert missing["ineligible"] == []

    # Missing scope returns None
    assert get_scope("scope_does_not_exist") is None


def test_peer_archive_scopes_separated_from_campaign_scopes() -> None:
    archive_scopes = get_peer_archive_scopes()
    assert len(archive_scopes) == 45
    assert all(s["case_id"] is None for s in archive_scopes)

    # case_33 has Hyderabad client scope and campaign_19 has peer ad ad_91 (Meesho)
    peer_ads = get_peer_ads("campaign_19")
    assert any(a["ad_id"] == "ad_91" and a["ad_source"] == "peer" for a in peer_ads)
    peer_records = get_peer_deliveries_and_reports("campaign_19", as_of="2026-11-18")
    assert any(
        r["ad"]["ad_id"] == "ad_91"
        and r["scope"]["case_id"] is None
        and r["delivery"]["delivery_id"] == "delivery_736"
        for r in peer_records
    )


def test_ads_and_multiline_media_path_splitting() -> None:
    paths = DatasetPaths()
    assert parse_media_paths("") == []
    assert parse_media_paths("a.jpg\nb.jpg\n") == ["a.jpg", "b.jpg"]

    # Text-only ad
    ad12 = get_ad("ad_12", paths=paths)
    assert ad12 is not None
    assert ad12["is_text_only"] is True
    assert ad12["media_paths"] == []

    # 8-image carousel ad
    ad36 = get_ad("ad_36", paths=paths)
    assert ad36 is not None
    assert ad36["is_text_only"] is False
    assert len(ad36["media_paths"]) == 8
    assert all(Path(p).exists() for p in ad36["media_abs_paths"])

    # 3-image carousel ad
    ad104 = get_ad("ad_104", paths=paths)
    assert ad104 is not None
    assert len(ad104["media_paths"]) == 3
    assert all(Path(p).exists() for p in ad104["media_abs_paths"])

    # Campaign ads exclude peer ads when ad_source='campaign'
    camp19_ads = get_campaign_ads("campaign_19", ad_source="campaign")
    assert all(a["ad_source"] == "campaign" for a in camp19_ads)
    assert get_ad("ad_9999") is None


def test_future_report_exclusion_outcomes_and_secondary() -> None:
    # case_01 as_of=2026-06-05: secondary-report_05 on delivery_04 is 2026-06-08 (> as_of)
    sr_04 = get_secondary_reports("delivery_04", as_of="2026-06-05")
    assert len(sr_04) == 1
    assert sr_04[0]["report_id"] == "secondary-report_04"
    assert sr_04[0]["numerator"] is None

    # After 2026-06-08, secondary-report_05 supersedes secondary-report_04
    sr_04_later = get_secondary_reports("delivery_04", as_of="2026-06-08")
    assert len(sr_04_later) == 1
    assert sr_04_later[0]["report_id"] == "secondary-report_05"
    assert sr_04_later[0]["numerator"] == 0

    # case_59 as_of=2026-07-24: outcome-report_1669 is reported_on=2026-07-25 (> as_of)
    bundle_59 = get_case_evidence_bundle("case_59", "campaign_22", as_of="2026-07-24")
    all_report_ids = {
        r["report_id"]
        for d in bundle_59["delivery_reports"].values()
        for r in d["outcome_reports"]
    }
    assert "outcome-report_1669" not in all_report_ids


def test_duplicate_outcome_report_deduplication() -> None:
    # case_43 delivery_820: outcome-report_1642 (pending, 2026-03-21) -> outcome-report_1643 (count=20, 2026-03-24)
    early = get_outcome_reports("delivery_820", as_of="2026-03-22", stage="outcome")
    assert len(early) == 1
    assert early[0]["report_id"] == "outcome-report_1642"
    assert early[0]["count"] is None

    settled = get_outcome_reports("delivery_820", as_of="2026-03-24", stage="outcome")
    assert len(settled) == 1
    assert settled[0]["report_id"] == "outcome-report_1643"
    assert settled[0]["count"] == 20

    # case_54 delivery_825: 228 (2026-03-16) superseded by 108 (2026-03-18)
    oc_825 = get_outcome_reports("delivery_825", as_of="2026-03-26", stage="outcome")
    assert len(oc_825) == 1
    assert oc_825[0]["count"] == 108


def test_ad_limits_cutoff_and_effective_on_separation() -> None:
    # case_50 (scope_287, ad_01) at as_of=2026-01-27:
    # ad-limit_09 (eff 2026-01-22, $91), ad-limit_10 (eff 2026-01-26, $47), ad-limit_11 (rep/eff 2026-01-28 > as_of)
    lim_50 = get_ad_limits_for_scope("scope_287", as_of="2026-01-27", ad_id="ad_01")
    assert len(lim_50["active"]) == 1
    assert lim_50["active"][0]["limit_id"] == "ad-limit_10"
    assert lim_50["active"][0]["max_spend_usd"] == 47.0
    assert all(r["limit_id"] != "ad-limit_11" for r in lim_50["all_visible"])

    # case_62 (scope_674, ad_135) at as_of=2026-10-07:
    # ad-limit_139 has reported_on=2026-10-07 <= as_of, but effective_on=2026-10-11 > as_of
    lim_62 = get_ad_limits_for_case("case_62", as_of="2026-10-07")
    assert all(r["limit_id"] != "ad-limit_139" for r in lim_62["active"])
    assert any(r["limit_id"] == "ad-limit_139" for r in lim_62["future_effective"])


def test_multiple_deliveries_and_ab_tests_and_video_segments() -> None:
    # case_412 (as_of=2026-06-05) has scope_135 + ad_146 with 2 deliveries: delivery_536 and delivery_537
    req_412 = get_request_by_case_id("case_412")
    assert req_412 is not None
    as_of_412 = req_412["as_of"]

    dels_412 = get_deliveries_for_case("case_412", as_of=as_of_412)
    grouped = group_deliveries_by_scope_ad(dels_412)
    assert len(grouped[("scope_135", "ad_146")]) == 2

    dels_scope = get_deliveries_for_scope("scope_135", as_of=as_of_412)
    assert len(dels_scope) >= 2
    assert get_delivery("delivery_536", as_of=as_of_412) is not None
    assert get_delivery("delivery_536", as_of="2025-01-01") is None

    # ab-test_412 has multi-delivery arm_02 reported_on 2026-06-05
    assert get_ab_test("ab-test_412", as_of="2026-06-04") is None
    ab_412 = get_ab_test("ab-test_412", as_of=as_of_412)
    assert ab_412 is not None
    assert len(ab_412["arms"]["arm_02"]["delivery_ids"]) == 2
    ab_list = get_ab_tests_for_case("case_412", as_of=as_of_412)
    assert any(t["comparison_id"] == "ab-test_412" for t in ab_list)

    # case_34 delivery_520 video segment metrics
    segs = get_video_segment_metrics("delivery_520", as_of="2026-06-15")
    assert len(segs) >= 2
    assert [s["segment_start_ms"] for s in segs] == sorted(
        s["segment_start_ms"] for s in segs
    )
    assert get_video_segment_metrics("delivery_520", as_of="2020-01-01") == []
