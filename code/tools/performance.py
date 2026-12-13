"""Cutoff-aware retrieval for deliveries, outcomes, secondary metrics, limits, A/B tests, and video segments."""

from __future__ import annotations

from collections import defaultdict

from .ads import get_campaign_ads, get_peer_ads
from .briefs import get_campaign_brief
from .db import DatasetPaths, readonly_connection, rows_to_dicts
from .scopes import get_case_scopes


def _latest_by_key(rows: list[dict], key_fields: tuple[str, ...]) -> list[dict]:
    """Deduplicate records by selecting the row with the maximum reported_on per key."""
    latest: dict[tuple, dict] = {}
    for row in rows:
        key = tuple(row[k] for k in key_fields)
        prev = latest.get(key)
        if prev is None or row["reported_on"] > prev["reported_on"]:
            latest[key] = row
    return list(latest.values())


def get_delivery(
    delivery_id: str,
    as_of: str | None = None,
    paths: DatasetPaths | None = None,
) -> dict | None:
    """Retrieve a single delivery record, enforcing delivery_date <= as_of if provided."""
    with readonly_connection("delivery_report", paths) as conn:
        if as_of is None:
            row = conn.execute(
                "SELECT * FROM delivery_report WHERE delivery_id = ?", (delivery_id,)
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM delivery_report WHERE delivery_id = ? AND delivery_date <= ?",
                (delivery_id, as_of),
            ).fetchone()
        return dict(row) if row else None


def get_deliveries_for_scope(
    scope_id: str,
    as_of: str,
    paths: DatasetPaths | None = None,
) -> list[dict]:
    """Retrieve all delivery records for a scope_id on or before as_of."""
    with readonly_connection("delivery_report", paths) as conn:
        return rows_to_dicts(
            conn.execute(
                """
                SELECT * FROM delivery_report
                WHERE scope_id = ? AND delivery_date <= ?
                ORDER BY delivery_date, delivery_id
                """,
                (scope_id, as_of),
            ).fetchall()
        )


def get_deliveries_for_case(
    case_id: str,
    as_of: str,
    include_ineligible: bool = True,
    paths: DatasetPaths | None = None,
) -> list[dict]:
    """Retrieve deliveries across a case's scopes on or before as_of."""
    scope_info = get_case_scopes(case_id, paths=paths)
    target_scopes = scope_info["all"] if include_ineligible else scope_info["eligible"]
    scope_ids = [s["scope_id"] for s in target_scopes]
    if not scope_ids:
        return []

    placeholders = ",".join("?" for _ in scope_ids)
    with readonly_connection("delivery_report", paths) as conn:
        return rows_to_dicts(
            conn.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE scope_id IN ({placeholders}) AND delivery_date <= ?
                ORDER BY scope_id, ad_id, delivery_date, delivery_id
                """,
                [*scope_ids, as_of],
            ).fetchall()
        )


def group_deliveries_by_scope_ad(deliveries: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """Group delivery rows by (scope_id, ad_id) to preserve multi-delivery pairings."""
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in deliveries:
        grouped[(row["scope_id"], row["ad_id"])].append(row)
    return dict(grouped)


def get_outcome_reports(
    delivery_id: str,
    as_of: str,
    stage: str | None = None,
    latest_only: bool = True,
    paths: DatasetPaths | None = None,
) -> list[dict]:
    """Retrieve outcome_reports for a delivery_id with reported_on <= as_of.

    When latest_only is True, deduplicates per (delivery_id, event) by max reported_on.
    """
    query = """
        SELECT * FROM outcome_reports
        WHERE delivery_id = ? AND reported_on <= ?
    """
    params: list[str] = [delivery_id, as_of]
    if stage is not None:
        if stage not in ("funnel", "outcome"):
            raise ValueError(f"Invalid outcome stage: {stage}")
        query += " AND stage = ?"
        params.append(stage)
    query += " ORDER BY event, reported_on, report_id"

    with readonly_connection("outcome_reports", paths) as conn:
        rows = rows_to_dicts(conn.execute(query, params).fetchall())
    if latest_only:
        return _latest_by_key(rows, ("delivery_id", "event"))
    return rows


def get_secondary_reports(
    delivery_id: str,
    as_of: str,
    metric: str | None = None,
    latest_only: bool = True,
    paths: DatasetPaths | None = None,
) -> list[dict]:
    """Retrieve secondary_reports for a delivery_id with reported_on <= as_of.

    When latest_only is True, deduplicates per (delivery_id, metric) by max reported_on.
    """
    query = """
        SELECT * FROM secondary_reports
        WHERE delivery_id = ? AND reported_on <= ?
    """
    params: list[str] = [delivery_id, as_of]
    if metric is not None:
        query += " AND metric = ?"
        params.append(metric)
    query += " ORDER BY metric, reported_on, report_id"

    with readonly_connection("secondary_reports", paths) as conn:
        rows = rows_to_dicts(conn.execute(query, params).fetchall())
    if latest_only:
        return _latest_by_key(rows, ("delivery_id", "metric"))
    return rows


def get_ad_limits_for_scope(
    scope_id: str,
    as_of: str,
    ad_id: str | None = None,
    paths: DatasetPaths | None = None,
) -> dict:
    """Retrieve visible ad_limits (reported_on <= as_of), split into active vs future-effective.

    Active limits require both reported_on <= as_of and effective_on <= as_of, deduplicated
    to the latest limit per (scope_id, ad_id) by (effective_on, reported_on).
    """
    query = """
        SELECT * FROM ad_limits
        WHERE scope_id = ? AND reported_on <= ?
    """
    params: list[str] = [scope_id, as_of]
    if ad_id is not None:
        query += " AND ad_id = ?"
        params.append(ad_id)
    query += " ORDER BY ad_id, effective_on, reported_on, limit_id"

    with readonly_connection("ad_limits", paths) as conn:
        visible = rows_to_dicts(conn.execute(query, params).fetchall())

    active_candidates = [r for r in visible if r["effective_on"] <= as_of]
    future_effective = [r for r in visible if r["effective_on"] > as_of]

    latest_active: dict[tuple[str, str], dict] = {}
    for row in active_candidates:
        key = (row["scope_id"], row["ad_id"])
        prev = latest_active.get(key)
        if prev is None or (row["effective_on"], row["reported_on"]) > (
            prev["effective_on"],
            prev["reported_on"],
        ):
            latest_active[key] = row

    return {
        "active": list(latest_active.values()),
        "future_effective": future_effective,
        "all_visible": visible,
    }


def get_ad_limits_for_case(
    case_id: str,
    as_of: str,
    paths: DatasetPaths | None = None,
) -> dict:
    """Retrieve visible active and future-effective ad_limits across all scopes of a case."""
    scope_info = get_case_scopes(case_id, paths=paths)
    active: list[dict] = []
    future_effective: list[dict] = []
    all_visible: list[dict] = []

    for scope in scope_info["all"]:
        res = get_ad_limits_for_scope(scope["scope_id"], as_of=as_of, paths=paths)
        active.extend(res["active"])
        future_effective.extend(res["future_effective"])
        all_visible.extend(res["all_visible"])

    return {
        "active": active,
        "future_effective": future_effective,
        "all_visible": all_visible,
    }


def get_ab_test(
    comparison_id: str,
    as_of: str,
    paths: DatasetPaths | None = None,
) -> dict | None:
    """Retrieve a single A/B comparison visible by as_of, grouping deliveries by arm_id."""
    with readonly_connection("ab_tests", paths) as conn:
        rows = rows_to_dicts(
            conn.execute(
                """
                SELECT * FROM ab_tests
                WHERE comparison_id = ? AND reported_on <= ?
                ORDER BY arm_id, delivery_id
                """,
                (comparison_id, as_of),
            ).fetchall()
        )
    if not rows:
        return None

    arms: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        arms[r["arm_id"]].append(r)

    return {
        "comparison_id": comparison_id,
        "reported_on": max(r["reported_on"] for r in rows),
        "arms": {
            arm_id: {
                "arm_id": arm_id,
                "delivery_ids": [x["delivery_id"] for x in arm_rows],
                "assignment_method": arm_rows[0]["assignment_method"],
                "changed_element": arm_rows[0]["changed_element"],
                "held_fixed": arm_rows[0]["held_fixed"],
                "rows": arm_rows,
            }
            for arm_id, arm_rows in sorted(arms.items())
        },
        "raw_rows": rows,
    }


def get_ab_tests_for_case(
    case_id: str,
    as_of: str,
    paths: DatasetPaths | None = None,
) -> list[dict]:
    """Retrieve all completed A/B comparisons linked to a case's deliveries on or before as_of."""
    deliveries = get_deliveries_for_case(
        case_id=case_id, as_of=as_of, include_ineligible=True, paths=paths
    )
    delivery_ids = [d["delivery_id"] for d in deliveries]
    if not delivery_ids:
        return []

    placeholders = ",".join("?" for _ in delivery_ids)
    with readonly_connection("ab_tests", paths) as conn:
        comp_ids = [
            row[0]
            for row in conn.execute(
                f"""
                SELECT DISTINCT comparison_id FROM ab_tests
                WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
                ORDER BY comparison_id
                """,
                [*delivery_ids, as_of],
            ).fetchall()
        ]

    tests: list[dict] = []
    for cid in comp_ids:
        test = get_ab_test(cid, as_of=as_of, paths=paths)
        if test is not None:
            tests.append(test)
    return tests


def get_video_segment_metrics(
    delivery_id: str,
    as_of: str,
    paths: DatasetPaths | None = None,
) -> list[dict]:
    """Retrieve video segment playback and CTA metrics for a delivery_id on or before as_of."""
    with readonly_connection("video_segment_metrics", paths) as conn:
        return rows_to_dicts(
            conn.execute(
                """
                SELECT * FROM video_segment_metrics
                WHERE delivery_id = ? AND reported_on <= ?
                ORDER BY segment_start_ms, segment_end_ms, segment_report_id
                """,
                (delivery_id, as_of),
            ).fetchall()
        )


def get_peer_deliveries_and_reports(
    campaign_id: str,
    as_of: str,
    paths: DatasetPaths | None = None,
) -> list[dict]:
    """Retrieve peer ads (ad_source='peer') for campaign_id with their archive scopes and cutoff-filtered reports."""
    peer_ads = get_peer_ads(campaign_id=campaign_id, paths=paths)
    if not peer_ads:
        return []

    ad_by_id = {ad["ad_id"]: ad for ad in peer_ads}
    ad_ids = list(ad_by_id.keys())
    placeholders = ",".join("?" for _ in ad_ids)

    with readonly_connection("delivery_report", paths) as conn:
        deliveries = rows_to_dicts(
            conn.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE ad_id IN ({placeholders}) AND delivery_date <= ?
                ORDER BY delivery_date, delivery_id
                """,
                [*ad_ids, as_of],
            ).fetchall()
        )

    scope_ids = sorted({d["scope_id"] for d in deliveries})
    scopes_by_id: dict[str, dict] = {}
    if scope_ids:
        s_placeholders = ",".join("?" for _ in scope_ids)
        with readonly_connection("case_scopes", paths) as conn:
            for row in rows_to_dicts(
                conn.execute(
                    f"SELECT * FROM case_scopes WHERE scope_id IN ({s_placeholders})",
                    scope_ids,
                ).fetchall()
            ):
                scopes_by_id[row["scope_id"]] = row

    results: list[dict] = []
    for dl in deliveries:
        scope = scopes_by_id.get(dl["scope_id"])
        # Keep peer/archive deliveries (case_id IS NULL) separate from client case deliveries.
        if scope is not None and scope["case_id"] is not None:
            continue
        did = dl["delivery_id"]
        results.append(
            {
                "ad": ad_by_id[dl["ad_id"]],
                "scope": scope,
                "delivery": dl,
                "outcome_reports": get_outcome_reports(did, as_of=as_of, paths=paths),
                "secondary_reports": get_secondary_reports(did, as_of=as_of, paths=paths),
                "video_segments": get_video_segment_metrics(did, as_of=as_of, paths=paths),
            }
        )
    return results


def get_case_evidence_bundle(
    case_id: str,
    campaign_id: str,
    as_of: str,
    paths: DatasetPaths | None = None,
) -> dict:
    """Assemble the complete cutoff-filtered evidence bundle for a request case."""
    brief = get_campaign_brief(campaign_id, paths=paths)
    scopes = get_case_scopes(case_id, paths=paths)
    campaign_ads = get_campaign_ads(campaign_id, ad_source="campaign", paths=paths)
    deliveries = get_deliveries_for_case(
        case_id=case_id, as_of=as_of, include_ineligible=True, paths=paths
    )
    limits = get_ad_limits_for_case(case_id=case_id, as_of=as_of, paths=paths)
    ab_tests = get_ab_tests_for_case(case_id=case_id, as_of=as_of, paths=paths)
    peer_records = get_peer_deliveries_and_reports(
        campaign_id=campaign_id, as_of=as_of, paths=paths
    )

    delivery_reports: dict[str, dict] = {}
    for dl in deliveries:
        did = dl["delivery_id"]
        delivery_reports[did] = {
            "delivery": dl,
            "outcome_reports": get_outcome_reports(did, as_of=as_of, paths=paths),
            "secondary_reports": get_secondary_reports(did, as_of=as_of, paths=paths),
            "video_segments": get_video_segment_metrics(did, as_of=as_of, paths=paths),
        }

    return {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "as_of": as_of,
        "campaign_brief": brief,
        "scopes": scopes,
        "campaign_ads": campaign_ads,
        "deliveries": deliveries,
        "deliveries_by_scope_ad": group_deliveries_by_scope_ad(deliveries),
        "delivery_reports": delivery_reports,
        "ad_limits": limits,
        "ab_tests": ab_tests,
        "peer_records": peer_records,
    }
