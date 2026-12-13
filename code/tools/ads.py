"""Read-only retrieval of campaign and peer ad catalog entries with media splitting."""

from __future__ import annotations

from .db import DatasetPaths, readonly_connection, rows_to_dicts


def parse_media_paths(media_path: str | None) -> list[str]:
    """Split newline-separated media_path values into normalized relative paths."""
    if not media_path:
        return []
    return [line.strip() for line in media_path.splitlines() if line.strip()]


def _enrich_ad_record(ad: dict, paths: DatasetPaths | None = None) -> dict:
    resolved_paths = paths or DatasetPaths()
    media_list = parse_media_paths(ad.get("media_path"))
    enriched = dict(ad)
    enriched["media_paths"] = media_list
    enriched["media_abs_paths"] = [
        str((resolved_paths.dataset_dir / rel).resolve()) for rel in media_list
    ]
    enriched["media_types"] = sorted(
        {
            "video" if rel.lower().endswith(".mp4") else "image"
            for rel in media_list
        }
    )
    enriched["is_text_only"] = len(media_list) == 0
    return enriched


def get_ad(ad_id: str, paths: DatasetPaths | None = None) -> dict | None:
    """Retrieve a single ad variant by ad_id."""
    with readonly_connection("ads", paths) as conn:
        row = conn.execute("SELECT * FROM ads WHERE ad_id = ?", (ad_id,)).fetchone()
        return _enrich_ad_record(dict(row), paths) if row else None


def get_campaign_ads(
    campaign_id: str,
    ad_source: str | None = None,
    paths: DatasetPaths | None = None,
) -> list[dict]:
    """Retrieve ads for a campaign, optionally filtered by ad_source ('campaign'|'peer')."""
    query = "SELECT * FROM ads WHERE campaign_id = ?"
    params: list[str] = [campaign_id]
    if ad_source is not None:
        if ad_source not in ("campaign", "peer"):
            raise ValueError(f"Invalid ad_source: {ad_source}")
        query += " AND ad_source = ?"
        params.append(ad_source)
    query += " ORDER BY ad_id"

    with readonly_connection("ads", paths) as conn:
        rows = rows_to_dicts(conn.execute(query, params).fetchall())
    return [_enrich_ad_record(r, paths) for r in rows]


def get_peer_ads(campaign_id: str, paths: DatasetPaths | None = None) -> list[dict]:
    """Retrieve peer/competitor ads associated with a campaign."""
    return get_campaign_ads(campaign_id=campaign_id, ad_source="peer", paths=paths)
