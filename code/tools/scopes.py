"""Read-only retrieval of case scopes and peer/archive scopes."""

from __future__ import annotations

from .db import DatasetPaths, readonly_connection, rows_to_dicts


def get_scope(scope_id: str, paths: DatasetPaths | None = None) -> dict | None:
    """Fetch a single scope record by scope_id."""
    with readonly_connection("case_scopes", paths) as conn:
        row = conn.execute(
            "SELECT * FROM case_scopes WHERE scope_id = ?", (scope_id,)
        ).fetchone()
        return dict(row) if row else None


def get_case_scopes(
    case_id: str, paths: DatasetPaths | None = None
) -> dict[str, list[dict]]:
    """Retrieve case scopes split into eligible, ineligible, and all rows.

    Excludes peer/archive scopes (case_id IS NULL), which are retrieved separately.
    """
    with readonly_connection("case_scopes", paths) as conn:
        rows = rows_to_dicts(
            conn.execute(
                """
                SELECT * FROM case_scopes
                WHERE case_id = ?
                ORDER BY scope_id
                """,
                (case_id,),
            ).fetchall()
        )

    eligible = [r for r in rows if r["eligible"] == 1]
    ineligible = [r for r in rows if r["eligible"] == 0]
    return {
        "case_id": case_id,
        "all": rows,
        "eligible": eligible,
        "ineligible": ineligible,
    }


def get_peer_archive_scopes(paths: DatasetPaths | None = None) -> list[dict]:
    """Retrieve scopes with case_id IS NULL (peer/archive scopes)."""
    with readonly_connection("case_scopes", paths) as conn:
        return rows_to_dicts(
            conn.execute(
                """
                SELECT * FROM case_scopes
                WHERE case_id IS NULL
                ORDER BY scope_id
                """
            ).fetchall()
        )
