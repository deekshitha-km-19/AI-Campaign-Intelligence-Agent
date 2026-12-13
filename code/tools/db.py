"""Read-only database connections, dataset path resolution, and CSV request loaders."""

from __future__ import annotations

import csv
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"


@dataclass(frozen=True)
class DatasetPaths:
    """Resolved paths to all read-only challenge dataset files."""

    dataset_dir: Path = DEFAULT_DATASET_DIR

    @property
    def campaign_briefs_dir(self) -> Path:
        return self.dataset_dir / "campaign_briefs"

    @property
    def media_dir(self) -> Path:
        return self.dataset_dir / "media"

    def db_path(self, name: str) -> Path:
        filename = name if name.endswith(".sqlite") else f"{name}.sqlite"
        return self.dataset_dir / filename

    def csv_path(self, name: str) -> Path:
        filename = name if name.endswith(".csv") else f"{name}.csv"
        return self.dataset_dir / filename


def open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite database in strict read-only URI mode."""
    resolved = db_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"SQLite database not found: {resolved}")
    uri = f"file:{resolved.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def readonly_connection(
    db_name: str, paths: DatasetPaths | None = None
) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a read-only SQLite connection for a named dataset DB."""
    resolved_paths = paths or DatasetPaths()
    conn = open_readonly_sqlite(resolved_paths.db_path(db_name))
    try:
        yield conn
    finally:
        conn.close()


def rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict]:
    """Convert sqlite3.Row objects to plain dictionaries."""
    return [dict(row) for row in rows]


def load_requests(
    csv_name: str = "marketing_requests.csv",
    paths: DatasetPaths | None = None,
) -> list[dict]:
    """Load request rows from marketing_requests.csv or sample_marketing_requests.csv."""
    resolved_paths = paths or DatasetPaths()
    path = resolved_paths.csv_path(csv_name)
    if not path.exists():
        raise FileNotFoundError(f"Requests CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def get_request_by_case_id(
    case_id: str,
    csv_name: str = "marketing_requests.csv",
    paths: DatasetPaths | None = None,
) -> dict | None:
    """Fetch a single request row by case_id, or None if absent."""
    for row in load_requests(csv_name=csv_name, paths=paths):
        if row["case_id"] == case_id:
            return row
    return None
