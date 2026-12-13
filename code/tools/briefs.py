"""Campaign brief discovery and parsing from dataset/campaign_briefs/."""

from __future__ import annotations

import re
from pathlib import Path

from .db import DatasetPaths

_CAMPAIGN_ID_RE = re.compile(r"\*\*Campaign ID\*\*\s*`(campaign_\d+)`")
_SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_BULLET_RE = re.compile(r"^-\s+\*\*(.+?)\*\*\s*(.+?)\s*$", re.MULTILINE)
_USD_RE = re.compile(r"USD\s+(\d+(?:\.\d+)?)", re.IGNORECASE)


def _parse_brief_markdown(text: str, file_path: Path) -> dict:
    lines = text.splitlines()
    title = lines[0].lstrip("# ").strip() if lines else file_path.stem
    cid_match = _CAMPAIGN_ID_RE.search(text)
    if not cid_match:
        raise ValueError(f"Missing Campaign ID in brief: {file_path}")

    sections: dict[str, str] = {}
    matches = list(_SECTION_RE.finditer(text))
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections[m.group(1).strip()] = text[start:end].strip()

    fields = {k.strip(): v.strip() for k, v in _BULLET_RE.findall(text)}
    total_budget = _extract_usd(fields.get("Total budget", ""))
    testing_allowance = _extract_usd(fields.get("Testing allowance", ""))

    return {
        "campaign_id": cid_match.group(1),
        "title": title,
        "brief_file": file_path.name,
        "about": sections.get("What the campaign is about", ""),
        "primary_metric": fields.get("Primary metric", ""),
        "qualifying_outcome": fields.get("Qualifying outcome", ""),
        "total_budget_usd": total_budget,
        "testing_allowance_usd": testing_allowance,
        "decision_deadline_note": fields.get("Decision deadline", ""),
        "raw_markdown": text,
    }


def _extract_usd(value: str) -> float | None:
    match = _USD_RE.search(value)
    return float(match.group(1)) if match else None


def load_all_campaign_briefs(paths: DatasetPaths | None = None) -> dict[str, dict]:
    """Load and parse all campaign brief Markdown files keyed by campaign_id."""
    resolved_paths = paths or DatasetPaths()
    briefs_dir = resolved_paths.campaign_briefs_dir
    if not briefs_dir.exists():
        raise FileNotFoundError(f"Campaign briefs directory not found: {briefs_dir}")

    briefs: dict[str, dict] = {}
    for md_file in sorted(briefs_dir.glob("*.md")):
        parsed = _parse_brief_markdown(md_file.read_text(encoding="utf-8"), md_file)
        briefs[parsed["campaign_id"]] = parsed
    return briefs


def get_campaign_brief(
    campaign_id: str, paths: DatasetPaths | None = None
) -> dict | None:
    """Return the parsed campaign brief for a campaign_id, or None if not found."""
    return load_all_campaign_briefs(paths=paths).get(campaign_id)
