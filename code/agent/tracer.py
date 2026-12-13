"""Structured agent execution tracer for per-case auditing and evaluation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_TRACES_DIR = Path(__file__).resolve().parents[1] / "traces"


class AgentTracer:
    """Records per-case tool calls, model usage, verifier checks, and final decisions."""

    def __init__(self, traces_dir: Path | None = None, run_id: str | None = None) -> None:
        self.traces_dir = traces_dir or DEFAULT_TRACES_DIR
        self.run_id = run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
        self.run_dir = self.traces_dir / self.run_id

    def new_case_trace(self, request: dict) -> dict:
        """Create a fresh trace record for a single marketing request."""
        return {
            "case_id": request["case_id"],
            "campaign_id": request["campaign_id"],
            "as_of": request["as_of"],
            "decision_deadline": request["decision_deadline"],
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "steps": [],
            "model_calls": [],
            "verifier_results": [],
            "fallback_used": False,
            "fallback_reason": None,
            "final_plan": None,
        }

    def log_step(self, trace: dict, step_name: str, details: dict) -> None:
        """Append a tool or engine step event to the case trace."""
        trace["steps"].append(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "step": step_name,
                "details": details,
            }
        )

    def log_model_call(self, trace: dict, purpose: str, usage: dict, status: str) -> None:
        """Append model call metadata including retry counts and final errors (never logging API keys)."""
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": purpose,
            "status": status,
            "model": usage.get("model"),
            "calls": int(usage.get("calls", 0)),
            "input_tokens": int(usage.get("input_tokens", 0)),
            "output_tokens": int(usage.get("output_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "retries": int(usage.get("retries", 0)),
        }
        if usage.get("retry_breakdown") is not None:
            entry["retry_breakdown"] = dict(usage["retry_breakdown"])
        if usage.get("error"):
            entry["error"] = str(usage["error"])
        trace["model_calls"].append(entry)

    def log_verification(self, trace: dict, verification: dict) -> None:
        """Append deterministic verifier check output to the trace."""
        trace["verifier_results"].append(verification)

    def finalize_and_save(self, trace: dict, final_plan: dict) -> Path:
        """Finalize trace, write per-case JSON and append to run traces.jsonl."""
        trace["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        trace["final_plan"] = final_plan

        self.run_dir.mkdir(parents=True, exist_ok=True)
        case_file = self.run_dir / f"{trace['case_id']}.json"
        case_file.write_text(
            json.dumps(trace, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        jsonl_path = self.run_dir / "traces.jsonl"
        with jsonl_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(trace, ensure_ascii=False) + "\n")
        return case_file
