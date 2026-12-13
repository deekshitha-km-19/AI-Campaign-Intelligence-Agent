"""CLI entry point for running the campaign decision agent."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from agent import AgentTracer, CampaignAgent
from tools import DatasetPaths, get_request_by_case_id, load_requests

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _serialize_row(record: dict) -> dict[str, str]:
    """Serialize a verified output record into compact single-line JSON CSV cells."""
    return {
        "case_id": str(record["case_id"]),
        "allocations_json": json.dumps(record["allocations_json"], ensure_ascii=False, separators=(",", ":")),
        "unallocated_budget_usd": str(record["unallocated_budget_usd"]),
        "decision_metrics_json": json.dumps(record["decision_metrics_json"], ensure_ascii=False, separators=(",", ":")),
        "creative_recommendations_json": json.dumps(
            record["creative_recommendations_json"], ensure_ascii=False, separators=(",", ":")
        ),
        "comparisons_json": json.dumps(record["comparisons_json"], ensure_ascii=False, separators=(",", ":")),
        "evidence_refs_json": json.dumps(record["evidence_refs_json"], ensure_ascii=False, separators=(",", ":")),
        "rationale": str(record["rationale"]),
    }


def run_requests(
    csv_name: str = "marketing_requests.csv",
    output_path: Path | None = None,
    case_id: str | None = None,
    use_gemini: bool = True,
    creative_mode: str = "auto",
    run_id: str | None = None,
) -> list[dict]:
    """Run CampaignAgent over one or all requests and optionally write UTF-8 LF CSV."""
    paths = DatasetPaths()
    tracer = AgentTracer(run_id=run_id)
    agent = CampaignAgent(paths=paths, tracer=tracer, creative_mode=creative_mode)

    if case_id:
        req = get_request_by_case_id(case_id, csv_name=csv_name, paths=paths)
        if req is None:
            raise ValueError(f"Case ID '{case_id}' not found in {csv_name}")
        requests = [req]
    else:
        requests = load_requests(csv_name=csv_name, paths=paths)

    results: list[dict] = []
    for req in requests:
        res = agent.run_case(req, use_gemini=use_gemini, save_trace=True)
        results.append(res)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="\n") as fh:
            writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
            writer.writeheader()
            for res in results:
                writer.writerow(_serialize_row(res["output"]))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate campaign agent.")
    parser.add_argument("--sample", action="store_true", help="Use sample_marketing_requests.csv")
    parser.add_argument("--case-id", type=str, default=None, help="Run a single case_id")
    parser.add_argument("--no-gemini", action="store_true", help="Run deterministic fallback only")
    parser.add_argument(
        "--creative-mode",
        choices=("auto", "always", "local_only"),
        default="auto",
        help="Control multimodal creative inspection",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output CSV path (defaults to repo-root output.csv when running full scored set)",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Optional trace run_id")
    args = parser.parse_args()

    csv_name = "sample_marketing_requests.csv" if args.sample else "marketing_requests.csv"
    out_path = Path(args.output) if args.output else None
    if out_path is None and not args.sample and args.case_id is None:
        out_path = Path(__file__).resolve().parents[1] / "output.csv"

    results = run_requests(
        csv_name=csv_name,
        output_path=out_path,
        case_id=args.case_id,
        use_gemini=not args.no_gemini,
        creative_mode=args.creative_mode,
        run_id=args.run_id,
    )
    passed = sum(1 for r in results if r["verification"]["passed"])
    print(f"Processed {len(results)} case(s); verifier passed: {passed}/{len(results)}")


if __name__ == "__main__":
    main()
