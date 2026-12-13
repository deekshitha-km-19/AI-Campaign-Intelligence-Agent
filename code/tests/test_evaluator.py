"""Pytest suite for Step 6 sample validation and independent evaluator."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evaluation import (  # noqa: E402
    evaluate_generated_against_samples,
    evaluate_scored_run,
    load_and_validate_output_csv,
    render_sample_evaluation_report,
    render_scored_evaluation_report,
    render_usage_report,
    summarize_trace_usage,
)
from main import OUTPUT_COLUMNS, _serialize_row, run_requests  # noqa: E402
from tools import DatasetPaths, load_requests  # noqa: E402


def _copy_sample_reference(dest: Path, transform=None) -> None:
    src = DatasetPaths().csv_path("sample_output.csv")
    with src.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if transform is not None:
        rows = transform(rows)
    with dest.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def test_load_and_validate_output_csv_catches_format_errors(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    # Wrong header, CRLF endings, invalid JSON, negative unallocated, non-object item
    bad_csv.write_bytes(
        (
            "case_id,wrong_col,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale\r\n"
            'case_01,"ignored",-5,"[123]","not_json","[]","[]",ok\r\n'
        ).encode("utf-8")
    )
    res = load_and_validate_output_csv(bad_csv)
    assert res["header_ok"] is False
    assert res["has_crlf"] is True
    errs = res["row_format_errors"]["case_01"]
    assert any("Missing column allocations_json" in e for e in errs)
    assert any("not numeric" in e or "finite >= 0" in e for e in errs)
    assert any("invalid JSON" in e for e in errs)
    assert any("JSON array of objects" in e for e in errs)


def test_evaluator_detects_intentional_mismatch_and_missing_extra_cases(tmp_path: Path) -> None:
    gen_csv = tmp_path / "gen_mismatch.csv"

    def _mutate(rows: list[dict]) -> list[dict]:
        mutated = [dict(r) for r in rows if r["case_id"] != "case_02"]
        # Corrupt case_01 allocation & unallocated budget
        mutated[0]["allocations_json"] = json.dumps(
            [{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 40}]
        )
        mutated[0]["unallocated_budget_usd"] = "140"
        # Add extra unknown case_id
        extra = dict(rows[0])
        extra["case_id"] = "case_99999"
        mutated.append(extra)
        return mutated

    _copy_sample_reference(gen_csv, transform=_mutate)
    res = evaluate_generated_against_samples(gen_csv)
    s = res["summary"]
    assert s["missing_cases"] == ["case_02"]
    assert s["extra_cases"] == ["case_99999"]
    assert s["exact_allocation_matches"] == 35
    assert s["unallocated_budget_matches"] == 35

    c1 = next(c for c in res["cases"] if c["case_id"] == "case_01")
    assert c1["verdict"] == "FAIL"
    assert c1["alloc_match"] is False
    assert c1["unalloc_match"] is False

    report_md = render_sample_evaluation_report(res)
    assert "case_01" in report_md
    assert "case_02" in report_md
    assert "case_99999" in report_md


def test_evaluator_rejects_invalid_output_via_verifier_and_future_evidence(tmp_path: Path) -> None:
    gen_csv = tmp_path / "gen_invalid.csv"

    def _inject_invalid(rows: list[dict]) -> list[dict]:
        mutated = [dict(r) for r in rows]
        # case_01: fund ad_13 in scope_110 (fails 10% secondary limit) + cite post-cutoff secondary-report_05
        mutated[0]["allocations_json"] = json.dumps(
            [{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 180}]
        )
        mutated[0]["unallocated_budget_usd"] = "0"
        refs = json.loads(mutated[0]["evidence_refs_json"])
        refs.append({"source_id": "secondary-report_05", "detail": "Post-cutoff report"})
        mutated[0]["evidence_refs_json"] = json.dumps(refs)
        return mutated

    _copy_sample_reference(gen_csv, transform=_inject_invalid)
    res = evaluate_generated_against_samples(gen_csv)
    assert res["summary"]["verifier_passes"] == 36
    c1 = next(c for c in res["cases"] if c["case_id"] == "case_01")
    assert c1["verdict"] == "FAIL"
    assert c1["verifier_passed"] is False
    assert any("secondary limit" in i for i in c1["issues"])
    assert any("secondary-report_05" in i for i in c1["issues"])


def test_scored_evaluator_and_report_generators(tmp_path: Path) -> None:
    paths = DatasetPaths()
    # 1. Build a small synthetic scored CSV (first 2 scored requests) + trace file using deterministic mode
    scored_reqs = load_requests("marketing_requests.csv", paths=paths)[:2]
    assert len(scored_reqs) == 2

    from agent import AgentTracer, CampaignAgent  # noqa: E402
    from creative import CreativeCache, CreativeInspector, GeminiVisionAnalyzer  # noqa: E402

    tracer = AgentTracer(traces_dir=tmp_path / "traces", run_id="scored_sub")
    agent = CampaignAgent(
        paths=paths,
        creative_inspector=CreativeInspector(
            dataset_dir=paths.dataset_dir,
            cache=CreativeCache(tmp_path / "mcache.json"),
            analyzer=GeminiVisionAnalyzer(api_key="", env_path=tmp_path / "missing.env"),
        ),
        tracer=tracer,
    )
    rows = []
    for req in scored_reqs:
        res = agent.run_case(req, use_gemini=False, save_trace=True)
        rows.append(_serialize_row(res["output"]))

    scored_csv = tmp_path / "scored_partial.csv"
    with scored_csv.open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    scored_traces = tmp_path / "traces" / "scored_sub" / "traces.jsonl"
    scored_eval = evaluate_scored_run(scored_csv, traces_path=scored_traces, paths=paths)
    assert scored_eval["summary"]["total_expected"] == 500
    assert scored_eval["summary"]["total_generated"] == 2
    assert scored_eval["summary"]["verifier_passes"] == 2
    assert scored_eval["summary"]["exact_allocation_matches"] == 2
    assert len(scored_eval["summary"]["missing_cases"]) == 498

    # 2. Test trace usage summarization & report separation (pending scored vs sample v7)
    sample_traces = Path(__file__).resolve().parents[1] / "traces" / "sample_validation_gemini_v7" / "traces.jsonl"
    sample_csv = Path(__file__).resolve().parents[1] / "evaluation" / "sample_generated_output_gemini_v7.csv"
    if sample_traces.exists() and sample_csv.exists():
        sample_eval = evaluate_generated_against_samples(sample_csv, paths=paths)
        sample_usage = summarize_trace_usage(
            sample_traces, reference_csv_path=paths.csv_path("sample_output.csv")
        )
        assert sample_eval["summary"]["overall_pass_count"] == 37
        assert sample_usage["fallback_count"] == 6
        assert sample_usage["total_calls"] == 44
        assert sample_usage["total_tokens"] == 416874
        assert sample_usage["avg_tokens_per_request"] == round(416874 / 37, 2)
        assert sample_usage["retries_by_type"]["transient"] == 41

        eval_md = render_scored_evaluation_report(
            sample_eval=sample_eval,
            sample_usage=sample_usage,
            scored_eval=None,
        )
        assert "PENDING / NOT YET EXECUTED" in eval_md
        assert "37 PASS / 0 FAIL" in eval_md
        assert "case_20" in eval_md and "case_637" in eval_md
        assert "missing" in eval_md.lower()

        usage_md = render_usage_report(sample_usage=sample_usage, scored_usage=None)
        assert "PENDING / NOT YET EXECUTED" in usage_md
        assert "416,874" in usage_md
        assert "365,232" in usage_md
        assert "51,642" in usage_md
        assert "11,266.86" in usage_md
        assert "Not computed" in usage_md

        # Explicit pricing rates compute exact total and per-request costs
        priced_md = render_usage_report(
            sample_usage=sample_usage,
            scored_usage=None,
            input_cost_per_1m=0.10,
            output_cost_per_1m=0.40,
        )
        expected_total_cost = (365232 / 1_000_000.0) * 0.10 + (51642 / 1_000_000.0) * 0.40
        assert f"${expected_total_cost:.4f}" in priced_md
        assert f"${expected_total_cost / 37:.6f}" in priced_md

    # 3. Ensure synthetic scored_eval renders cleanly when provided
    scored_usage = summarize_trace_usage(scored_traces)
    assert scored_usage["cases_total"] == 2
    assert scored_usage["fallback_count"] == 2
    scored_eval_md = render_scored_evaluation_report(
        sample_eval=evaluate_generated_against_samples(paths.csv_path("sample_output.csv"), paths=paths),
        sample_usage=scored_usage,
        scored_eval=scored_eval,
        scored_usage=scored_usage,
    )
    assert "COMPLETED" in scored_eval_md
    assert "2/500" in scored_eval_md
