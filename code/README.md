# HackerRank Orchestrate (December 2026) — Campaign Decision Agent

A hybrid deterministic-plus-Gemini marketing budget allocation, creative inspection, and auditing system built inside `code/`.

The deterministic Python engine is the sole authority for eligible scope/ad filtering, metric calculations, budget allocations, unallocated budget, and test feasibility. Google Gemini (`google-genai`) provides multimodal creative inspection and structured reasoning (creative recommendations, proposed follow-up tests, and concise rationale), guarded by bounded retries, truncation/repetition checks, deterministic fallback, and an independent post-generation verifier.

---

## 1. Directory Structure

```text
code/
├── .env.example                 # Runtime configuration template (copy to .env locally; never commit secrets)
├── README.md                    # Setup, architecture, run/eval/test commands, and validation summary
├── main.py                      # CLI entry point for running requests and writing output.csv
├── requirements.txt             # Python package dependencies
├── agent/
│   ├── campaign_agent.py        # Orchestrator, Gemini reasoning + single follow-up, deterministic backfill & fallback
│   ├── tracer.py                # Per-case JSON and traces.jsonl logger (calls, tokens, retries, errors, verifier)
│   └── verifier.py              # Independent deterministic plan & cutoff verifier
├── creative/
│   ├── cache.py                 # Content-hashed (SHA-256) JSON cache for media inspections
│   ├── extractor.py             # Local image/video metadata and segment-aligned JPEG frame extraction
│   ├── gemini_vision.py         # google-genai multimodal wrapper, ThinkingConfig, 429/5xx/parse retry logic
│   └── inspector.py             # High-level creative inspector combining local extraction, cache, and vision
├── engine/
│   ├── constraints.py           # Budget allocation, scope/ad caps, block/exclusivity constraints
│   ├── metrics.py               # Primary/secondary metric evaluation and multi-delivery pooling
│   ├── parsers.py               # Signed unit contributions, block constraints, and test spec parsers
│   └── sensitivity.py           # Stress tests and A/B test budget/capacity/deadline feasibility
├── evaluation/
│   ├── evaluator.py             # Sample/scored CSV validator, engine parity, verifier, and report renderers
│   ├── main.py                  # CLI for sample validation and refreshing evaluation/usage reports
│   ├── evaluation.md            # Evaluation summary (scored run status + latest v7 sample validation)
│   ├── usage_report.md          # Gemini API call, token, retry, error, and fallback report
│   ├── sample_evaluation.md     # Deterministic baseline 37-case sample report
│   ├── sample_generated_output.csv
│   ├── sample_evaluation_gemini_v7.md
│   └── sample_generated_output_gemini_v7.csv
├── prompts/
│   └── system_prompts.py        # System instructions, compact reasoning prompt, and follow-up prompt builders
├── tests/                       # Pytest suite (40 tests covering tools, engine, media, agent, evaluator)
├── tools/                       # Read-only SQLite/CSV/briefs retrieval filtered strictly by as_of
└── traces/                      # Per-case execution traces (sample_validation/, sample_validation_gemini_v7/)
```

---

## 2. Setup & Dependencies

1. **Create and activate a virtual environment** from the repository root (Python 3.11+ recommended; validated on Python 3.14.7):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   *(macOS / Linux: `python3 -m venv .venv && source .venv/bin/activate`)*

2. **Install dependencies:**

   ```powershell
   pip install -r code/requirements.txt
   ```

   Core packages in `code/requirements.txt`: `google-genai>=1.0.0`, `pydantic>=2.0.0`, `python-dotenv>=1.0.0`, `pandas>=2.0.0`, `numpy>=1.26.0`, `opencv-python-headless>=4.10.0`, `pillow>=10.0.0`, `pytest>=8.0.0`.

3. **Configure environment variables** by copying `code/.env.example` to `code/.env` (never commit `code/.env` or include it in submission archives) or exporting them in your shell:

   - `GEMINI_API_KEY`: Google Gemini API key used by `resolve_gemini_api_key()`. When unset or left as a placeholder, the agent automatically uses deterministic fallback mode.
   - `GEMINI_MODEL`: Text/structured reasoning model name (validated with `gemini-3.5-flash-lite`; `code/.env.example` also lists a placeholder template).
   - `GEMINI_MEDIA_MODEL`: Multimodal creative inspection model name (validated with `gemini-3.5-flash-lite`).
   - `GEMINI_THINKING_LEVEL`: Optional thinking level override for `types.ThinkingConfig` (defaults to `MINIMAL` with `include_thoughts=False` to preserve output-token headroom for structured JSON).

---

## 3. Architecture

### Data Retrieval & Strict `as_of` Cutoff (`code/tools/`)
- Opens all supplied SQLite databases (`ads.sqlite`, `case_scopes.sqlite`, `delivery_report.sqlite`, `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ad_limits.sqlite`, `ab_tests.sqlite`, `video_segment_metrics.sqlite`) in strict read-only URI mode (`?mode=ro`).
- Filters every delivery, outcome report, secondary report, active ad limit (`reported_on <= as_of` and `effective_on <= as_of`), completed A/B test, peer record, and video segment metric strictly by `request["as_of"]`.

### Deterministic Allocation & Feasibility Engine (`code/engine/`)
- `parsers.py`: Extracts signed unit contributions, whole-block/exclusivity constraints, and A/B test pricing/capacity specs (including hyphenated/slash per-arm pricing such as `"$25-per-arm minimum"`).
- `metrics.py`: Computes primary and secondary metrics, pools multi-delivery cohorts, and distinguishes `confirmed`, `pending`, `unavailable` (`null`), and `0` values.
- `constraints.py`: Computes optimal allocations across eligible scopes and ads while enforcing campaign budgets, scope caps, active ad limits, confirmed secondary limits, and whole-block/exclusive constraints. **Gemini cannot override `allocations_json` or `unallocated_budget_usd`.**
- `sensitivity.py`: Pre-computes failure/downgrade stress tests and `test_feasibility` (`estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `shortfall_usd`, `per_arm_affordable_usd`, `fits_deadline`).

### Multimodal Creative Inspection (`code/creative/`)
- `extractor.py` extracts image dimensions and segment-aligned video frames from `dataset/media/` locally without modifying source media.
- `cache.py` stores Gemini visual observations keyed by SHA-256 media content hash and video segment windows (`code/cache/media_cache.json`).
- `gemini_vision.py` invokes `google-genai` (`VisualCreativeObservation` schema, `temperature=0.0`, `max_output_tokens=2048`, `thinking_level=MINIMAL`, `include_thoughts=False`) only when creative/copy/visual triggers or A/B tests are relevant.

### Gemini Reasoning, Retries & A/B Comparison Handling (`code/agent/`, `code/prompts/`)
- `system_prompts.py` builds compact cutoff-filtered prompts (`_compact_creative_inspections` strips raw frame/hash/byte bloat while keeping copy, CTA, Gemini observations, `media_assets`, and `as_of`-filtered `video_segment_metrics`).
- `campaign_agent.py`:
  - Uses `AgentReasoningOutput` (`temperature=0.0`, `max_output_tokens=4096`, `thinking_level=MINIMAL`, `include_thoughts=False`).
  - **Retry & truncation/loop guards:** `call_structured_gemini_with_retry()` handles `429 RESOURCE_EXHAUSTED` (respecting `RetryInfo`/`retryDelay` + exponential backoff), transient `ReadError` / `ServerError` / HTTP 5xx (exponential backoff, never retrying permanent 400/401/403/404 errors), and bounded parse retries (`max_parse_retries=2`) on `JSONDecodeError`, `ValidationError`, `FINISHREASON.MAX_TOKENS` truncation, or repetitive/oversized rationale (`> 3000` chars).
  - **Completed A/B comparisons:** Pools multi-delivery arms deterministically and merges any `as_of`-visible `ab_tests` omitted by Gemini via `_merge_completed_ab_comparisons()` without duplicating `comparison_id`s.
  - **Targeted follow-up:** `detect_requested_output_sections()` detects explicit requests for creative edits or future test proposals. If omitted on the first pass, at most one targeted follow-up call (`max_output_tokens=2048`) runs using a minimal schema without `rationale` (`FollowupCreativeOnlyOutput` / `FollowupComparisonOnlyOutput` / `FollowupMissingSectionsOutput`). Proposed comparisons are synced to deterministic `test_feasibility` values.
  - **Safe deterministic fallback:** Exhausted retries or unavailable API keys fall back cleanly to `_build_deterministic_fallback_reasoning()`, leaving unverified creative recommendations empty rather than fabricating content.

### Independent Verifier & Evaluation Reports (`code/agent/verifier.py`, `code/evaluation/`)
- `verify_plan()` independently checks budget reconciliation, campaign/scope/ad caps, scope eligibility, confirmed primary/secondary limits, block/exclusivity constraints, metric status integrity (`pending`/`unavailable` must have `value=None`), `as_of`-valid `evidence_refs_json`, and A/B comparison IDs/completeness. Any rejection recovers automatically to the verified deterministic baseline.
- `evaluator.py` validates CSV encoding (UTF-8, LF endings, single-line JSON arrays), allocation/unallocated/metrics parity, `verify_plan()`, and aggregates trace calls/tokens/retries/errors/fallbacks into `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`.

---

## 4. Execution, Evaluation & Test Commands

Run all commands from the repository root (`hackerrank-orchestrate-december26-main/`).

### Run the Agent
```powershell
# Generate repo-root output.csv for all 500 scored requests (with Gemini)
.\.venv\Scripts\python.exe code\main.py

# Deterministic baseline for all 500 requests (no Gemini API calls)
.\.venv\Scripts\python.exe code\main.py --no-gemini

# Run all 37 sample requests to a custom CSV and run ID
.\.venv\Scripts\python.exe code\main.py --sample --output code\evaluation\sample_generated_output.csv --run-id sample_validation

# Run a single case_id
.\.venv\Scripts\python.exe code\main.py --sample --case-id case_01
```

### Run Evaluation & Refresh Reports
```powershell
# Evaluate deterministic sample baseline against dataset/sample_output.csv
.\.venv\Scripts\python.exe code\evaluation\main.py --sample --no-gemini

# Evaluate an existing sample CSV without regenerating
.\.venv\Scripts\python.exe code\evaluation\main.py --skip-generation --csv code\evaluation\sample_generated_output_gemini_v7.csv --report code\evaluation\sample_evaluation_gemini_v7.md

# Refresh code/evaluation/evaluation.md and code/evaluation/usage_report.md from local v7 artifacts
.\.venv\Scripts\python.exe code\evaluation\main.py --refresh-reports

# Evaluate a completed 500-case scored run and refresh both reports
.\.venv\Scripts\python.exe code\evaluation\main.py --refresh-reports --scored-csv output.csv --scored-traces code\traces\<run_id>\traces.jsonl
```

### Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest code\tests -v
```
*(Latest local run: **40 passed, 0 failed** in `57.13s`.)*

---

## 5. Reproducibility, Costs & Nondeterminism
- **Deterministic core:** All allocations, unallocated budgets, metric calculations, stress tests, and completed A/B arm pooling are 100% deterministic in Python.
- **LLM nondeterminism & transient behavior:** Even at `temperature=0.0` with `thinking_level=MINIMAL`, `gemini-3.5-flash-lite` can exhibit occasional `503 UNAVAILABLE` spikes, `MAX_TOKENS` truncation, or phrasing/JSON variance across runs, which may trigger bounded retries or deterministic fallback on affected cases.
- **Costs:** Token usage depends on prompt size and whether `code/cache/media_cache.json` already holds cached visual inspections. Free Tier keys are subject to 15 RPM rate limits (handled via `RetryInfo`-aware backoff).

---

## 6. Validation Status Summary

### Scored Production Run (500 Requests)
- **Status:** **PENDING / NOT YET EXECUTED** (`output.csv` at repository root has not been generated yet).

### Latest 37-Case Gemini Sample Validation (`sample_validation_gemini_v7`)
- **CSV & Structural Checks:** `37/37 PASS` (`header_ok=True`, LF line endings, `0` format errors, `0` missing/duplicate/extra cases).
- **Parity & Verifier:** `37/37` exact allocation matches, `37/37` unallocated budget matches, `37/37` budget reconciliation passes, `37/37` decision metrics parity, and `37/37` independent `verify_plan()` passes (strict `as_of` cutoff preserved).
- **Live Gemini vs. Deterministic Fallback:** `31/37` succeeded with live Gemini (`gemini-3.5-flash-lite`); `6/37` fell back safely to deterministic mode after exhausting retries:
  1. `case_20` — `error:ServerError` (`503 UNAVAILABLE`, `5` transient retries)
  2. `case_23` — `error:StructuredResponseFormatError` (`Repetitive or oversized rationale (29613 chars; limit 3000)`, `2` parse retries)
  3. `case_32` — `error:StructuredResponseFormatError` (`Truncated Gemini response (finish_reason=FINISHREASON.MAX_TOKENS)`, `8` total retries)
  4. `case_33` — `error:StructuredResponseFormatError` (`Repetitive or oversized rationale (14000 chars; limit 3000)`, `3` total retries)
  5. `case_636` — `error:StructuredResponseFormatError` (`Truncated Gemini response (finish_reason=FINISHREASON.MAX_TOKENS)`, `3` total retries)
  6. `case_637` — `error:StructuredResponseFormatError` (`Truncated Gemini response (finish_reason=FINISHREASON.MAX_TOKENS)`, `5` total retries)
- **Creative Recommendations & A/B Comparisons (`v7`):**
  - Completed `ab_tests` (`status="analyzed"`): `2/2` (`ab-test_01` in `case_01`, `ab-test_32` in `case_32` via deterministic backfill/fallback).
  - Creative recommendations & proposed comparisons: `3/3` populated on succeeding expected cases (`case_01`, `case_30`, `case_34`; `0` false positives across the `30` non-creative cases). Missing (`[]`) on `case_32`, `case_33`, `case_636`, and `case_637` because those `4` cases fell back to deterministic mode.
- **API Usage (`v7`):** `44` logged successful HTTP calls (`0` vision — cached in `media_cache.json`, `43` reasoning, `1` follow-up), `416,874` total logged tokens (`365,232` input, `51,642` output), and `63` total retries (`0` rate-limit, `41` transient 503, `22` parse/format). Failed-after-exhaustion attempts on the 6 fallback cases record `0` token usage in traces.
