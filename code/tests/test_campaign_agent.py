"""Comprehensive pytest suite for Step 5 campaign agent, verifier, prompts, and tracer."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import AgentTracer, CampaignAgent  # noqa: E402
from agent.campaign_agent import (  # noqa: E402
    AgentReasoningOutput,
    ComparisonItem,
    CreativeRecItem,
    FollowupComparisonOnlyOutput,
    FollowupCreativeOnlyOutput,
    FollowupMissingSectionsOutput,
    detect_requested_output_sections,
)
from creative import CreativeCache, CreativeInspector, GeminiVisionAnalyzer  # noqa: E402
from prompts import CAMPAIGN_AGENT_SYSTEM_PROMPT  # noqa: E402
from tools import DatasetPaths, get_request_by_case_id, load_requests  # noqa: E402


class _FakeReasoningModels:
    def __init__(self) -> None:
        self.calls = 0

    def generate_content(self, model: str, contents: str, config: object) -> SimpleNamespace:
        self.calls += 1
        payload = {
            "creative_recommendations": [
                {
                    "ad_variant_id": "ad_13",
                    "element": "video opening",
                    "proposed_change": "Open with the order-ahead phone shot.",
                    "reference": "00:03–00:04",
                    "reason": "Higher CTA click engagement in segment_02.",
                    "source_id": "video-segment_02",
                }
            ],
            "comparisons": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_01",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["video vs text"],
                    "held_fixed": ["copy", "CTA", "audience", "placement"],
                    "finding": "Text passed the 10% uninstall limit at 4%; video failed at 12%.",
                },
                {
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": ["current opening", "order ahead first"],
                    "varied": ["opening scene"],
                    "held_fixed": ["Seattle audience", "copy", "CTA"],
                    "decision_rule": "Switch if cost per order drops and uninstalls <= 10%.",
                },
            ],
            "rationale": "Fund Boston text (ad_12) at $55 and Seattle video (ad_13) at $110; $15 remains unallocated.",
        }
        return SimpleNamespace(
            text=json.dumps(payload),
            usage_metadata=SimpleNamespace(
                prompt_token_count=300,
                candidates_token_count=90,
                total_token_count=390,
            ),
        )


class _FakeReasoningClient:
    def __init__(self) -> None:
        self.models = _FakeReasoningModels()


def _make_agent(tmp_path: Path, reasoning_client=None, api_key: str = "") -> CampaignAgent:
    paths = DatasetPaths()
    tracer = AgentTracer(traces_dir=tmp_path / "traces", run_id="test_run")
    vision = GeminiVisionAnalyzer(api_key="", env_path=tmp_path / "missing.env")
    inspector = CreativeInspector(
        dataset_dir=paths.dataset_dir,
        cache=CreativeCache(tmp_path / "media_cache.json"),
        analyzer=vision,
    )
    return CampaignAgent(
        paths=paths,
        creative_inspector=inspector,
        tracer=tracer,
        reasoning_client=reasoning_client,
        api_key=api_key,
        env_path=tmp_path / "missing.env",
    )


def test_single_request_with_mocked_gemini_and_trace_generation(tmp_path: Path) -> None:
    fake_client = _FakeReasoningClient()
    agent = _make_agent(tmp_path, reasoning_client=fake_client)
    req = get_request_by_case_id("case_01", "sample_marketing_requests.csv")
    assert req is not None

    res = agent.run_case(req, use_gemini=True, save_trace=True)
    assert res["verification"]["passed"] is True
    assert res["trace"]["fallback_used"] is False
    assert fake_client.models.calls == 1

    # Trace files created
    trace_file = Path(res["trace_path"])
    assert trace_file.exists()
    assert (trace_file.parent / "traces.jsonl").exists()
    saved = json.loads(trace_file.read_text(encoding="utf-8"))
    assert saved["case_id"] == "case_01"
    assert len(saved["steps"]) == 3
    assert len(saved["model_calls"]) == 1
    assert saved["verifier_results"][-1]["passed"] is True

    # Future evidence excluded from citations
    cited_ids = {r["source_id"] for r in res["output"]["evidence_refs_json"]}
    assert "secondary-report_05" not in cited_ids


def test_gemini_unavailable_safe_fallback_and_pending_hold(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path, reasoning_client=None, api_key="")
    # case_13 has only failed/pending options -> $0 allocated, $200 unallocated
    req = get_request_by_case_id("case_13", "sample_marketing_requests.csv")
    assert req is not None

    res = agent.run_case(req, use_gemini=True, save_trace=True)
    assert res["verification"]["passed"] is True
    assert res["trace"]["fallback_used"] is True
    assert "[Deterministic Fallback - Gemini unavailable]" in res["output"]["rationale"]
    assert res["output"]["allocations_json"] == []
    assert res["output"]["unallocated_budget_usd"] == 200


def test_verifier_rejects_invalid_allocations_and_bad_citations(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path, reasoning_client=None, api_key="")
    req = get_request_by_case_id("case_01", "sample_marketing_requests.csv")
    assert req is not None

    # 1. Over-budget & secondary metric violation (ad_13 in scope_110 failed 10% uninstall limit at 12%)
    bad_res = agent.run_case(
        req,
        use_gemini=False,
        save_trace=False,
        override_plan_for_test={
            "allocations_json": [
                {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 200}
            ],
            "unallocated_budget_usd": 0,
            "evidence_refs_json": [{"source_id": "secondary-report_05", "detail": "Future report"}],
        },
    )
    v = bad_res["verification"]
    assert v["passed"] is False
    assert any("Budget mismatch" in e for e in v["errors"])
    assert any("secondary limit" in e for e in v["errors"])
    assert any("secondary-report_05" in e for e in v["errors"])


class _InvalidAllocationAndDriftModels:
    def generate_content(self, model: str, contents: str, config: object) -> SimpleNamespace:
        payload = {
            "creative_recommendations": [
                {
                    "ad_variant_id": "ad_13",
                    "element": "video opening",
                    "proposed_change": "Open with order-ahead phone shot.",
                }
            ],
            "comparisons": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_01",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["video vs text"],
                    "held_fixed": ["copy", "CTA"],
                    "finding": "Text passed at 4%; video failed at 12%.",
                },
                {
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": ["current", "phone shot first"],
                    "varied": ["opening"],
                    "held_fixed": ["copy"],
                    "decision_rule": "Switch if CPA falls and uninstalls <= 10%.",
                },
            ],
            "rationale": "Deterministic allocations must remain locked.",
            "proposed_allocations": [
                {
                    "ad_variant_id": "ad_13",
                    "scope": {"scope_id": "scope_110"},
                    "allocation_usd": 200,
                }
            ],
            "proposed_unallocated_budget_usd": 0.00000000001,
        }
        return SimpleNamespace(
            text=json.dumps(payload),
            usage_metadata=SimpleNamespace(
                prompt_token_count=250,
                candidates_token_count=75,
                total_token_count=325,
            ),
        )


def test_gemini_cannot_override_deterministic_allocations_or_unallocated_budget(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path, reasoning_client=SimpleNamespace(models=_InvalidAllocationAndDriftModels()))
    req = get_request_by_case_id("case_01", "sample_marketing_requests.csv")
    assert req is not None

    assert "proposed_allocations" not in AgentReasoningOutput.model_fields
    assert "proposed_unallocated_budget_usd" not in AgentReasoningOutput.model_fields

    res = agent.run_case(req, use_gemini=True, save_trace=False)
    assert res["verification"]["passed"] is True
    assert res["trace"]["fallback_used"] is False
    got_allocs = {
        (a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
        for a in res["output"]["allocations_json"]
    }
    assert got_allocs == {("ad_12", "scope_110"): 55, ("ad_13", "scope_29"): 110}
    assert res["output"]["unallocated_budget_usd"] == 15


class _InvalidComparisonProposalModels:
    def generate_content(self, model: str, contents: str, config: object) -> SimpleNamespace:
        payload = {
            "creative_recommendations": [],
            "comparisons": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_future_999",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["copy"],
                    "held_fixed": ["audience"],
                    "finding": "Invalid post-cutoff or unknown comparison.",
                }
            ],
            "rationale": "Invalid comparison proposal should trigger verifier rejection.",
        }
        return SimpleNamespace(
            text=json.dumps(payload),
            usage_metadata=SimpleNamespace(
                prompt_token_count=250,
                candidates_token_count=75,
                total_token_count=325,
            ),
        )


def test_automatic_deterministic_recovery_on_invalid_gemini_proposal(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path, reasoning_client=SimpleNamespace(models=_InvalidComparisonProposalModels()))
    req = get_request_by_case_id("case_01", "sample_marketing_requests.csv")
    assert req is not None

    res = agent.run_case(req, use_gemini=True, save_trace=True)

    # 1. Trace must record both the failed initial verification and the successful recovery
    verifications = res["trace"]["verifier_results"]
    assert len(verifications) == 2
    assert verifications[0]["passed"] is False
    assert any("ab-test_future_999" in e for e in verifications[0]["errors"])
    assert verifications[1]["passed"] is True

    # 2. Final recovered plan passes verification and matches verified deterministic baseline
    assert res["verification"]["passed"] is True
    assert res["trace"]["fallback_used"] is True
    assert "Verifier rejected initial plan" in res["trace"]["fallback_reason"]
    assert "[Recovered after verifier rejection:" in res["output"]["rationale"]

    got_allocs = {
        (a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
        for a in res["output"]["allocations_json"]
    }
    assert got_allocs == {("ad_12", "scope_110"): 55, ("ad_13", "scope_29"): 110}
    assert res["output"]["unallocated_budget_usd"] == 15

    # 3. Saved trace file also reflects both verification entries
    saved = json.loads(Path(res["trace_path"]).read_text(encoding="utf-8"))
    assert len(saved["verifier_results"]) == 2
    assert saved["verifier_results"][0]["passed"] is False
    assert saved["verifier_results"][1]["passed"] is True


class _RateLimit429(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.code = 429
        self.status = "RESOURCE_EXHAUSTED"


def test_campaign_agent_retries_429_and_falls_back_safely_when_exhausted(tmp_path: Path) -> None:
    req = get_request_by_case_id("case_01", "sample_marketing_requests.csv")
    assert req is not None

    # 1. Transient 429 succeeds on retry (respecting retryDelay) without fallback
    class _RetryOnceReasoning(_FakeReasoningModels):
        def generate_content(self, model: str, contents: str, config: object) -> SimpleNamespace:
            if self.calls == 0:
                self.calls += 1
                raise _RateLimit429("429 RESOURCE_EXHAUSTED. Please retry in 7.0s.")
            return super().generate_content(model, contents, config)

    sleeps_ok: list[float] = []
    paths = DatasetPaths()
    agent_ok = CampaignAgent(
        paths=paths,
        creative_inspector=CreativeInspector(
            dataset_dir=paths.dataset_dir,
            cache=CreativeCache(tmp_path / "c1.json"),
            analyzer=GeminiVisionAnalyzer(api_key="", env_path=tmp_path / "missing.env"),
        ),
        tracer=AgentTracer(traces_dir=tmp_path / "traces_ok", run_id="r1"),
        reasoning_client=SimpleNamespace(models=_RetryOnceReasoning()),
        max_retries=2,
        sleep_fn=sleeps_ok.append,
    )
    res_ok = agent_ok.run_case(req, use_gemini=True, save_trace=False)
    assert res_ok["verification"]["passed"] is True
    assert res_ok["trace"]["fallback_used"] is False
    assert sleeps_ok == [8.0]

    # 2. Persistent 429 in both vision & reasoning triggers safe api_error + deterministic fallback + verifier pass
    class _Always429:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **kwargs) -> SimpleNamespace:
            self.calls += 1
            raise _RateLimit429("429 RESOURCE_EXHAUSTED")  # tests exponential backoff when no retryDelay

    sleeps_fail: list[float] = []
    vision_fail = GeminiVisionAnalyzer(
        client=SimpleNamespace(models=_Always429()),
        model_name="gemini-3.5-flash-lite",
        max_retries=1,
        sleep_fn=sleeps_fail.append,
    )
    reasoning_fail = _Always429()
    agent_fail = CampaignAgent(
        paths=paths,
        creative_inspector=CreativeInspector(
            dataset_dir=paths.dataset_dir,
            cache=CreativeCache(tmp_path / "c2.json"),
            analyzer=vision_fail,
        ),
        tracer=AgentTracer(traces_dir=tmp_path / "traces_fail", run_id="r2"),
        reasoning_client=SimpleNamespace(models=reasoning_fail),
        max_retries=2,
        sleep_fn=sleeps_fail.append,
    )
    res_fail = agent_fail.run_case(req, use_gemini=True, save_trace=True)
    assert res_fail["verification"]["passed"] is True
    assert res_fail["trace"]["fallback_used"] is True
    assert "error:_RateLimit429" in res_fail["trace"]["fallback_reason"]
    assert "[Deterministic Fallback - Gemini unavailable]" in res_fail["output"]["rationale"]
    assert any(mc["status"] == "api_error" for mc in res_fail["trace"]["model_calls"])
    assert reasoning_fail.calls == 3  # 1 initial + 2 retries
    # Exponential backoff: vision (max_retries=1 -> 5.0s per uncached media ad) + reasoning (max_retries=2 -> 5.0s, 10.0s)
    assert sleeps_fail[-2:] == [5.0, 10.0]


def test_creative_trigger_regex_and_prompt_schema_descriptions(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path)
    for keyword in ("creative", "message", "sentence", "wording", "framing", "hook"):
        assert agent._should_use_gemini_for_creative(
            {"question": f"Propose a test of the {keyword} for this rollout."},
            ab_summaries=[],
        ) is True
    assert agent._should_use_gemini_for_creative(
        {"question": "Allocate the $100 budget by cost per outcome."},
        ab_summaries=[],
    ) is False

    assert "CREATIVE RECOMMENDATIONS" in CAMPAIGN_AGENT_SYSTEM_PROMPT
    assert "A/B COMPARISONS" in CAMPAIGN_AGENT_SYSTEM_PROMPT
    for model_cls in (AgentReasoningOutput, CreativeRecItem, ComparisonItem):
        for field_name, field_info in model_cls.model_fields.items():
            assert field_info.description, f"Missing description on {model_cls.__name__}.{field_name}"


def test_bounded_json_parse_retries_and_deterministic_fallback(tmp_path: Path) -> None:
    req = get_request_by_case_id("case_02", "sample_marketing_requests.csv")
    assert req is not None

    # 1. Transient JSONDecodeError + Pydantic ValidationError recover within max_parse_retries=2
    class _ParseRetryThenOkModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, model: str, contents: str, config: object) -> SimpleNamespace:
            self.calls += 1
            if self.calls == 1:
                raw = '{"creative_recommendations": [], "rationale": "truncated'
            elif self.calls == 2:
                raw = json.dumps({"creative_recommendations": [], "comparisons": []})  # missing required rationale
            else:
                raw = (
                    "Here is the JSON:\n```json\n"
                    + json.dumps(
                        {
                            "creative_recommendations": [],
                            "comparisons": [],
                            "rationale": "Recovered after bounded parse retries.",
                        }
                    )
                    + "\n```"
                )
            return SimpleNamespace(
                text=raw,
                usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20, total_token_count=120),
            )

    paths = DatasetPaths()
    models_ok = _ParseRetryThenOkModels()
    agent_ok = CampaignAgent(
        paths=paths,
        creative_inspector=CreativeInspector(
            dataset_dir=paths.dataset_dir,
            cache=CreativeCache(tmp_path / "p1.json"),
            analyzer=GeminiVisionAnalyzer(api_key="", env_path=tmp_path / "missing.env"),
        ),
        tracer=AgentTracer(traces_dir=tmp_path / "tp1", run_id="pr1"),
        reasoning_client=SimpleNamespace(models=models_ok),
        max_parse_retries=2,
    )
    res_ok = agent_ok.run_case(req, use_gemini=True, save_trace=False)
    assert res_ok["verification"]["passed"] is True
    assert res_ok["trace"]["fallback_used"] is False
    assert res_ok["output"]["rationale"] == "Recovered after bounded parse retries."
    assert models_ok.calls == 3
    assert res_ok["trace"]["model_calls"][0]["calls"] == 3

    # 2. Persistent malformed JSON exhausts max_parse_retries and triggers deterministic fallback
    class _AlwaysBadJsonModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **kwargs) -> SimpleNamespace:
            self.calls += 1
            return SimpleNamespace(text="{not valid json")

    models_fail = _AlwaysBadJsonModels()
    agent_fail = CampaignAgent(
        paths=paths,
        creative_inspector=CreativeInspector(
            dataset_dir=paths.dataset_dir,
            cache=CreativeCache(tmp_path / "p2.json"),
            analyzer=GeminiVisionAnalyzer(api_key="", env_path=tmp_path / "missing.env"),
        ),
        tracer=AgentTracer(traces_dir=tmp_path / "tp2", run_id="pr2"),
        reasoning_client=SimpleNamespace(models=models_fail),
        max_parse_retries=2,
    )
    res_fail = agent_fail.run_case(req, use_gemini=True, save_trace=False)
    assert res_fail["verification"]["passed"] is True
    assert res_fail["trace"]["fallback_used"] is True
    assert "JSONDecodeError" in res_fail["trace"]["fallback_reason"]
    assert models_fail.calls == 3


def test_intent_detection_precision_video_segments_and_single_followup(tmp_path: Path) -> None:
    paths = DatasetPaths()
    expected_positive = {"case_01", "case_30", "case_32", "case_33", "case_34", "case_636", "case_637"}
    for req in load_requests("sample_marketing_requests.csv", paths=paths):
        sections = detect_requested_output_sections(req, ab_summaries=[], sensitivity={})
        if req["case_id"] in expected_positive:
            assert sections["requires_creative_recommendation"] is True, req["case_id"]
            assert sections["requires_proposed_comparison"] is True, req["case_id"]
        else:
            # Includes false-positive traps: case_03, case_09, case_10, case_28, case_31
            assert sections["requires_creative_recommendation"] is False, req["case_id"]
            assert sections["requires_proposed_comparison"] is False, req["case_id"]

    # Verify video_segment_metrics (cutoff-filtered, with playback & CTA counts) appear in prompt
    # and at most ONE targeted follow-up call fills omitted creative/proposed fields without inventing in Python.
    class _MissingThenFollowupModels:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def generate_content(self, model: str, contents: str, config: object) -> SimpleNamespace:
            self.prompts.append(contents)
            if len(self.prompts) == 1:
                payload = {
                    "creative_recommendations": [],
                    "comparisons": [],
                    "rationale": "Recommended opening pickup-selector test based on segment 00:04-00:07.8.",
                }
            else:
                payload = {
                    "creative_recommendations": [
                        {
                            "ad_variant_id": "ad_13",
                            "element": "opening shot",
                            "proposed_change": "Open on the pickup-time selector.",
                            "reference": "00:04–00:07.8",
                            "source_id": "video-segment_473",
                        }
                    ],
                    "comparisons": [
                        {
                            "status": "proposed",
                            "comparison_id": None,
                            "arms": ["Current opening", "Pickup-time selector first"],
                            "varied": ["opening shot"],
                            "held_fixed": ["copy", "audience"],
                            "decision_rule": "Switch if CPA falls and uninstalls <= 10%.",
                        }
                    ],
                    "rationale": "Follow-up structured extraction.",
                }
            return SimpleNamespace(
                text=json.dumps(payload),
                usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=40, total_token_count=160),
            )

    followup_models = _MissingThenFollowupModels()
    agent = _make_agent(tmp_path, reasoning_client=SimpleNamespace(models=followup_models))
    req_c34 = get_request_by_case_id("case_34", "sample_marketing_requests.csv")
    assert req_c34 is not None

    res_c34 = agent.run_case(req_c34, use_gemini=True, save_trace=False)
    assert res_c34["verification"]["passed"] is True
    assert len(followup_models.prompts) == 2
    assert [mc["purpose"] for mc in res_c34["trace"]["model_calls"]] == [
        "campaign_reasoning",
        "campaign_reasoning_followup",
    ]
    # Check cutoff-filtered video_segment_metrics with playbacks_at_start and cta_clicks are in initial prompt
    assert '"video_segment_metrics"' in followup_models.prompts[0]
    assert '"playbacks_at_start": 549' in followup_models.prompts[0]
    assert '"cta_clicks": 29' in followup_models.prompts[0]
    assert len(res_c34["output"]["creative_recommendations_json"]) == 1
    assert [c["status"] for c in res_c34["output"]["comparisons_json"]] == ["proposed"]
    # Initial rationale is preserved rather than overwritten by follow-up stub
    assert "pickup-selector" in res_c34["output"]["rationale"]

    # Ensure at most ONE follow-up call even if follow-up also returns empty (no Python invention!)
    class _AlwaysEmptyModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **kwargs) -> SimpleNamespace:
            self.calls += 1
            return SimpleNamespace(
                text=json.dumps({"creative_recommendations": [], "comparisons": [], "rationale": "Only rationale."}),
                usage_metadata=SimpleNamespace(prompt_token_count=50, candidates_token_count=10, total_token_count=60),
            )

    empty_models = _AlwaysEmptyModels()
    agent_empty = CampaignAgent(
        paths=paths,
        creative_inspector=CreativeInspector(
            dataset_dir=paths.dataset_dir,
            cache=CreativeCache(tmp_path / "empty_c.json"),
            analyzer=GeminiVisionAnalyzer(api_key="", env_path=tmp_path / "missing.env"),
        ),
        tracer=AgentTracer(traces_dir=tmp_path / "t_empty", run_id="r_empty"),
        reasoning_client=SimpleNamespace(models=empty_models),
        max_parse_retries=0,
    )
    res_empty = agent_empty.run_case(req_c34, use_gemini=True, save_trace=False)
    assert empty_models.calls == 2  # 1 initial + at most 1 follow-up
    assert [mc["purpose"] for mc in res_empty["trace"]["model_calls"]] == [
        "campaign_reasoning",
        "campaign_reasoning_followup",
    ]
    assert res_empty["trace"]["model_calls"][1]["status"] == "error:ValidationError"
    assert res_empty["output"]["creative_recommendations_json"] == []
    assert res_empty["output"]["comparisons_json"] == []


def test_ab_comparison_backfill_and_verifier_missing_comparison_detection(tmp_path: Path) -> None:
    # 1. Mocked Gemini returns only a proposed test (omitting ab-test_01) -> backfill merges ab-test_01 cleanly
    class _ProposedOnlyModels:
        def generate_content(self, model: str, contents: str, config: object) -> SimpleNamespace:
            payload = {
                "creative_recommendations": [],
                "comparisons": [
                    {
                        "status": "proposed",
                        "comparison_id": None,
                        "arms": ["Current opening", "Order ahead first"],
                        "varied": ["opening shot"],
                        "held_fixed": ["copy", "audience"],
                        "decision_rule": "Switch if cost per order drops and uninstalls <= 10%.",
                    }
                ],
                "rationale": "Allocated $110 to ad_13 and $55 to ad_12; proposed opening test.",
            }
            return SimpleNamespace(
                text=json.dumps(payload),
                usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=50, total_token_count=150),
            )

    agent = _make_agent(tmp_path, reasoning_client=SimpleNamespace(models=_ProposedOnlyModels()))
    req_c01 = get_request_by_case_id("case_01", "sample_marketing_requests.csv")
    assert req_c01 is not None

    res = agent.run_case(req_c01, use_gemini=True, save_trace=False)
    assert res["verification"]["passed"] is True
    comps = res["output"]["comparisons_json"]
    assert [c["status"] for c in comps] == ["analyzed", "proposed"]
    assert comps[0]["comparison_id"] == "ab-test_01"

    # 2. If Gemini already included ab-test_01, do not duplicate it
    agent_dup = _make_agent(tmp_path, reasoning_client=_FakeReasoningClient())
    res_dup = agent_dup.run_case(req_c01, use_gemini=True, save_trace=False)
    analyzed_ids = [c["comparison_id"] for c in res_dup["output"]["comparisons_json"] if c["status"] == "analyzed"]
    assert analyzed_ids == ["ab-test_01"]

    # 3. Verifier rejects plan missing eligible A/B comparison available as of as_of
    bad = agent.run_case(
        req_c01,
        use_gemini=False,
        save_trace=False,
        override_plan_for_test={"comparisons_json": []},
    )
    assert bad["verification"]["passed"] is False
    assert any("Missing analyzed comparison_id 'ab-test_01'" in e for e in bad["verification"]["errors"])

    # 4. Strict as_of: case_34 has no ab_tests visible in its bundle -> nothing backfilled
    req_c34 = get_request_by_case_id("case_34", "sample_marketing_requests.csv")
    assert req_c34 is not None
    res_c34 = agent.run_case(req_c34, use_gemini=True, save_trace=False)
    assert res_c34["verification"]["passed"] is True
    assert [c["status"] for c in res_c34["output"]["comparisons_json"]] == ["proposed"]


def test_output_limits_repetition_truncation_and_transient_vs_permanent_retries(tmp_path: Path) -> None:
    paths = DatasetPaths()
    req_c02 = get_request_by_case_id("case_02", "sample_marketing_requests.csv")
    assert req_c02 is not None

    # 1. Repetitive rationale + truncated MAX_TOKENS + transient ReadError retry and recover;
    #    max_output_tokens=4096 is enforced on normal reasoning calls and retry counts are logged.
    class _LoopTruncateReadErrorModels:
        def __init__(self) -> None:
            self.calls = 0
            self.configs: list[object] = []

        def generate_content(self, model: str, contents: str, config: object) -> SimpleNamespace:
            self.calls += 1
            self.configs.append(config)
            if self.calls == 1:
                class ReadError(Exception):
                    pass
                raise ReadError("transient socket read failure")
            if self.calls == 2:
                repeated = "Furthermore, optimizing checkout processes cleanly. " * 12
                return SimpleNamespace(
                    text=json.dumps(
                        {"creative_recommendations": [], "comparisons": [], "rationale": repeated}
                    )
                )
            if self.calls == 3:
                return SimpleNamespace(
                    text=json.dumps(
                        {"creative_recommendations": [], "comparisons": [], "rationale": "Cut off"}
                    ),
                    candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
                )
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "creative_recommendations": [],
                        "comparisons": [],
                        "rationale": "Clean concise rationale after transient and format retries.",
                    }
                ),
                usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=25, total_token_count=115),
            )

    sleeps_ok: list[float] = []
    models_ok = _LoopTruncateReadErrorModels()
    agent_ok = CampaignAgent(
        paths=paths,
        creative_inspector=CreativeInspector(
            dataset_dir=paths.dataset_dir,
            cache=CreativeCache(tmp_path / "l1.json"),
            analyzer=GeminiVisionAnalyzer(api_key="", env_path=tmp_path / "missing.env"),
        ),
        tracer=AgentTracer(traces_dir=tmp_path / "tl1", run_id="rl1"),
        reasoning_client=SimpleNamespace(models=models_ok),
        max_retries=2,
        max_parse_retries=2,
        reasoning_max_output_tokens=4096,
        sleep_fn=sleeps_ok.append,
    )
    res_ok = agent_ok.run_case(req_c02, use_gemini=True, save_trace=False)
    assert res_ok["verification"]["passed"] is True
    assert res_ok["trace"]["fallback_used"] is False
    assert sleeps_ok == [2.0]
    assert all(getattr(cfg, "max_output_tokens", None) == 4096 for cfg in models_ok.configs)
    mc = res_ok["trace"]["model_calls"][0]
    assert mc["retries"] == 3
    assert mc["retry_breakdown"] == {"rate_limit": 0, "transient": 1, "parse": 2}

    # 2. Permanent 403 error is NOT retried and records retries=0 + error in trace
    class _Perm403Error(Exception):
        def __init__(self) -> None:
            super().__init__("403 PERMISSION_DENIED")
            self.code = 403
            self.status = "PERMISSION_DENIED"

    class _Always403Models:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **kwargs) -> SimpleNamespace:
            self.calls += 1
            raise _Perm403Error()

    perm_models = _Always403Models()
    sleeps_perm: list[float] = []
    agent_perm = CampaignAgent(
        paths=paths,
        creative_inspector=CreativeInspector(
            dataset_dir=paths.dataset_dir,
            cache=CreativeCache(tmp_path / "l2.json"),
            analyzer=GeminiVisionAnalyzer(api_key="", env_path=tmp_path / "missing.env"),
        ),
        tracer=AgentTracer(traces_dir=tmp_path / "tl2", run_id="rl2"),
        reasoning_client=SimpleNamespace(models=perm_models),
        max_retries=3,
        sleep_fn=sleeps_perm.append,
    )
    res_perm = agent_perm.run_case(req_c02, use_gemini=True, save_trace=False)
    assert res_perm["verification"]["passed"] is True
    assert res_perm["trace"]["fallback_used"] is True
    assert perm_models.calls == 1
    assert sleeps_perm == []
    mc_perm = res_perm["trace"]["model_calls"][0]
    assert mc_perm["retries"] == 0
    assert "_Perm403Error" in (mc_perm.get("error") or "")


def test_minimal_followup_schemas_without_rationale_and_safe_merge(tmp_path: Path) -> None:
    assert "rationale" not in FollowupCreativeOnlyOutput.model_fields
    assert "rationale" not in FollowupComparisonOnlyOutput.model_fields
    assert "rationale" not in FollowupMissingSectionsOutput.model_fields

    # On case_01, initial call returns creative_recommendations only (omitting comparisons).
    # Follow-up should use FollowupComparisonOnlyOutput with followup_max_output_tokens=2048,
    # ignore any spurious status='analyzed' from follow-up, merge status='proposed',
    # and backfill ab-test_01 without duplicates.
    class _PartialThenProposedFollowupModels:
        def __init__(self) -> None:
            self.configs: list[object] = []

        def generate_content(self, model: str, contents: str, config: object) -> SimpleNamespace:
            self.configs.append(config)
            if len(self.configs) == 1:
                payload = {
                    "creative_recommendations": [
                        {
                            "ad_variant_id": "ad_13",
                            "element": "video opening",
                            "proposed_change": "Open with the phone shot.",
                            "reference": "00:03–00:04",
                            "source_id": "video-segment_02",
                        }
                    ],
                    "comparisons": [],
                    "rationale": "Allocated $110 to ad_13 and $55 to ad_12; $15 unallocated.",
                }
            else:
                payload = {
                    "comparisons": [
                        {
                            "status": "analyzed",
                            "comparison_id": "ab-test_future_fake",
                            "arms": ["x", "y"],
                            "varied": ["v"],
                            "held_fixed": ["h"],
                            "finding": "Should be ignored by merge",
                        },
                        {
                            "status": "proposed",
                            "comparison_id": "should-be-nulled",
                            "arms": ["Current opening", "Phone shot first"],
                            "varied": ["opening shot"],
                            "held_fixed": ["copy", "audience"],
                            "decision_rule": "Switch if CPA falls and uninstalls <= 10%.",
                        },
                    ]
                }
            return SimpleNamespace(
                text=json.dumps(payload),
                usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=30, total_token_count=130),
            )

    models = _PartialThenProposedFollowupModels()
    paths = DatasetPaths()
    agent = CampaignAgent(
        paths=paths,
        creative_inspector=CreativeInspector(
            dataset_dir=paths.dataset_dir,
            cache=CreativeCache(tmp_path / "f1.json"),
            analyzer=GeminiVisionAnalyzer(api_key="", env_path=tmp_path / "missing.env"),
        ),
        tracer=AgentTracer(traces_dir=tmp_path / "tf1", run_id="rf1"),
        reasoning_client=SimpleNamespace(models=models),
        reasoning_max_output_tokens=4096,
        followup_max_output_tokens=2048,
    )
    req_c01 = get_request_by_case_id("case_01", "sample_marketing_requests.csv")
    assert req_c01 is not None

    res = agent.run_case(req_c01, use_gemini=True, save_trace=False)
    assert res["verification"]["passed"] is True
    assert len(models.configs) == 2
    assert getattr(models.configs[0], "response_schema", None) is AgentReasoningOutput
    assert getattr(models.configs[0], "max_output_tokens", None) == 4096
    assert getattr(models.configs[1], "response_schema", None) is FollowupComparisonOnlyOutput
    assert getattr(models.configs[1], "max_output_tokens", None) == 2048

    comps = res["output"]["comparisons_json"]
    assert [(c["status"], c.get("comparison_id")) for c in comps] == [
        ("analyzed", "ab-test_01"),
        ("proposed", None),
    ]
    # Both initial reasoning and follow-up calls must receive MINIMAL thinking_config with include_thoughts=False
    from google.genai import types

    for cfg in models.configs:
        tc = getattr(cfg, "thinking_config", None)
        assert tc is not None
        assert tc.thinking_level == types.ThinkingLevel.MINIMAL
        assert tc.include_thoughts is False


def test_compact_prompt_evidence_and_case_637_feasibility_grounding(tmp_path: Path) -> None:
    paths = DatasetPaths()
    req_c33 = get_request_by_case_id("case_33", "sample_marketing_requests.csv")
    assert req_c33 is not None

    captured_prompts: list[str] = []

    class _CapturePromptModels:
        def generate_content(self, model: str, contents: str, config: object) -> SimpleNamespace:
            captured_prompts.append(contents)
            payload = {
                "creative_recommendations": [
                    {
                        "ad_variant_id": "ad_85",
                        "element": "delivery copy",
                        "proposed_change": "Test an approved first-order delivery message.",
                    }
                ],
                "comparisons": [
                    {
                        "status": "proposed",
                        "comparison_id": None,
                        "arms": ["Current ad_85", "Delivery-message variant"],
                        "varied": ["delivery copy"],
                        "held_fixed": ["audience", "placement"],
                        "decision_rule": "Switch if CPA falls and delivery failures <= 10%.",
                    }
                ],
                "rationale": "Allocated $50 to ad_85; peer ad_91 is not a fair benchmark.",
            }
            return SimpleNamespace(
                text=json.dumps(payload),
                usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=30, total_token_count=130),
            )

    agent_c33 = _make_agent(tmp_path, reasoning_client=SimpleNamespace(models=_CapturePromptModels()))
    res_c33 = agent_c33.run_case(req_c33, use_gemini=True, save_trace=False)
    assert res_c33["verification"]["passed"] is True
    assert len(captured_prompts) == 1
    prompt_text = captured_prompts[0]
    # Compact prompt strips raw frame/hash/byte bloat while keeping copy, CTA, and media_assets references
    assert '"content_sha256"' not in prompt_text
    assert '"file_size_bytes"' not in prompt_text
    assert '"extracted_frames"' not in prompt_text
    assert '"media_assets"' in prompt_text
    assert '"ad_copy"' in prompt_text
    assert '"cta"' in prompt_text
    assert '"gemini_observation"' in prompt_text

    # case_637: deterministic test_feasibility must calculate exact shortfall=20 and sync proposed comparison
    req_637 = get_request_by_case_id("case_637", "sample_marketing_requests.csv")
    assert req_637 is not None

    class _DriftingFeasibilityModels:
        def generate_content(self, model: str, contents: str, config: object) -> SimpleNamespace:
            captured_prompts.append(contents)
            payload = {
                "creative_recommendations": [
                    {
                        "ad_variant_id": "ad_139",
                        "element": "second sentence",
                        "proposed_change": "Specify comparing generated release notes with expected output.",
                    }
                ],
                "comparisons": [
                    {
                        "status": "proposed",
                        "comparison_id": None,
                        "arms": ["A: ad_139", "B: verification copy"],
                        "varied": ["verification sentence"],
                        "held_fixed": ["video", "audience"],
                        "estimated_cost_usd": 999.0,  # contradictory LLM number should be overridden by deterministic engine
                        "available_for_test_usd": 999.0,
                        "fits_budget": True,
                        "fits_deadline": True,  # ungrounded deadline flag should be removed when fits_deadline is None
                        "decision_rule": "Switch if CPA drops and verification failures <= 6%.",
                    }
                ],
                "rationale": "Allocated $120 to ad_139; $30 remains against $50 test cost ($20 shortfall, $15 per arm).",
            }
            return SimpleNamespace(
                text=json.dumps(payload),
                usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=40, total_token_count=140),
            )

    agent_637 = _make_agent(tmp_path, reasoning_client=SimpleNamespace(models=_DriftingFeasibilityModels()))
    res_637 = agent_637.run_case(req_637, use_gemini=True, save_trace=False)
    assert res_637["verification"]["passed"] is True
    tf_trace = res_637["trace"]["steps"][1]["details"]["test_feasibility"]
    assert tf_trace["estimated_cost_usd"] == 50.0
    assert tf_trace["available_for_test_usd"] == 30.0
    assert tf_trace["fits_budget"] is False
    assert tf_trace["shortfall_usd"] == 20.0
    assert tf_trace["per_arm_affordable_usd"] == 15.0

    comp_637 = res_637["output"]["comparisons_json"][0]
    assert comp_637["estimated_cost_usd"] == 50.0
    assert comp_637["available_for_test_usd"] == 30.0
    assert comp_637["fits_budget"] is False
    assert "fits_deadline" not in comp_637

    # Deterministic fallback on case_637 also reports exact shortfall=20 and per_arm_affordable=15
    res_637_fb = agent_637.run_case(req_637, use_gemini=False, save_trace=False)
    assert res_637_fb["verification"]["passed"] is True
    assert "shortfall=$20.0" in res_637_fb["output"]["rationale"]
    assert "per_arm_affordable=$15.0" in res_637_fb["output"]["rationale"]
