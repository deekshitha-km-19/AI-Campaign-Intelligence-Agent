"""Modular Gemini-backed campaign agent with deterministic engine, verifier, and tracer."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from creative import (
    CreativeInspector,
    DEFAULT_MAX_PARSE_RETRIES,
    DEFAULT_MAX_RATE_LIMIT_RETRIES,
    DEFAULT_MAX_RATIONALE_CHARS,
    DEFAULT_VISION_MAX_OUTPUT_TOKENS,
    GeminiVisionAnalyzer,
    build_thinking_config,
    call_structured_gemini_with_retry,
    clamp_text,
    format_window_ms,
    resolve_gemini_api_key,
)
from engine import (
    aggregate_deliveries_metrics,
    allocate_budget,
    evaluate_case_candidates,
    evaluate_test_feasibility,
    extract_block_constraints,
    extract_signed_unit_contributions,
    extract_test_spec,
    max_tolerable_failures,
    project_block_net_value,
    project_block_outcomes,
    reversed_outcome_impact,
    stress_test_additional_failure,
    stress_test_verified_downgrade,
)
from prompts import (
    CAMPAIGN_AGENT_SYSTEM_PROMPT,
    build_case_reasoning_prompt,
    build_missing_sections_followup_prompt,
)
from tools import DatasetPaths, get_case_evidence_bundle

from .tracer import AgentTracer
from .verifier import verify_plan

DEFAULT_REASONING_MAX_OUTPUT_TOKENS = 4096
DEFAULT_FOLLOWUP_MAX_OUTPUT_TOKENS = 2048

_CREATIVE_TRIGGER_RE = re.compile(
    r"\b(copy|headline|cta|image|still|photo|video|opening|shot|scene|timestamp|segment|playback|caption|artwork|storefront|render|frame|thumbnail|visual|creative|message|sentence|wording|framing|hook)\b",
    re.IGNORECASE,
)

_CREATIVE_EDIT_INTENT_RE = re.compile(
    r"(?:"
    r"\b(?:recommend|propose|suggest|write|draft|sketch|specify)\b[^.?!]{0,80}"
    r"\b(?:opening[- ]shot|opening\s+edit|copy|headline|cta|sentence|wording|framing|hook|delivery[- ]message|verification[- ]message|creative\s+(?:edit|change|test|variant))\b"
    r"|\b(?:switching\s+the\s+copy|isolate\s+the\s+framing|edit\s+for\s+a\s+future\s+test|testable\s+sentence)\b"
    r")",
    re.IGNORECASE,
)

_PROPOSED_TEST_INTENT_RE = re.compile(
    r"(?:"
    r"\b(?:propose|draft|sketch|design|specify)\b[^.?!]{0,80}\b(?:test|experiment|follow-up)\b"
    r"|\b(?:future\s+test|follow-up\s+test|controlled\s+test|two-arm\b[^.?!]{0,40}\btest|opening[- ]shot\s+test|delivery[- ]message\s+test|verification[- ]message\s+test)\b"
    r"|\b(?:testable\s+sentence|justify\s+switching\s+the\s+copy)\b"
    r")",
    re.IGNORECASE,
)


class CreativeRecItem(BaseModel):
    ad_variant_id: str | None = Field(
        default=None,
        description="Ad variant ID to edit (e.g. 'ad_13'), or null for a new creative idea.",
    )
    element: str = Field(description="Specific copy, CTA, visual, framing, or video opening element to change.")
    proposed_change: str = Field(description="Concrete, actionable creative or copy change grounded in observed evidence.")
    reference: str | None = Field(
        default=None,
        description="Exact timestamp window (e.g. '00:03–00:04'), copy line, or visual detail supporting the edit.",
    )
    reason: str | None = Field(
        default=None,
        description="Brief evidence-backed justification tying the change to observed engagement or outcomes.",
    )
    source_id: str | None = Field(
        default=None,
        description="Cutoff-valid source_id (e.g. video-segment or ad ID) cited for this recommendation.",
    )


class ComparisonItem(BaseModel):
    status: str = Field(description="Comparison type: 'analyzed' for a completed A/B test, or 'proposed' for a future test.")
    comparison_id: str | None = Field(
        default=None,
        description="Exact recorded comparison_id when status='analyzed'; must be null when status='proposed'.",
    )
    arms: list[str] = Field(
        default_factory=list,
        description="List of arm IDs (for analyzed tests) or short arm names (for proposed tests).",
    )
    varied: list[str] = Field(
        default_factory=list,
        description="Elements that differed between the compared arms.",
    )
    held_fixed: list[str] = Field(
        default_factory=list,
        description="Elements kept constant across arms (e.g. audience, placement, offer, spend).",
    )
    finding: str | None = Field(
        default=None,
        description="For status='analyzed': pooled primary and secondary results per arm and limit pass/fail/pending status.",
    )
    decision_rule: str | None = Field(
        default=None,
        description="For status='proposed': exact criterion tied to primary metric and secondary limit for adopting the test.",
    )
    estimated_cost_usd: float | None = Field(
        default=None,
        description="Total estimated media + setup cost in USD for a proposed test, if pricing is provided.",
    )
    available_for_test_usd: float | None = Field(
        default=None,
        description="Unallocated budget in USD available for testing, if test feasibility is provided.",
    )
    fits_budget: bool | None = Field(
        default=None,
        description="Whether the proposed test fits within available unallocated funds, if pricing is provided.",
    )
    fits_deadline: bool | None = Field(
        default=None,
        description="Whether the proposed test can settle before decision_deadline, if timing capacity is provided.",
    )


class AgentReasoningOutput(BaseModel):
    """Structured reasoning fields synthesized by Gemini (allocations remain deterministic)."""

    creative_recommendations: list[CreativeRecItem] = Field(
        default_factory=list,
        description=(
            "Actionable creative/copy/opening edits requested by the client question, grounded in observed evidence. "
            "Leave empty [] when no creative change is requested."
        ),
    )
    comparisons: list[ComparisonItem] = Field(
        default_factory=list,
        description=(
            "Structured A/B comparison findings (status='analyzed' for every item in ab_test_summaries) "
            "and future test proposals (status='proposed' whenever the question asks to propose/draft/sketch a test)."
        ),
    )
    rationale: str = Field(
        description="Concise 2-5 sentence summary answering all sub-questions in the client request from verified evidence."
    )


class FollowupCreativeOnlyOutput(BaseModel):
    """Minimal follow-up schema requesting only omitted creative recommendations (no rationale)."""

    creative_recommendations: list[CreativeRecItem] = Field(
        min_length=1,
        description="One or more grounded creative/copy/opening edits requested by the client question.",
    )


class FollowupComparisonOnlyOutput(BaseModel):
    """Minimal follow-up schema requesting only omitted proposed A/B comparisons (no rationale)."""

    comparisons: list[ComparisonItem] = Field(
        min_length=1,
        description="One or more status='proposed' future test comparisons requested by the client question.",
    )


class FollowupMissingSectionsOutput(BaseModel):
    """Minimal follow-up schema requesting both omitted creative recommendations and proposed comparisons."""

    creative_recommendations: list[CreativeRecItem] = Field(
        min_length=1,
        description="One or more grounded creative/copy/opening edits requested by the client question.",
    )
    comparisons: list[ComparisonItem] = Field(
        min_length=1,
        description="One or more status='proposed' future test comparisons requested by the client question.",
    )


def _select_followup_schema(missing_creative: bool, missing_proposed: bool) -> type[BaseModel]:
    """Select the minimal Pydantic follow-up schema containing only the missing section(s)."""
    if missing_creative and missing_proposed:
        return FollowupMissingSectionsOutput
    if missing_creative:
        return FollowupCreativeOnlyOutput
    return FollowupComparisonOnlyOutput


def detect_requested_output_sections(
    request: dict,
    ab_summaries: list[dict],
    sensitivity: dict,
) -> dict:
    """Detect when a request explicitly asks for creative recommendations or future test proposals."""
    question = str(request.get("question") or "")
    requires_creative = bool(_CREATIVE_EDIT_INTENT_RE.search(question))
    requires_proposed = bool(
        _PROPOSED_TEST_INTENT_RE.search(question) or sensitivity.get("test_feasibility") is not None
    )
    return {
        "requires_creative_recommendation": requires_creative,
        "requires_proposed_comparison": requires_proposed,
        "required_analyzed_comparison_ids": [ab["comparison_id"] for ab in ab_summaries],
    }


def _collect_cutoff_video_segments(evidence_bundle: dict) -> list[dict]:
    """Collect cutoff-filtered video_segment_metrics with playback and CTA counts for reasoning."""
    segments: list[dict] = []
    seen: set[str] = set()
    for dl in evidence_bundle.get("deliveries", []):
        did = dl["delivery_id"]
        drep = evidence_bundle["delivery_reports"].get(did, {})
        for seg in drep.get("video_segments", []):
            srid = seg["segment_report_id"]
            if srid in seen:
                continue
            seen.add(srid)
            segments.append(
                {
                    "ad_id": dl["ad_id"],
                    "delivery_id": did,
                    "segment_report_id": srid,
                    "segment_start_ms": int(seg["segment_start_ms"]),
                    "segment_end_ms": int(seg["segment_end_ms"]),
                    "timestamp_window": format_window_ms(
                        int(seg["segment_start_ms"]), int(seg["segment_end_ms"])
                    ),
                    "playbacks_at_start": int(seg["playbacks_at_start"]),
                    "cta_clicks": int(seg["cta_clicks"]),
                    "reported_on": seg["reported_on"],
                }
            )
    segments.sort(key=lambda s: (s["ad_id"], s["segment_start_ms"], s["segment_report_id"]))
    return segments


def _format_decision_metrics(candidates: list[dict]) -> list[dict]:
    """Convert eligible deterministic candidate evaluations into decision_metrics_json schema."""
    eligible = [c for c in candidates if c.get("eligible_scope")]
    target = eligible if eligible else candidates
    rows: list[dict] = []
    for c in target:
        sec = dict(c["secondary"])
        rows.append(
            {
                "ad_variant_id": c["ad_variant_id"],
                "scope": {"scope_id": c["scope_id"]},
                "spend_usd": c["spend_usd"],
                "qualifying_outcomes": c["qualifying_outcomes"],
                "primary": dict(c["primary"]),
                "secondary": sec,
            }
        )
    return rows


def _build_evidence_refs(
    request: dict,
    evidence_bundle: dict,
    candidates: list[dict],
) -> list[dict]:
    """Build deterministic evidence_refs_json from cutoff-filtered records."""
    refs: list[dict] = [
        {
            "source_id": request["case_id"],
            "detail": (
                f"Objective {request['objective']} on {request['success_event']}; "
                f"budget ${request['budget_usd']}, cutoff {request['as_of']}, "
                f"secondary {request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}%."
            ),
        }
    ]
    seen: set[str] = {request["case_id"]}

    def _add(source_id: str, detail: str) -> None:
        if source_id not in seen:
            seen.add(source_id)
            refs.append({"source_id": source_id, "detail": detail})

    for s in evidence_bundle["scopes"]["all"]:
        elig_txt = "Eligible" if s["eligible"] == 1 else "Ineligible"
        _add(s["scope_id"], f"{elig_txt} scope in {s.get('region') or s['country']}. Cap: {s['max_spend_usd']}.")

    for c in candidates:
        for did in c["delivery_ids"]:
            _add(did, f"{c['ad_variant_id']} delivery in {c['scope_id']}.")
        drep_list = [evidence_bundle["delivery_reports"][did] for did in c["delivery_ids"]]
        for drep in drep_list:
            for oc in drep["outcome_reports"]:
                if oc["stage"] == "outcome":
                    _add(oc["report_id"], f"Outcome {oc['event']} count={oc['count']} (reported {oc['reported_on']}).")
            for sr in drep["secondary_reports"]:
                if sr["metric"] == request["secondary_metric"]:
                    _add(
                        sr["report_id"],
                        f"Secondary {sr['metric']}: {sr['numerator']}/{sr['denominator']} over {sr['window_days']}d (reported {sr['reported_on']}).",
                    )
            for vs in drep["video_segments"]:
                _add(
                    vs["segment_report_id"],
                    f"Video segment {vs['segment_start_ms']}-{vs['segment_end_ms']}ms: {vs['playbacks_at_start']} starts, {vs['cta_clicks']} CTA clicks.",
                )

    for lim in evidence_bundle["ad_limits"]["active"]:
        _add(lim["limit_id"], f"Active ad limit ${lim['max_spend_usd']} for {lim['ad_id']} in {lim['scope_id']}: {lim['reason']}")

    for ab in evidence_bundle["ab_tests"]:
        _add(ab["comparison_id"], f"Completed A/B comparison (reported {ab['reported_on']}).")

    for peer in evidence_bundle["peer_records"]:
        _add(peer["ad"]["ad_id"], f"Peer ad ({peer['ad']['brand']}): {peer['ad']['ad_copy']}")
        _add(peer["delivery"]["delivery_id"], f"Peer delivery spend ${peer['delivery']['spend_usd']}.")

    return refs


def _summarize_ab_tests(
    request: dict,
    evidence_bundle: dict,
    unit_values: dict[str, float],
) -> list[dict]:
    """Pool multi-delivery A/B arm metrics deterministically for reasoning and fallback."""
    incentive = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") else 0.0
    default_val = float(request["outcome_value_usd"]) if request.get("outcome_value_usd") else None
    dl_map = evidence_bundle["delivery_reports"]

    summaries: list[dict] = []
    for ab in evidence_bundle["ab_tests"]:
        arms_summary: dict[str, dict] = {}
        for arm_id, arm_info in ab["arms"].items():
            dls = [
                dl_map[did]["delivery"]
                for did in arm_info["delivery_ids"]
                if did in dl_map
            ]
            ad_ids = sorted({d["ad_id"] for d in dls})
            uv = unit_values.get(ad_ids[0]) if len(ad_ids) == 1 else default_val
            pooled = aggregate_deliveries_metrics(
                deliveries=dls,
                success_event=request["success_event"],
                secondary_metric=request["secondary_metric"],
                secondary_operator=request["secondary_operator"],
                secondary_limit_pct=float(request["secondary_limit_pct"]),
                objective=request["objective"],
                as_of=request["as_of"],
                unit_value_usd=uv,
                incentive_cost_usd=incentive,
                delivery_reports_map=dl_map,
            )
            arms_summary[arm_id] = {
                "arm_id": arm_id,
                "ad_ids": ad_ids,
                "delivery_ids": arm_info["delivery_ids"],
                "changed_element": arm_info["changed_element"],
                "held_fixed": arm_info["held_fixed"],
                "pooled_metrics": pooled,
            }
        summaries.append(
            {
                "comparison_id": ab["comparison_id"],
                "reported_on": ab["reported_on"],
                "arms": arms_summary,
            }
        )
    return summaries


def _compute_sensitivity_notes(
    request: dict,
    candidates: list[dict],
    plan: dict,
    test_spec: dict,
    unit_values: dict[str, float],
) -> dict:
    """Pre-compute relevant stress tests and test feasibility metrics deterministically."""
    op = request["secondary_operator"]
    lim = float(request["secondary_limit_pct"])
    unalloc = float(plan["unallocated_budget_usd"])

    funded_stress: list[dict] = []
    for alloc in plan["allocations"]:
        cand = next(
            (
                c
                for c in candidates
                if c["scope_id"] == alloc["scope"]["scope_id"]
                and c["ad_variant_id"] == alloc["ad_variant_id"]
            ),
            None,
        )
        if not cand:
            continue
        sec = cand["secondary"]
        num, den = sec.get("numerator"), sec.get("denominator")
        if num is not None and den:
            entry: dict[str, Any] = {
                "ad_variant_id": cand["ad_variant_id"],
                "scope_id": cand["scope_id"],
            }
            if op == "<=":
                entry["plus_one_failure"] = stress_test_additional_failure(num, den, op, lim, 1)
                entry["max_tolerable_failures"] = max_tolerable_failures(den, lim)
            else:
                entry["minus_one_verified"] = stress_test_verified_downgrade(num, den, op, lim, 1)
            uv = unit_values.get(cand["ad_variant_id"]) or (
                float(request["outcome_value_usd"]) if request.get("outcome_value_usd") else None
            )
            if uv is not None:
                inc = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") else 0.0
                entry["one_reversed_outcome_usd"] = reversed_outcome_impact(uv, inc, 1)
            funded_stress.append(entry)

    test_feas = None
    if test_spec.get("per_arm_cost_usd") is not None:
        test_feas = evaluate_test_feasibility(
            available_for_test_usd=unalloc,
            per_arm_cost_usd=test_spec["per_arm_cost_usd"],
            setup_fee_usd=test_spec["setup_fee_usd"],
            min_recipients_per_arm=test_spec.get("min_recipients_per_arm"),
            available_per_arm=test_spec.get("available_per_arm"),
            daily_capacity_per_arm=test_spec.get("daily_capacity_per_arm"),
            review_days=test_spec.get("review_days"),
            deadline_date_iso=request.get("decision_deadline"),
        )

    return {
        "funded_stress_tests": funded_stress,
        "test_feasibility": test_feas,
    }


def _build_analyzed_comparisons(ab_summaries: list[dict]) -> list[dict]:
    """Build deterministic analyzed comparison entries strictly from cutoff-filtered A/B summaries."""
    comparisons: list[dict] = []
    for ab in ab_summaries:
        arm_ids = list(ab["arms"].keys())
        arm_notes = []
        for aid in arm_ids:
            pm = ab["arms"][aid]["pooled_metrics"]
            arm_notes.append(
                f"{aid}: primary={pm['primary']['value']} ({pm['primary']['status']}), "
                f"secondary={pm['secondary']['value']}% (meets_limit={pm['secondary']['meets_limit']})"
            )
        first_arm = ab["arms"][arm_ids[0]] if arm_ids else {}
        comparisons.append(
            {
                "status": "analyzed",
                "comparison_id": ab["comparison_id"],
                "arms": arm_ids,
                "varied": [first_arm.get("changed_element", "variant difference")],
                "held_fixed": [first_arm.get("held_fixed", "audience, placement, offer")],
                "finding": "; ".join(arm_notes),
            }
        )
    return comparisons


def _merge_completed_ab_comparisons(
    model_comparisons: list[dict],
    ab_summaries: list[dict],
) -> list[dict]:
    """Ensure every cutoff-visible completed A/B test appears in comparisons without duplicating IDs."""
    existing_analyzed_ids = {
        c.get("comparison_id")
        for c in model_comparisons
        if c.get("status") == "analyzed" and c.get("comparison_id")
    }
    missing_analyzed = [
        item
        for item in _build_analyzed_comparisons(ab_summaries)
        if item["comparison_id"] not in existing_analyzed_ids
    ]
    return missing_analyzed + list(model_comparisons)


def _ground_proposed_comparisons_with_feasibility(
    comparisons: list[dict],
    sensitivity: dict,
) -> list[dict]:
    """Sync proposed comparison feasibility fields strictly to deterministic test_feasibility values."""
    tf = sensitivity.get("test_feasibility")
    if not tf:
        return comparisons
    grounded: list[dict] = []
    for comp in comparisons:
        if comp.get("status") != "proposed":
            grounded.append(comp)
            continue
        item = dict(comp)
        if tf.get("estimated_cost_usd") is not None:
            item["estimated_cost_usd"] = tf["estimated_cost_usd"]
        if tf.get("available_for_test_usd") is not None:
            item["available_for_test_usd"] = tf["available_for_test_usd"]
        if tf.get("fits_budget") is not None:
            item["fits_budget"] = tf["fits_budget"]
        if tf.get("fits_deadline") is not None:
            item["fits_deadline"] = tf["fits_deadline"]
        else:
            item.pop("fits_deadline", None)
        grounded.append(item)
    return grounded


def _build_deterministic_fallback_reasoning(
    request: dict,
    plan: dict,
    candidates: list[dict],
    ab_summaries: list[dict],
    sensitivity: dict,
) -> dict:
    """Build safe, truthful fallback creative/comparison/rationale fields when Gemini is unavailable."""
    comparisons = _build_analyzed_comparisons(ab_summaries)

    if plan["allocations"]:
        alloc_desc = ", ".join(
            f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})"
            for a in plan["allocations"]
        )
        rationale = (
            f"[Deterministic Fallback - Gemini unavailable] Allocated to {alloc_desc}; "
            f"${plan['unallocated_budget_usd']} remains unallocated out of ${request['budget_usd']}. "
            f"All funded placements passed confirmed {request['secondary_metric']} ({request['secondary_operator']} {request['secondary_limit_pct']}%) "
            f"and active caps as of {request['as_of']}."
        )
    else:
        rationale = (
            f"[Deterministic Fallback - Gemini unavailable] Held entire ${request['budget_usd']} budget "
            f"unallocated as of {request['as_of']} because no eligible placement met confirmed primary and "
            f"secondary limit ({request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}%) requirements."
        )

    if sensitivity.get("test_feasibility"):
        tf = sensitivity["test_feasibility"]
        rationale += (
            f" Proposed test cost=${tf['estimated_cost_usd']}, available=${tf['available_for_test_usd']}, "
            f"shortfall=${tf.get('shortfall_usd')}, per_arm_affordable=${tf.get('per_arm_affordable_usd')}, "
            f"fits_budget={tf['fits_budget']}."
        )

    return {
        "creative_recommendations": [],
        "comparisons": comparisons,
        "rationale": rationale,
    }


class CampaignAgent:
    """Orchestrates retrieval, deterministic engine, creative inspection, Gemini reasoning, verification, and tracing."""

    def __init__(
        self,
        paths: DatasetPaths | None = None,
        creative_inspector: CreativeInspector | None = None,
        tracer: AgentTracer | None = None,
        reasoning_client: Any | None = None,
        reasoning_model: str | None = None,
        api_key: str | None = None,
        env_path: Path | None = None,
        creative_mode: str = "auto",
        max_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES,
        max_parse_retries: int = DEFAULT_MAX_PARSE_RETRIES,
        reasoning_max_output_tokens: int = DEFAULT_REASONING_MAX_OUTPUT_TOKENS,
        followup_max_output_tokens: int = DEFAULT_FOLLOWUP_MAX_OUTPUT_TOKENS,
        vision_max_output_tokens: int = DEFAULT_VISION_MAX_OUTPUT_TOKENS,
        max_rationale_chars: int = DEFAULT_MAX_RATIONALE_CHARS,
        thinking_level: str | None = None,
        include_thoughts: bool = False,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.paths = paths or DatasetPaths()
        self.api_key = api_key if api_key is not None else resolve_gemini_api_key(env_path=env_path)
        self.reasoning_model = reasoning_model or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
        self._reasoning_client = reasoning_client
        self.creative_mode = creative_mode
        self.max_retries = max_retries
        self.max_parse_retries = max_parse_retries
        self.reasoning_max_output_tokens = reasoning_max_output_tokens
        self.followup_max_output_tokens = followup_max_output_tokens
        self.max_rationale_chars = max_rationale_chars
        self.thinking_level = thinking_level
        self.include_thoughts = include_thoughts
        self._sleep_fn = sleep_fn

        if creative_inspector is not None:
            self.creative_inspector = creative_inspector
        else:
            vision = GeminiVisionAnalyzer(
                api_key=self.api_key or "",
                env_path=env_path,
                max_retries=max_retries,
                max_parse_retries=max_parse_retries,
                max_output_tokens=vision_max_output_tokens,
                thinking_level=thinking_level,
                include_thoughts=include_thoughts,
                sleep_fn=sleep_fn,
            )
            self.creative_inspector = CreativeInspector(
                dataset_dir=self.paths.dataset_dir,
                analyzer=vision,
            )
        self.tracer = tracer or AgentTracer()

    @property
    def gemini_available(self) -> bool:
        return self._reasoning_client is not None or bool(self.api_key)

    def _get_reasoning_client(self) -> Any:
        if self._reasoning_client is None:
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY is not configured.")
            self._reasoning_client = genai.Client(api_key=self.api_key)
        return self._reasoning_client

    def _should_use_gemini_for_creative(self, request: dict, ab_summaries: list[dict]) -> bool:
        if self.creative_mode == "local_only":
            return False
        if self.creative_mode == "always":
            return True
        if _CREATIVE_TRIGGER_RE.search(request["question"]):
            return True
        return len(ab_summaries) > 0

    def _run_gemini_reasoning(
        self,
        prompt: str,
        *,
        schema_cls: type[BaseModel] = AgentReasoningOutput,
        max_output_tokens: int | None = None,
    ) -> tuple[dict | None, dict, str]:
        if not self.gemini_available:
            return (
                None,
                {
                    "model": self.reasoning_model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "retries": 0,
                },
                "api_key_unavailable",
            )
        eff_max_tokens = (
            max_output_tokens if max_output_tokens is not None else self.reasoning_max_output_tokens
        )
        thinking_cfg = build_thinking_config(
            self.thinking_level,
            include_thoughts=self.include_thoughts,
        )
        retry_stats: dict[str, int] = {"rate_limit": 0, "transient": 0, "parse": 0}
        try:
            client = self._get_reasoning_client()
            validated, usage_counts = call_structured_gemini_with_retry(
                lambda: client.models.generate_content(
                    model=self.reasoning_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=CAMPAIGN_AGENT_SYSTEM_PROMPT,
                        temperature=0.0,
                        max_output_tokens=eff_max_tokens,
                        thinking_config=thinking_cfg,
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                    ),
                ),
                schema_cls,
                max_retries=self.max_retries,
                max_parse_retries=self.max_parse_retries,
                max_rationale_chars=self.max_rationale_chars,
                sleep_fn=self._sleep_fn,
                retry_stats=retry_stats,
            )
            usage = {
                "model": self.reasoning_model,
                "calls": usage_counts["calls"],
                "input_tokens": usage_counts["input_tokens"],
                "output_tokens": usage_counts["output_tokens"],
                "total_tokens": usage_counts["total_tokens"],
                "retries": usage_counts["retries"],
                "retry_breakdown": usage_counts["retry_breakdown"],
            }
            return validated, usage, "ok"
        except Exception as exc:
            total_retries = retry_stats["rate_limit"] + retry_stats["transient"] + retry_stats["parse"]
            err_msg = f"{type(exc).__name__}: {clamp_text(str(exc), 300)}"
            return (
                None,
                {
                    "model": self.reasoning_model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "retries": total_retries,
                    "retry_breakdown": dict(retry_stats),
                    "error": err_msg,
                },
                f"error:{type(exc).__name__}",
            )

    def run_case(
        self,
        request: dict,
        use_gemini: bool = True,
        save_trace: bool = True,
        override_plan_for_test: dict | None = None,
    ) -> dict:
        """Process one marketing request strictly as of request['as_of'] and return verified plan + trace."""
        case_id = request["case_id"]
        campaign_id = request["campaign_id"]
        as_of = request["as_of"]

        trace = self.tracer.new_case_trace(request)

        # Step 1: Cutoff-filtered data retrieval
        bundle = get_case_evidence_bundle(
            case_id=case_id,
            campaign_id=campaign_id,
            as_of=as_of,
            paths=self.paths,
        )
        self.tracer.log_step(
            trace,
            "retrieve_case_evidence",
            {
                "eligible_scopes": [s["scope_id"] for s in bundle["scopes"]["eligible"]],
                "ineligible_scopes": [s["scope_id"] for s in bundle["scopes"]["ineligible"]],
                "deliveries_count": len(bundle["deliveries"]),
                "active_ad_limits_count": len(bundle["ad_limits"]["active"]),
                "future_ad_limits_count": len(bundle["ad_limits"]["future_effective"]),
                "ab_tests_count": len(bundle["ab_tests"]),
                "peer_records_count": len(bundle["peer_records"]),
            },
        )

        # Step 2: Deterministic parsers, metrics, constraints, and allocation
        active_limits = bundle["ad_limits"]["active"]
        unit_values = extract_signed_unit_contributions(request, active_limits)
        blocks = extract_block_constraints(request, active_limits)
        test_spec = extract_test_spec(request, active_limits)

        candidates = evaluate_case_candidates(
            request=request,
            evidence_bundle=bundle,
            unit_values_by_ad=unit_values,
            strict_boundary=blocks["strict_boundary"],
        )

        brief = bundle.get("campaign_brief") or {}
        plan = allocate_budget(
            candidates=candidates,
            budget_usd=float(request["budget_usd"]),
            objective=request["objective"],
            campaign_testing_allowance_usd=brief.get("testing_allowance_usd"),
            campaign_total_budget_usd=brief.get("total_budget_usd"),
            whole_block_only=blocks["whole_block_only"],
            exclusive_choice=blocks["exclusive_choice"],
            require_positive_net_value=blocks["require_positive_net_value"],
            block_prices_by_scope_ad=blocks["block_prices_by_scope_ad"],
            min_confirmed_outcomes=blocks["min_confirmed_outcomes"],
        )

        ab_summaries = _summarize_ab_tests(request, bundle, unit_values)
        sensitivity = _compute_sensitivity_notes(request, candidates, plan, test_spec, unit_values)

        self.tracer.log_step(
            trace,
            "deterministic_engine",
            {
                "candidates_evaluated": len(candidates),
                "allocations": plan["allocations"],
                "unallocated_budget_usd": plan["unallocated_budget_usd"],
                "whole_block_only": blocks["whole_block_only"],
                "test_feasibility": sensitivity["test_feasibility"],
            },
        )

        # Step 3: Multimodal creative inspection (cached & truthful)
        use_vision = bool(use_gemini and self._should_use_gemini_for_creative(request, ab_summaries))
        seg_by_ad: dict[str, list[dict]] = {}
        for dl in bundle["deliveries"]:
            segs = bundle["delivery_reports"][dl["delivery_id"]]["video_segments"]
            if segs:
                seg_by_ad[dl["ad_id"]] = segs

        creative_inspections: list[dict] = []
        for ad in bundle["campaign_ads"] + [p["ad"] for p in bundle["peer_records"]]:
            insp = self.creative_inspector.inspect_ad(
                ad_record=ad,
                video_segments=seg_by_ad.get(ad["ad_id"]),
                use_gemini=use_vision,
            )
            creative_inspections.append(insp)
            if insp["usage"]["calls"] > 0 or insp["analysis_status"] == "api_error":
                self.tracer.log_model_call(
                    trace,
                    purpose=f"creative_vision:{ad['ad_id']}",
                    usage=insp["usage"],
                    status=insp["analysis_status"],
                )

        self.tracer.log_step(
            trace,
            "creative_inspection",
            {
                "ads_inspected": len(creative_inspections),
                "gemini_vision_enabled": use_vision,
                "statuses": {c["ad_id"]: c["analysis_status"] for c in creative_inspections},
            },
        )

        # Step 4: Gemini reasoning (or safe deterministic fallback)
        decision_metrics = _format_decision_metrics(candidates)
        evidence_refs = _build_evidence_refs(request, bundle, candidates)
        deterministic_summary = {
            "allocations": plan["allocations"],
            "unallocated_budget_usd": plan["unallocated_budget_usd"],
            "decision_metrics": decision_metrics,
            "block_constraints": {
                k: v for k, v in blocks.items() if k != "block_prices_by_scope_ad"
            },
            "unit_values_by_ad": unit_values,
            "sensitivity": sensitivity,
            "future_effective_limits": [
                {
                    "limit_id": l["limit_id"],
                    "ad_id": l["ad_id"],
                    "scope_id": l["scope_id"],
                    "effective_on": l["effective_on"],
                    "reason": l["reason"],
                }
                for l in bundle["ad_limits"]["future_effective"]
            ],
        }
        peer_summaries = [
            {
                "ad_id": p["ad"]["ad_id"],
                "brand": p["ad"]["brand"],
                "ad_copy": p["ad"]["ad_copy"],
                "cta": p["ad"]["cta"],
                "delivery_id": p["delivery"]["delivery_id"],
                "spend_usd": p["delivery"]["spend_usd"],
                "outcome_reports": p["outcome_reports"],
                "secondary_reports": p["secondary_reports"],
            }
            for p in bundle["peer_records"]
        ]

        video_segment_metrics = _collect_cutoff_video_segments(bundle)
        required_sections = detect_requested_output_sections(request, ab_summaries, sensitivity)

        reasoning = None
        if use_gemini:
            prompt = build_case_reasoning_prompt(
                request=request,
                campaign_brief=brief,
                deterministic_summary=deterministic_summary,
                ab_test_summaries=ab_summaries,
                creative_inspections=creative_inspections,
                peer_summaries=peer_summaries,
                video_segment_metrics=video_segment_metrics,
                required_output_sections=required_sections,
            )
            reasoning, usage, status = self._run_gemini_reasoning(prompt)
            self.tracer.log_model_call(trace, purpose="campaign_reasoning", usage=usage, status=status)
            if reasoning is None:
                trace["fallback_used"] = True
                trace["fallback_reason"] = f"Gemini reasoning unavailable ({status})"
            else:
                missing_creative = (
                    required_sections["requires_creative_recommendation"]
                    and not reasoning.get("creative_recommendations")
                )
                missing_proposed = (
                    required_sections["requires_proposed_comparison"]
                    and not any(c.get("status") == "proposed" for c in reasoning.get("comparisons", []))
                )
                if missing_creative or missing_proposed:
                    followup_prompt = build_missing_sections_followup_prompt(
                        request=request,
                        initial_rationale=reasoning.get("rationale", ""),
                        missing_creative=missing_creative,
                        missing_proposed_comparison=missing_proposed,
                        deterministic_summary=deterministic_summary,
                        ab_test_summaries=ab_summaries,
                        video_segment_metrics=video_segment_metrics,
                        creative_inspections=creative_inspections,
                        peer_summaries=peer_summaries,
                    )
                    followup_schema = _select_followup_schema(missing_creative, missing_proposed)
                    followup, f_usage, f_status = self._run_gemini_reasoning(
                        followup_prompt,
                        schema_cls=followup_schema,
                        max_output_tokens=self.followup_max_output_tokens,
                    )
                    self.tracer.log_model_call(
                        trace,
                        purpose="campaign_reasoning_followup",
                        usage=f_usage,
                        status=f_status,
                    )
                    if followup is not None:
                        if missing_creative and followup.get("creative_recommendations"):
                            reasoning["creative_recommendations"] = followup["creative_recommendations"]
                        if missing_proposed:
                            f_proposed = [
                                {**c, "comparison_id": None}
                                for c in followup.get("comparisons", [])
                                if c.get("status") == "proposed"
                            ]
                            if f_proposed:
                                reasoning["comparisons"] = list(reasoning.get("comparisons", [])) + f_proposed
        else:
            trace["fallback_used"] = True
            trace["fallback_reason"] = "Gemini disabled by caller (use_gemini=False)"

        if reasoning is None:
            reasoning = _build_deterministic_fallback_reasoning(
                request=request,
                plan=plan,
                candidates=candidates,
                ab_summaries=ab_summaries,
                sensitivity=sensitivity,
            )

        raw_comparisons = [
            {k: v for k, v in comp.items() if v is not None or k == "comparison_id"}
            for comp in reasoning.get("comparisons", [])
        ]
        merged_comparisons = _ground_proposed_comparisons_with_feasibility(
            _merge_completed_ab_comparisons(raw_comparisons, ab_summaries),
            sensitivity,
        )

        # Deterministic allocation engine is the sole authority for allocations and unallocated budget.
        output_record = {
            "case_id": case_id,
            "allocations_json": plan["allocations"],
            "unallocated_budget_usd": plan["unallocated_budget_usd"],
            "decision_metrics_json": decision_metrics,
            "creative_recommendations_json": [
                {k: v for k, v in rec.items() if v is not None or k == "ad_variant_id"}
                for rec in reasoning.get("creative_recommendations", [])
            ],
            "comparisons_json": merged_comparisons,
            "evidence_refs_json": evidence_refs,
            "rationale": clamp_text(str(reasoning["rationale"]), self.max_rationale_chars),
        }

        if override_plan_for_test is not None:
            output_record.update(override_plan_for_test)

        # Step 5: Independent Deterministic Verifier
        verification = verify_plan(
            plan=output_record,
            request=request,
            evidence_bundle=bundle,
            candidates=candidates,
            block_constraints=blocks,
        )
        self.tracer.log_verification(trace, verification.to_dict())

        # If override or malformed LLM output failed verification, recover to verified deterministic baseline
        if not verification.passed and override_plan_for_test is None:
            fallback = _build_deterministic_fallback_reasoning(
                request=request,
                plan=plan,
                candidates=candidates,
                ab_summaries=ab_summaries,
                sensitivity=sensitivity,
            )
            output_record["allocations_json"] = plan["allocations"]
            output_record["unallocated_budget_usd"] = plan["unallocated_budget_usd"]
            output_record["creative_recommendations_json"] = []
            output_record["comparisons_json"] = fallback["comparisons"]
            output_record["rationale"] = (
                f"[Recovered after verifier rejection: {'; '.join(verification.errors)}] "
                + fallback["rationale"]
            )
            trace["fallback_used"] = True
            trace["fallback_reason"] = "Verifier rejected initial plan; recovered deterministic plan."
            verification = verify_plan(
                plan=output_record,
                request=request,
                evidence_bundle=bundle,
                candidates=candidates,
                block_constraints=blocks,
            )
            self.tracer.log_verification(trace, verification.to_dict())

        trace_path = None
        if save_trace:
            trace_path = self.tracer.finalize_and_save(trace, output_record)

        return {
            "output": output_record,
            "verification": verification.to_dict(),
            "trace": trace,
            "trace_path": str(trace_path) if trace_path else None,
        }
