"""Structured system and reasoning prompts for the marketing campaign agent."""

from __future__ import annotations

import json

CAMPAIGN_AGENT_SYSTEM_PROMPT = """You are a senior marketing agency analyst preparing a budget and creative decision plan.

STRICT EVIDENCE AND REASONING BOUNDARIES:
1. CUTOFF RULE: Use ONLY evidence reported on or before the request's `as_of` date. Never reference future reports, future effective limits, or unobserved outcomes.
2. NO FABRICATION: Never invent metrics, counts, timestamps, or visual creative details. Only describe visual elements from `creative_inspections` when `analysis_status == "inspected_with_gemini"`. If media was not visually inspected by Gemini (`local_metadata_only` or `missing_media`), rely strictly on `ad_copy`, `cta`, and `video_segment_metrics`.
3. STATUS INTEGRITY: Clearly distinguish `confirmed`, `pending`, `unavailable`, and `estimated`/`projected` metrics. Never treat a `pending` or `unavailable` (`null`) metric as zero (`0`).
4. DETERMINISTIC ALLOCATIONS & TEST FEASIBILITY LOCKED: Allocations, unallocated budget, primary/secondary metrics, spend caps, sensitivity checks, and test feasibility numbers are pre-computed deterministically in Python (`deterministic_summary`). Allocations and unallocated budgets are fixed by the engine and cannot be overridden. When `deterministic_summary.sensitivity.test_feasibility` is present, quote `estimated_cost_usd`, `available_for_test_usd`, `shortfall_usd` (total shortfall across arms, distinct from `per_arm_affordable_usd`), `fits_budget`, and `fits_deadline` (only when non-null) verbatim in both `rationale` and `comparisons` without recalculating conflicting values.
5. A/B COMPARISONS (`comparisons`):
   - Check `required_output_sections`: whenever `required_analyzed_comparison_ids` is non-empty OR `requires_proposed_comparison` is `true`, you MUST populate `comparisons` in JSON (not only in `rationale`).
   - For EVERY completed comparison in `ab_test_summaries`, include an entry with `status: "analyzed"`, the exact `comparison_id` and `arms`, `varied`, `held_fixed`, and a `finding` summarizing pooled primary and secondary metrics per arm and which arms met the secondary limit (or are pending). Never credit a single creative element if multiple elements varied at once.
   - When `requires_proposed_comparison` is `true`, include an entry with `status: "proposed"`, `comparison_id: null`, short `arms` names, `varied`, `held_fixed`, and a concrete `decision_rule` tied to the client's primary metric and secondary limit. Include `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` (when supplied in `deterministic_summary.sensitivity.test_feasibility`).
6. CREATIVE RECOMMENDATIONS (`creative_recommendations`):
   - Check `required_output_sections.requires_creative_recommendation`: populate `creative_recommendations` ONLY when `true` (when the client's `question` explicitly asks for a creative, copy, headline, sentence, CTA, opening-shot, framing, or visual edit/test variant). Use ONLY observed `ad_copy`, `cta`, `video_segment_metrics` (timestamps, `playbacks_at_start`, `cta_clicks`), or `creative_inspections` entries where `analysis_status == "inspected_with_gemini"`.
   - Include `ad_variant_id` (or `null` for a new concept), `element`, `proposed_change`, and when applicable `reference` (timestamp window, copy line, or visual detail), `reason`, and `source_id`.
   - When `requires_creative_recommendation` is `false`, return `creative_recommendations: []` (do not add filler "Maintain current copy" entries).
7. PEER BENCHMARKS: Only cite peer ads (`ad_source == "peer"`) when relevant to the request, and explicitly check `measurement_definition`, offer, audience, and window before using a peer as a benchmark.
8. CONCISE RATIONALE: Keep `rationale` concise (2-5 sentences), directly answering all sub-questions in the client's `question` (e.g., stress tests, why a scope/ad is blocked, test timing, or creative brief) using only verified evidence.
"""


def _compact_creative_inspections(creative_inspections: list[dict]) -> list[dict]:
    """Strip bulky raw frame/hash/byte metadata while preserving copy, CTA, observations, and asset refs."""
    compact: list[dict] = []
    for item in creative_inspections:
        media_assets: list[dict] = []
        for m in item.get("media_items") or []:
            asset: dict[str, object] = {
                "media_path": m.get("media_path"),
                "media_type": m.get("media_type"),
                "exists": bool(m.get("exists")),
            }
            seg_windows = [
                fr["segment_window"]
                for fr in (m.get("extracted_frames") or [])
                if fr.get("segment_window")
            ]
            if seg_windows:
                asset["segment_windows"] = seg_windows
            media_assets.append(asset)

        entry: dict[str, object] = {
            "ad_id": item.get("ad_id"),
            "ad_source": item.get("ad_source"),
            "brand": item.get("brand"),
            "ad_copy": item.get("ad_copy"),
            "cta": item.get("cta"),
            "is_text_only": bool(item.get("is_text_only")),
            "analysis_status": item.get("analysis_status"),
            "gemini_observation": item.get("gemini_observation"),
        }
        if media_assets:
            entry["media_assets"] = media_assets
        compact.append(entry)
    return compact


def build_case_reasoning_prompt(
    request: dict,
    campaign_brief: dict | None,
    deterministic_summary: dict,
    ab_test_summaries: list[dict],
    creative_inspections: list[dict],
    peer_summaries: list[dict],
    video_segment_metrics: list[dict] | None = None,
    required_output_sections: dict | None = None,
) -> str:
    """Build a compact, structured user prompt from cutoff-filtered case evidence."""
    req_sections = required_output_sections or {}
    payload = {
        "request": {
            "case_id": request["case_id"],
            "campaign_id": request["campaign_id"],
            "as_of": request["as_of"],
            "decision_deadline": request["decision_deadline"],
            "budget_usd": float(request["budget_usd"]),
            "objective": request["objective"],
            "success_event": request["success_event"],
            "secondary_metric": request["secondary_metric"],
            "secondary_operator": request["secondary_operator"],
            "secondary_limit_pct": float(request["secondary_limit_pct"]),
            "question": request["question"],
        },
        "required_output_sections": req_sections,
        "campaign_brief": {
            "title": campaign_brief.get("title") if campaign_brief else None,
            "about": campaign_brief.get("about") if campaign_brief else None,
            "primary_metric": campaign_brief.get("primary_metric") if campaign_brief else None,
            "qualifying_outcome": campaign_brief.get("qualifying_outcome") if campaign_brief else None,
            "total_budget_usd": campaign_brief.get("total_budget_usd") if campaign_brief else None,
            "testing_allowance_usd": campaign_brief.get("testing_allowance_usd") if campaign_brief else None,
        },
        "deterministic_summary": deterministic_summary,
        "ab_test_summaries": ab_test_summaries,
        "video_segment_metrics": video_segment_metrics or [],
        "creative_inspections": _compact_creative_inspections(creative_inspections),
        "peer_summaries": peer_summaries,
    }
    reminders: list[str] = [
        "Analyze the verified evidence below and return JSON matching the response schema.",
        "Only cite source IDs that appear in the provided evidence.",
    ]
    if req_sections.get("requires_creative_recommendation"):
        reminders.append(
            "IMPORTANT: The client explicitly requested a creative/copy/opening edit or test variant — "
            "you MUST include at least one grounded item in `creative_recommendations`."
        )
    if req_sections.get("requires_proposed_comparison"):
        reminders.append(
            "IMPORTANT: The client explicitly requested a future/follow-up test — "
            "you MUST include at least one `status: \"proposed\"` item in `comparisons`."
        )
    if req_sections.get("required_analyzed_comparison_ids"):
        reminders.append(
            "IMPORTANT: Include `status: \"analyzed\"` entries in `comparisons` for all IDs in `required_analyzed_comparison_ids`."
        )
    return "\n".join(reminders) + "\n\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def build_missing_sections_followup_prompt(
    request: dict,
    initial_rationale: str,
    missing_creative: bool,
    missing_proposed_comparison: bool,
    deterministic_summary: dict,
    ab_test_summaries: list[dict],
    video_segment_metrics: list[dict],
    creative_inspections: list[dict],
    peer_summaries: list[dict],
) -> str:
    """Build a single targeted follow-up prompt when explicit creative/proposed-test fields were omitted."""
    missing_fields: list[str] = []
    if missing_creative:
        missing_fields.append("creative_recommendations (non-empty list grounded in ad_copy/video_segment_metrics/inspected visuals)")
    if missing_proposed_comparison:
        missing_fields.append("comparisons (include at least one status='proposed' item with comparison_id=null and concrete decision_rule)")

    compact_creatives = _compact_creative_inspections(creative_inspections)
    payload = {
        "question": request["question"],
        "objective": request["objective"],
        "secondary_metric": request["secondary_metric"],
        "secondary_operator": request["secondary_operator"],
        "secondary_limit_pct": float(request["secondary_limit_pct"]),
        "initial_rationale": initial_rationale,
        "test_feasibility": (deterministic_summary.get("sensitivity") or {}).get("test_feasibility"),
        "ab_test_summaries": ab_test_summaries,
        "video_segment_metrics": video_segment_metrics,
        "creative_inspections": compact_creatives,
        "peer_summaries": peer_summaries,
    }
    return (
        "Your previous JSON omitted required structured field(s) explicitly requested by the client:\n"
        + "\n".join(f"- {m}" for m in missing_fields)
        + "\nReturn ONLY the requested JSON fields matching the follow-up schema (do NOT include `rationale`). "
        "Base every field strictly on the cutoff-filtered evidence below; do NOT fabricate test results, metrics, timestamps, or visual claims.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
