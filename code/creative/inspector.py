"""High-level creative inspector combining local extraction, caching, and Gemini vision."""

from __future__ import annotations

from pathlib import Path

from tools.db import DatasetPaths

from .cache import CreativeCache, build_cache_key
from .extractor import inspect_image_file, inspect_video_file
from .gemini_vision import GeminiVisionAnalyzer


def _strip_frame_bytes(media_items: list[dict]) -> list[dict]:
    """Return serializable media item metadata without raw JPEG byte payloads."""
    cleaned: list[dict] = []
    for item in media_items:
        item_copy = dict(item)
        item_copy["extracted_frames"] = [
            {k: v for k, v in fr.items() if k != "jpeg_bytes"}
            for fr in item.get("extracted_frames", [])
        ]
        cleaned.append(item_copy)
    return cleaned


class CreativeInspector:
    """Inspects ad copy, JPG/carousel images, and segment-aligned MP4 videos with caching."""

    def __init__(
        self,
        dataset_dir: Path | None = None,
        cache: CreativeCache | None = None,
        analyzer: GeminiVisionAnalyzer | None = None,
    ) -> None:
        self.dataset_dir = dataset_dir or DatasetPaths().dataset_dir
        self.cache = cache if cache is not None else CreativeCache()
        self.analyzer = analyzer if analyzer is not None else GeminiVisionAnalyzer()

    def inspect_ad(
        self,
        ad_record: dict,
        video_segments: list[dict] | None = None,
        use_gemini: bool = True,
    ) -> dict:
        """Inspect an ad record and return a structured, truthful inspection report."""
        ad_id = ad_record["ad_id"]
        media_paths: list[str] = ad_record.get("media_paths") or []

        if not media_paths:
            return {
                "ad_id": ad_id,
                "ad_source": ad_record.get("ad_source"),
                "brand": ad_record.get("brand"),
                "ad_copy": ad_record.get("ad_copy"),
                "cta": ad_record.get("cta"),
                "is_text_only": True,
                "media_items": [],
                "analysis_status": "text_only",
                "cached": False,
                "gemini_observation": None,
                "usage": {"model": None, "calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "error": None,
            }

        want_bytes = bool(use_gemini and self.analyzer.is_available)
        media_items: list[dict] = []
        for rel_path in media_paths:
            lower = rel_path.lower()
            if lower.endswith(".mp4"):
                item = inspect_video_file(
                    media_path=rel_path,
                    dataset_dir=self.dataset_dir,
                    video_segments=video_segments,
                    include_bytes=want_bytes,
                )
            elif lower.endswith((".jpg", ".jpeg", ".png")):
                item = inspect_image_file(
                    media_path=rel_path,
                    dataset_dir=self.dataset_dir,
                    include_bytes=want_bytes,
                )
            else:
                item = {
                    "media_path": rel_path,
                    "media_type": "unknown",
                    "exists": (self.dataset_dir / rel_path).exists(),
                    "content_sha256": None,
                    "metadata": None,
                    "extracted_frames": [],
                    "error": f"Unsupported media format: {rel_path}",
                }
            media_items.append(item)

        existing_items = [m for m in media_items if m.get("exists")]
        missing_items = [m for m in media_items if not m.get("exists")]

        if not existing_items:
            return {
                "ad_id": ad_id,
                "ad_source": ad_record.get("ad_source"),
                "brand": ad_record.get("brand"),
                "ad_copy": ad_record.get("ad_copy"),
                "cta": ad_record.get("cta"),
                "is_text_only": False,
                "media_items": _strip_frame_bytes(media_items),
                "analysis_status": "missing_media",
                "cached": False,
                "gemini_observation": None,
                "usage": {"model": None, "calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "error": "; ".join(m["error"] for m in missing_items if m.get("error")),
            }

        segment_windows = (
            sorted((int(s["segment_start_ms"]), int(s["segment_end_ms"])) for s in video_segments)
            if video_segments
            else None
        )
        media_hashes = [
            (m["media_path"], m["content_sha256"] or "missing") for m in media_items
        ]
        cache_key = build_cache_key(
            ad_id=ad_id,
            media_hashes=media_hashes,
            segment_windows=segment_windows,
        )

        if use_gemini:
            cached_entry = self.cache.get(cache_key)
            if cached_entry is not None:
                return {
                    "ad_id": ad_id,
                    "ad_source": ad_record.get("ad_source"),
                    "brand": ad_record.get("brand"),
                    "ad_copy": ad_record.get("ad_copy"),
                    "cta": ad_record.get("cta"),
                    "is_text_only": False,
                    "media_items": _strip_frame_bytes(media_items),
                    "analysis_status": "inspected_with_gemini"
                    if not missing_items
                    else "partial_missing_media",
                    "cached": True,
                    "gemini_observation": cached_entry["observation"],
                    "usage": {
                        "model": cached_entry.get("model"),
                        "calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                    },
                    "error": None,
                }

        if not use_gemini or not self.analyzer.is_available:
            status = "local_metadata_only" if not missing_items else "partial_missing_media"
            err = (
                "GEMINI_API_KEY unavailable; local metadata and frames extracted without LLM visual inspection."
                if use_gemini and not self.analyzer.is_available
                else None
            )
            return {
                "ad_id": ad_id,
                "ad_source": ad_record.get("ad_source"),
                "brand": ad_record.get("brand"),
                "ad_copy": ad_record.get("ad_copy"),
                "cta": ad_record.get("cta"),
                "is_text_only": False,
                "media_items": _strip_frame_bytes(media_items),
                "analysis_status": status,
                "cached": False,
                "gemini_observation": None,
                "usage": {"model": None, "calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "error": err,
            }

        res = self.analyzer.analyze_media(
            ad_id=ad_id,
            ad_copy=ad_record.get("ad_copy"),
            cta=ad_record.get("cta"),
            media_items=media_items,
        )
        if res["status"] == "inspected_with_gemini" and res["observation"] is not None:
            self.cache.set(
                cache_key,
                {
                    "ad_id": ad_id,
                    "media_hashes": media_hashes,
                    "segment_windows": segment_windows,
                    "model": res["usage"]["model"],
                    "observation": res["observation"],
                },
            )

        final_status = res["status"] if not missing_items else "partial_missing_media"
        return {
            "ad_id": ad_id,
            "ad_source": ad_record.get("ad_source"),
            "brand": ad_record.get("brand"),
            "ad_copy": ad_record.get("ad_copy"),
            "cta": ad_record.get("cta"),
            "is_text_only": False,
            "media_items": _strip_frame_bytes(media_items),
            "analysis_status": final_status,
            "cached": False,
            "gemini_observation": res["observation"],
            "usage": res["usage"],
            "error": res["error"],
        }
