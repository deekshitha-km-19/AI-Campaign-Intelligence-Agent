"""Comprehensive pytest suite for Step 4 multimodal creative inspector and cache."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from creative import (  # noqa: E402
    CreativeCache,
    CreativeInspector,
    GeminiVisionAnalyzer,
    build_thinking_config,
    inspect_image_file,
    inspect_video_file,
    resolve_gemini_api_key,
)
from tools import DatasetPaths, get_ad, get_video_segment_metrics  # noqa: E402


class _FakeModels:
    def __init__(self) -> None:
        self.call_count = 0
        self.last_parts_len = 0

    def generate_content(self, model: str, contents: list, config: object) -> SimpleNamespace:
        self.call_count += 1
        self.last_parts_len = len(contents)
        payload = {
            "summary": "Mocked visual summary for verified test frames.",
            "visible_elements": ["phone screen", "coffee cup"],
            "on_screen_text": ["Order ahead in the app"],
            "cta_visual": "Install Now",
            "segment_notes": ["00:03–00:04 shows the phone order screen"],
        }
        return SimpleNamespace(
            text=json.dumps(payload),
            usage_metadata=SimpleNamespace(
                prompt_token_count=120,
                candidates_token_count=45,
                total_token_count=165,
            ),
        )


class _FakeGenAIClient:
    def __init__(self) -> None:
        self.models = _FakeModels()


def test_single_image_and_carousel_inspection(tmp_path: Path) -> None:
    paths = DatasetPaths()
    # Single JPG ad (ad_28 AT&T)
    ad28 = get_ad("ad_28", paths=paths)
    assert ad28 is not None
    img_info = inspect_image_file(ad28["media_paths"][0], paths.dataset_dir)
    assert img_info["exists"] is True
    assert img_info["media_type"] == "image"
    assert img_info["media_path"] == ad28["media_paths"][0]
    assert img_info["content_sha256"]
    assert img_info["metadata"]["width"] > 0
    assert img_info["metadata"]["height"] > 0

    # Carousel ad (ad_104 CHAGEE 3 images) without API key
    ad104 = get_ad("ad_104", paths=paths)
    assert ad104 is not None
    inspector = CreativeInspector(
        dataset_dir=paths.dataset_dir,
        cache=CreativeCache(tmp_path / "cache.json"),
        analyzer=GeminiVisionAnalyzer(api_key="", env_path=tmp_path / "missing.env"),
    )
    report = inspector.inspect_ad(ad104, use_gemini=True)
    assert len(report["media_items"]) == 3
    assert all(m["exists"] and m["media_type"] == "image" for m in report["media_items"])
    assert report["analysis_status"] == "local_metadata_only"
    assert report["gemini_observation"] is None
    assert report["usage"]["calls"] == 0


def test_video_metadata_and_segment_aligned_frames(tmp_path: Path) -> None:
    paths = DatasetPaths()
    ad13 = get_ad("ad_13", paths=paths)
    assert ad13 is not None
    segments = get_video_segment_metrics("delivery_520", as_of="2026-06-15")
    assert len(segments) == 4

    # Default representative frames (without segments)
    vid_default = inspect_video_file(ad13["media_paths"][0], paths.dataset_dir)
    assert vid_default["exists"] is True
    assert vid_default["metadata"]["width"] == 360
    assert vid_default["metadata"]["height"] == 640
    assert vid_default["metadata"]["fps"] == 30.0
    assert vid_default["metadata"]["duration_sec"] == 10.0
    assert len(vid_default["extracted_frames"]) == 3

    # Segment-aligned frames (with video_segment_metrics)
    vid_aligned = inspect_video_file(
        ad13["media_paths"][0],
        paths.dataset_dir,
        video_segments=segments,
        include_bytes=True,
    )
    assert len(vid_aligned["extracted_frames"]) == 4
    assert [f["segment_report_id"] for f in vid_aligned["extracted_frames"]] == [
        s["segment_report_id"] for s in segments
    ]
    assert all("jpeg_bytes" in f and len(f["jpeg_bytes"]) > 0 for f in vid_aligned["extracted_frames"])
    assert vid_aligned["extracted_frames"][1]["segment_window"] == "00:03–00:04"


def test_unavailable_api_key_and_text_only_and_missing_media(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    assert resolve_gemini_api_key(env_path=tmp_path / "missing.env") is None

    paths = DatasetPaths()
    inspector = CreativeInspector(
        dataset_dir=paths.dataset_dir,
        cache=CreativeCache(tmp_path / "cache.json"),
        analyzer=GeminiVisionAnalyzer(api_key="", env_path=tmp_path / "missing.env"),
    )

    # Text-only ad
    ad12 = get_ad("ad_12", paths=paths)
    assert ad12 is not None
    rep_text = inspector.inspect_ad(ad12, use_gemini=True)
    assert rep_text["is_text_only"] is True
    assert rep_text["analysis_status"] == "text_only"
    assert rep_text["gemini_observation"] is None

    # Missing media ad
    fake_ad = {
        "ad_id": "ad_missing",
        "ad_source": "campaign",
        "brand": "Test",
        "ad_copy": "Copy",
        "cta": "Shop Now",
        "media_paths": ["media/does_not_exist.jpg"],
    }
    rep_missing = inspector.inspect_ad(fake_ad, use_gemini=True)
    assert rep_missing["analysis_status"] == "missing_media"
    assert rep_missing["media_items"][0]["exists"] is False
    assert rep_missing["gemini_observation"] is None


def test_gemini_inspection_and_content_hash_cache(tmp_path: Path) -> None:
    # Create a temporary image inside tmp_path (never touching dataset/)
    img_rel = "sample_creative.jpg"
    img_file = tmp_path / img_rel
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(img_file, format="JPEG")

    fake_client = _FakeGenAIClient()
    cache = CreativeCache(tmp_path / "media_cache.json")
    analyzer = GeminiVisionAnalyzer(client=fake_client, model_name="gemini-2.5-flash")
    inspector = CreativeInspector(dataset_dir=tmp_path, cache=cache, analyzer=analyzer)

    ad_rec = {
        "ad_id": "ad_temp",
        "ad_source": "campaign",
        "brand": "Temp",
        "ad_copy": "Try now",
        "cta": "Install Now",
        "media_paths": [img_rel],
    }

    # First run calls Gemini and caches observation
    r1 = inspector.inspect_ad(ad_rec, use_gemini=True)
    assert r1["analysis_status"] == "inspected_with_gemini"
    assert r1["cached"] is False
    assert r1["usage"]["calls"] == 1
    assert r1["usage"]["total_tokens"] == 165
    assert fake_client.models.call_count == 1

    # Second run with unchanged file hits cache and makes 0 Gemini calls
    r2 = inspector.inspect_ad(ad_rec, use_gemini=True)
    assert r2["analysis_status"] == "inspected_with_gemini"
    assert r2["cached"] is True
    assert r2["usage"]["calls"] == 0
    assert r2["gemini_observation"] == r1["gemini_observation"]
    assert fake_client.models.call_count == 1

    # Modifying the image file invalidates the content hash and calls Gemini again
    Image.new("RGB", (64, 64), color=(200, 100, 50)).save(img_file, format="JPEG")
    r3 = inspector.inspect_ad(ad_rec, use_gemini=True)
    assert r3["cached"] is False
    assert r3["usage"]["calls"] == 1
    assert fake_client.models.call_count == 2


class _RateLimitError(Exception):
    def __init__(self, message: str, code: int = 429, details: object = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = "RESOURCE_EXHAUSTED"
        self.details = details


def test_gemini_vision_retries_429_respecting_retry_delay_and_handles_exhaustion(tmp_path: Path) -> None:
    img_rel = "retry_creative.jpg"
    img_file = tmp_path / img_rel
    Image.new("RGB", (64, 64), color=(40, 80, 120)).save(img_file, format="JPEG")

    ad_rec = {
        "ad_id": "ad_retry",
        "ad_source": "campaign",
        "brand": "Test",
        "ad_copy": "Try now",
        "cta": "Install Now",
        "media_paths": [img_rel],
    }

    # 1. Succeeds after 429 with RetryInfo retryDelay
    class _RetryThenOkModels(_FakeModels):
        def generate_content(self, model: str, contents: list, config: object) -> SimpleNamespace:
            if self.call_count == 0:
                self.call_count += 1
                raise _RateLimitError(
                    "429 RESOURCE_EXHAUSTED. Please retry in 12.5s.",
                    details={"error": {"details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "12s"}]}},
                )
            return super().generate_content(model, contents, config)

    client_ok = SimpleNamespace(models=_RetryThenOkModels())
    sleeps_ok: list[float] = []
    cache = CreativeCache(tmp_path / "cache_retry.json")
    analyzer_ok = GeminiVisionAnalyzer(
        client=client_ok,
        model_name="gemini-3.5-flash-lite",
        max_retries=2,
        sleep_fn=sleeps_ok.append,
    )
    inspector_ok = CreativeInspector(dataset_dir=tmp_path, cache=cache, analyzer=analyzer_ok)
    res_ok = inspector_ok.inspect_ad(ad_rec, use_gemini=True)

    assert res_ok["analysis_status"] == "inspected_with_gemini"
    assert res_ok["usage"]["calls"] == 1
    assert client_ok.models.call_count == 2
    assert sleeps_ok == [13.5]

    # 2. Exhausted retries return safe api_error without crashing or caching
    class _Always429Models:
        def __init__(self) -> None:
            self.call_count = 0

        def generate_content(self, model: str, contents: list, config: object) -> SimpleNamespace:
            self.call_count += 1
            raise _RateLimitError("429 RESOURCE_EXHAUSTED", details=[{"retryDelay": "2s"}])

    client_fail = SimpleNamespace(models=_Always429Models())
    sleeps_fail: list[float] = []
    cache_fail = CreativeCache(tmp_path / "cache_fail.json")
    analyzer_fail = GeminiVisionAnalyzer(
        client=client_fail,
        model_name="gemini-3.5-flash-lite",
        max_retries=2,
        sleep_fn=sleeps_fail.append,
    )
    inspector_fail = CreativeInspector(dataset_dir=tmp_path, cache=cache_fail, analyzer=analyzer_fail)
    res_fail = inspector_fail.inspect_ad(ad_rec, use_gemini=True)

    assert res_fail["analysis_status"] == "api_error"
    assert res_fail["gemini_observation"] is None
    assert res_fail["usage"]["calls"] == 0
    assert "_RateLimitError" in (res_fail["error"] or "")
    assert client_fail.models.call_count == 3  # 1 initial + 2 retries
    assert sleeps_fail == [3.0, 3.0]
    assert len(cache_fail) == 0


def test_gemini_vision_retries_json_parse_error_and_handles_exhaustion(tmp_path: Path) -> None:
    img_rel = "parse_retry.jpg"
    Image.new("RGB", (64, 64), color=(80, 40, 20)).save(tmp_path / img_rel, format="JPEG")
    ad_rec = {
        "ad_id": "ad_parse",
        "ad_source": "campaign",
        "brand": "Test",
        "ad_copy": "Try now",
        "cta": "Install Now",
        "media_paths": [img_rel],
    }

    class _BadJsonThenOkModels(_FakeModels):
        def generate_content(self, model: str, contents: list, config: object) -> SimpleNamespace:
            if self.call_count == 0:
                self.call_count += 1
                return SimpleNamespace(text="{truncated")
            return super().generate_content(model, contents, config)

    analyzer = GeminiVisionAnalyzer(
        client=SimpleNamespace(models=_BadJsonThenOkModels()),
        model_name="gemini-3.5-flash-lite",
        max_parse_retries=1,
    )
    inspector = CreativeInspector(dataset_dir=tmp_path, cache=CreativeCache(tmp_path / "c_ok.json"), analyzer=analyzer)
    res = inspector.inspect_ad(ad_rec, use_gemini=True)
    assert res["analysis_status"] == "inspected_with_gemini"
    assert res["usage"]["calls"] == 2

    class _AlwaysBadJsonModels:
        def generate_content(self, **kwargs) -> SimpleNamespace:
            return SimpleNamespace(text="not-json")

    analyzer_fail = GeminiVisionAnalyzer(
        client=SimpleNamespace(models=_AlwaysBadJsonModels()),
        model_name="gemini-3.5-flash-lite",
        max_parse_retries=1,
    )
    inspector_fail = CreativeInspector(
        dataset_dir=tmp_path, cache=CreativeCache(tmp_path / "c_fail.json"), analyzer=analyzer_fail
    )
    res_fail = inspector_fail.inspect_ad(ad_rec, use_gemini=True)
    assert res_fail["analysis_status"] == "api_error"
    assert "JSONDecodeError" in (res_fail["error"] or "")


def test_gemini_vision_output_limits_truncation_and_transient_vs_permanent_errors(tmp_path: Path) -> None:
    img_rel = "limits_retry.jpg"
    Image.new("RGB", (64, 64), color=(20, 60, 100)).save(tmp_path / img_rel, format="JPEG")
    ad_rec = {
        "ad_id": "ad_limits",
        "ad_source": "campaign",
        "brand": "Test",
        "ad_copy": "Try now",
        "cta": "Install Now",
        "media_paths": [img_rel],
    }

    # 1. Truncated MAX_TOKENS and transient ServerError retry cleanly and pass max_output_tokens
    class _TransientAndTruncatedModels(_FakeModels):
        def __init__(self) -> None:
            super().__init__()
            self.attempts = 0
            self.configs: list[object] = []

        def generate_content(self, model: str, contents: list, config: object) -> SimpleNamespace:
            self.attempts += 1
            self.configs.append(config)
            if self.attempts == 1:
                class ServerError(Exception):
                    def __init__(self, msg: str) -> None:
                        super().__init__(msg)
                        self.code = 503
                raise ServerError("503 Service Unavailable")
            if self.attempts == 2:
                return SimpleNamespace(
                    text='{"summary": "cut off"}',
                    candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
                )
            return super().generate_content(model, contents, config)

    sleeps: list[float] = []
    models_ok = _TransientAndTruncatedModels()
    analyzer_ok = GeminiVisionAnalyzer(
        client=SimpleNamespace(models=models_ok),
        model_name="gemini-3.5-flash-lite",
        max_retries=2,
        max_parse_retries=1,
        max_output_tokens=1536,
        sleep_fn=sleeps.append,
    )
    res_ok = CreativeInspector(
        dataset_dir=tmp_path, cache=CreativeCache(tmp_path / "c_ok2.json"), analyzer=analyzer_ok
    ).inspect_ad(ad_rec, use_gemini=True)
    assert res_ok["analysis_status"] == "inspected_with_gemini"
    assert res_ok["usage"]["retries"] == 2
    assert res_ok["usage"]["retry_breakdown"] == {"rate_limit": 0, "transient": 1, "parse": 1}
    assert sleeps == [2.0]
    assert all(getattr(cfg, "max_output_tokens", None) == 1536 for cfg in models_ok.configs)

    # 2. Permanent 401/403 auth error is NOT retried
    class _Auth401Error(Exception):
        def __init__(self) -> None:
            super().__init__("401 UNAUTHENTICATED")
            self.code = 401
            self.status = "UNAUTHENTICATED"

    class _AuthFailModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **kwargs) -> SimpleNamespace:
            self.calls += 1
            raise _Auth401Error()

    auth_models = _AuthFailModels()
    analyzer_auth = GeminiVisionAnalyzer(
        client=SimpleNamespace(models=auth_models),
        model_name="gemini-3.5-flash-lite",
        max_retries=3,
        sleep_fn=sleeps.append,
    )
    res_auth = CreativeInspector(
        dataset_dir=tmp_path, cache=CreativeCache(tmp_path / "c_auth.json"), analyzer=analyzer_auth
    ).inspect_ad(ad_rec, use_gemini=True)
    assert res_auth["analysis_status"] == "api_error"
    assert auth_models.calls == 1
    assert res_auth["usage"]["retries"] == 0


def test_gemini_vision_thinking_config_defaults_and_overrides(tmp_path: Path, monkeypatch) -> None:
    from google.genai import types
    import pytest

    img_rel = "think.jpg"
    Image.new("RGB", (64, 64), color=(15, 25, 35)).save(tmp_path / img_rel, format="JPEG")
    ad_rec = {
        "ad_id": "ad_think",
        "ad_source": "campaign",
        "brand": "Test",
        "ad_copy": "Try now",
        "cta": "Install Now",
        "media_paths": [img_rel],
    }

    class _CaptureConfigModels(_FakeModels):
        def __init__(self) -> None:
            super().__init__()
            self.last_config = None

        def generate_content(self, model: str, contents: list, config: object) -> SimpleNamespace:
            self.last_config = config
            return super().generate_content(model, contents, config)

    models = _CaptureConfigModels()
    analyzer = GeminiVisionAnalyzer(client=SimpleNamespace(models=models), model_name="gemini-3.5-flash-lite")
    res = CreativeInspector(
        dataset_dir=tmp_path, cache=CreativeCache(tmp_path / "c_th.json"), analyzer=analyzer
    ).inspect_ad(ad_rec, use_gemini=True)
    assert res["analysis_status"] == "inspected_with_gemini"
    tc = getattr(models.last_config, "thinking_config", None)
    assert tc is not None
    assert tc.thinking_level == types.ThinkingLevel.MINIMAL
    assert tc.include_thoughts is False

    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "LOW")
    tc_env = build_thinking_config()
    assert tc_env is not None
    assert tc_env.thinking_level == types.ThinkingLevel.LOW
    assert tc_env.include_thoughts is False

    assert build_thinking_config("NONE") is None
    with pytest.raises(ValueError, match="Unsupported GEMINI_THINKING_LEVEL"):
        build_thinking_config("INVALID_LEVEL")
