"""Local read-only image and video metadata/frame extraction aligned with video segments."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
from PIL import Image

from .cache import compute_file_sha256


def format_timestamp_ms(ms: int) -> str:
    """Format milliseconds into MM:SS or MM:SS.d matching dataset timestamp style."""
    total_sec = max(0.0, float(ms) / 1000.0)
    minutes = int(total_sec // 60)
    rem = total_sec - minutes * 60
    if abs(rem - round(rem)) < 0.05:
        return f"{minutes:02d}:{int(round(rem)):02d}"
    return f"{minutes:02d}:{rem:04.1f}"


def format_window_ms(start_ms: int, end_ms: int) -> str:
    """Format a millisecond range as MM:SS–MM:SS."""
    return f"{format_timestamp_ms(start_ms)}–{format_timestamp_ms(end_ms)}"


def _encode_pil_to_jpeg(img: Image.Image, max_side: int = 1024, quality: int = 85) -> bytes:
    """Resize if oversized and encode PIL RGB image as JPEG bytes in memory."""
    rgb = img.convert("RGB")
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def inspect_image_file(
    media_path: str,
    dataset_dir: Path,
    include_bytes: bool = False,
) -> dict:
    """Inspect a local JPG/JPEG image and extract dimensions, format, hash, and optional bytes."""
    full_path = (dataset_dir / media_path).resolve()
    if not full_path.exists() or not full_path.is_file():
        return {
            "media_path": media_path,
            "media_type": "image",
            "exists": False,
            "content_sha256": None,
            "metadata": None,
            "extracted_frames": [],
            "error": f"Image file not found: {media_path}",
        }

    sha256 = compute_file_sha256(full_path)
    file_size = full_path.stat().st_size
    with Image.open(full_path) as im:
        width, height = im.size
        img_format = im.format
        mode = im.mode
        jpeg_bytes = _encode_pil_to_jpeg(im) if include_bytes else None

    frame_entry = {
        "timestamp_ms": None,
        "timestamp_str": None,
        "segment_report_id": None,
        "segment_window": None,
        "width": width,
        "height": height,
    }
    if include_bytes and jpeg_bytes is not None:
        frame_entry["jpeg_bytes"] = jpeg_bytes

    return {
        "media_path": media_path,
        "media_type": "image",
        "exists": True,
        "content_sha256": sha256,
        "metadata": {
            "width": width,
            "height": height,
            "format": img_format,
            "mode": mode,
            "file_size_bytes": file_size,
        },
        "extracted_frames": [frame_entry],
        "error": None,
    }


def _select_video_sample_targets(
    duration_ms: float,
    video_segments: list[dict] | None,
    default_frame_count: int,
    max_frames: int,
) -> list[dict]:
    """Choose minimal, non-redundant frame timestamps aligned to video_segment_metrics."""
    safe_max_ms = max(0, int(duration_ms) - 50) if duration_ms > 50 else 0
    targets: list[dict] = []

    if video_segments:
        ordered = sorted(video_segments, key=lambda s: (s["segment_start_ms"], s["segment_end_ms"]))
        for seg in ordered:
            start_ms = int(seg["segment_start_ms"])
            end_ms = int(seg["segment_end_ms"])
            clamped_end = min(end_ms, int(duration_ms)) if duration_ms > 0 else end_ms
            mid_ms = min(safe_max_ms, max(0, (start_ms + clamped_end) // 2))
            if any(abs(t["timestamp_ms"] - mid_ms) < 100 for t in targets):
                continue
            targets.append(
                {
                    "timestamp_ms": mid_ms,
                    "segment_report_id": seg.get("segment_report_id"),
                    "segment_window": format_window_ms(start_ms, end_ms),
                }
            )
            if len(targets) >= max_frames:
                break
        return targets

    if duration_ms <= 0 or default_frame_count <= 1:
        return [{"timestamp_ms": 0, "segment_report_id": None, "segment_window": None}]

    fractions = [0.05, 0.50, 0.85] if default_frame_count == 3 else [
        i / max(1, default_frame_count - 1) for i in range(default_frame_count)
    ]
    for frac in fractions[:max_frames]:
        ts = min(safe_max_ms, max(0, int(duration_ms * frac)))
        if not any(abs(t["timestamp_ms"] - ts) < 100 for t in targets):
            targets.append(
                {
                    "timestamp_ms": ts,
                    "segment_report_id": None,
                    "segment_window": None,
                }
            )
    return targets


def inspect_video_file(
    media_path: str,
    dataset_dir: Path,
    video_segments: list[dict] | None = None,
    default_frame_count: int = 3,
    max_frames: int = 8,
    include_bytes: bool = False,
) -> dict:
    """Inspect a local MP4 video and extract segment-aligned or representative frames."""
    full_path = (dataset_dir / media_path).resolve()
    if not full_path.exists() or not full_path.is_file():
        return {
            "media_path": media_path,
            "media_type": "video",
            "exists": False,
            "content_sha256": None,
            "metadata": None,
            "extracted_frames": [],
            "error": f"Video file not found: {media_path}",
        }

    sha256 = compute_file_sha256(full_path)
    file_size = full_path.stat().st_size

    cap = cv2.VideoCapture(str(full_path))
    if not cap.isOpened():
        cap.release()
        return {
            "media_path": media_path,
            "media_type": "video",
            "exists": True,
            "content_sha256": sha256,
            "metadata": {"file_size_bytes": file_size},
            "extracted_frames": [],
            "error": f"Failed to open video file: {media_path}",
        }

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_ms = (frame_count / fps) * 1000.0 if fps > 0 and frame_count > 0 else 0.0

        targets = _select_video_sample_targets(
            duration_ms=duration_ms,
            video_segments=video_segments,
            default_frame_count=default_frame_count,
            max_frames=max_frames,
        )

        extracted: list[dict] = []
        for tgt in targets:
            ts_ms = tgt["timestamp_ms"]
            if frame_count > 0 and fps > 0:
                frame_idx = min(frame_count - 1, max(0, int(round((ts_ms / 1000.0) * fps))))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            else:
                cap.set(cv2.CAP_PROP_POS_MSEC, float(ts_ms))

            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            entry = {
                "timestamp_ms": ts_ms,
                "timestamp_str": format_timestamp_ms(ts_ms),
                "segment_report_id": tgt["segment_report_id"],
                "segment_window": tgt["segment_window"],
                "width": width,
                "height": height,
            }
            if include_bytes:
                entry["jpeg_bytes"] = _encode_pil_to_jpeg(pil_img)
            extracted.append(entry)
    finally:
        cap.release()

    return {
        "media_path": media_path,
        "media_type": "video",
        "exists": True,
        "content_sha256": sha256,
        "metadata": {
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frame_count": frame_count,
            "duration_ms": round(duration_ms, 1),
            "duration_sec": round(duration_ms / 1000.0, 2),
            "file_size_bytes": file_size,
        },
        "extracted_frames": extracted,
        "error": None if extracted else "No frames could be decoded from video.",
    }
