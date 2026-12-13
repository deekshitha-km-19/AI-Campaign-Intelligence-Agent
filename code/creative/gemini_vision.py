"""Google Gen AI (google-genai) multimodal wrapper for ad creative inspection."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

_PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "YOUR_GEMINI_API_KEY"}
DEFAULT_MAX_RATE_LIMIT_RETRIES = 5
DEFAULT_MAX_PARSE_RETRIES = 2
DEFAULT_BASE_BACKOFF_SECONDS = 5.0
DEFAULT_TRANSIENT_BACKOFF_SECONDS = 2.0
DEFAULT_MAX_RETRY_DELAY_SECONDS = 90.0
DEFAULT_VISION_MAX_OUTPUT_TOKENS = 2048
DEFAULT_MAX_RATIONALE_CHARS = 3000
DEFAULT_THINKING_LEVEL = "MINIMAL"

_TRANSIENT_ERROR_NAMES = {
    "ReadError",
    "ReadTimeout",
    "ConnectError",
    "ConnectTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "RemoteProtocolError",
    "ServerError",
    "TimeoutError",
    "ConnectionError",
}
_TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_TRANSIENT_STATUS_STRINGS = {"INTERNAL", "UNAVAILABLE", "DEADLINE_EXCEEDED", "ABORTED"}
_PERMANENT_STATUS_CODES = {400, 401, 403, 404, 422}

_RETRY_IN_RE = re.compile(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"retryDelay['\"]?\s*:\s*['\"]?([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b", re.IGNORECASE)


class StructuredResponseFormatError(ValueError):
    """Raised when a structured Gemini response is truncated, repetitive, or malformed."""


def _parse_delay_value(raw: Any) -> float | None:
    """Parse a numeric or duration string (e.g. '50s', '1200ms', 50) into seconds."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if val >= 0 else None
    text = str(raw).strip()
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(ms|s)?", text, re.IGNORECASE)
    if not m:
        return None
    num = float(m.group(1))
    unit = (m.group(2) or "s").lower()
    return num / 1000.0 if unit == "ms" else num


def _find_retry_delay_in_obj(obj: Any) -> float | None:
    """Recursively locate a RetryInfo.retryDelay value inside structured error details."""
    if isinstance(obj, dict):
        if "retryDelay" in obj:
            parsed = _parse_delay_value(obj["retryDelay"])
            if parsed is not None:
                return parsed
        for v in obj.values():
            found = _find_retry_delay_in_obj(v)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_retry_delay_in_obj(item)
            if found is not None:
                return found
    return None


def _extract_error_code(exc: BaseException) -> int | None:
    """Extract numeric HTTP status code from a Gemini SDK or transport exception if present."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
        if isinstance(val, str) and val.isdigit():
            return int(val)
    return None


def is_rate_limit_error(exc: BaseException) -> bool:
    """Return True when exc represents a transient 429 RESOURCE_EXHAUSTED rate limit."""
    code = _extract_error_code(exc)
    status = str(getattr(exc, "status", "") or "").upper()
    msg_upper = str(exc).upper()
    is_429 = (
        code == 429
        or status == "RESOURCE_EXHAUSTED"
        or "429 RESOURCE_EXHAUSTED" in msg_upper
        or "RESOURCE_EXHAUSTED" in msg_upper
    )
    if not is_429:
        return False
    # Daily quota exhaustion will not recover within short backoff windows.
    if "PERDAY" in msg_upper or "REQUESTSPERDAY" in msg_upper:
        return False
    return True


def is_transient_api_error(exc: BaseException) -> bool:
    """Return True for retryable ReadError, ServerError, timeout, or HTTP 5xx errors (never auth/4xx)."""
    code = _extract_error_code(exc)
    if code is not None and code in _PERMANENT_STATUS_CODES:
        return False
    status = str(getattr(exc, "status", "") or "").upper()
    if status in {"INVALID_ARGUMENT", "UNAUTHENTICATED", "PERMISSION_DENIED", "NOT_FOUND"}:
        return False
    if code is not None and (code in _TRANSIENT_STATUS_CODES or 500 <= code < 600):
        return True
    if status in _TRANSIENT_STATUS_STRINGS:
        return True
    if type(exc).__name__ in _TRANSIENT_ERROR_NAMES:
        return True
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    return False


def is_retryable_api_error(exc: BaseException) -> bool:
    """Return True for transient 429 rate-limit or temporary network/5xx errors."""
    return is_rate_limit_error(exc) or is_transient_api_error(exc)


def extract_retry_delay_seconds(exc: BaseException) -> float | None:
    """Extract Gemini's suggested retryDelay in seconds from exception message or details."""
    msg = str(exc)
    m = _RETRY_IN_RE.search(msg)
    if m:
        num = float(m.group(1))
        return num / 1000.0 if m.group(2).lower() == "ms" else num

    details = getattr(exc, "details", None)
    if details is not None:
        found = _find_retry_delay_in_obj(details)
        if found is not None:
            return found

    m2 = _RETRY_DELAY_RE.search(msg)
    if m2:
        num = float(m2.group(1))
        return num / 1000.0 if m2.group(2).lower() == "ms" else num
    return None


def call_generate_content_with_retry(
    generate_fn: Callable[[], Any],
    *,
    max_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES,
    base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS,
    transient_backoff_seconds: float = DEFAULT_TRANSIENT_BACKOFF_SECONDS,
    max_delay_seconds: float = DEFAULT_MAX_RETRY_DELAY_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
    retry_stats: dict[str, int] | None = None,
) -> Any:
    """Execute a Gemini call with bounded backoff for 429 RetryInfo and transient network/5xx errors."""
    attempts = max(0, int(max_retries))
    for attempt in range(attempts + 1):
        try:
            return generate_fn()
        except Exception as exc:
            rate_limited = is_rate_limit_error(exc)
            transient = (not rate_limited) and is_transient_api_error(exc)
            if attempt >= attempts or not (rate_limited or transient):
                raise
            if retry_stats is not None:
                key = "rate_limit" if rate_limited else "transient"
                retry_stats[key] = retry_stats.get(key, 0) + 1
            if rate_limited:
                suggested = extract_retry_delay_seconds(exc)
                if suggested is not None:
                    buffer = 1.0 if suggested >= 1.0 else 0.0
                    delay = min(max_delay_seconds, max(0.0, suggested + buffer))
                else:
                    delay = min(max_delay_seconds, base_backoff_seconds * (2 ** attempt))
            else:
                delay = min(max_delay_seconds, transient_backoff_seconds * (2 ** attempt))
            sleep_fn(delay)
    raise RuntimeError("Unreachable retry state")


def _extract_json_object_text(raw_text: str) -> str:
    """Strip markdown fences or surrounding prose to isolate a complete balanced JSON object."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    raise json.JSONDecodeError("Incomplete JSON object in Gemini response", text, len(text))


def is_repetitive_or_oversized_text(
    text: str,
    *,
    max_chars: int = DEFAULT_MAX_RATIONALE_CHARS,
) -> bool:
    """Detect degenerate repetition loops or excessively long text in structured outputs."""
    if not text:
        return False
    if len(text) > max_chars:
        return True
    # Check repeated clauses/sentences of meaningful length (>= 25 chars)
    chunks = [c.strip().lower() for c in re.split(r"[.!?\n;]+", text) if len(c.strip()) >= 25]
    if len(chunks) >= 4:
        counts: dict[str, int] = {}
        for chunk in chunks:
            counts[chunk] = counts.get(chunk, 0) + 1
            if counts[chunk] >= 4:
                return True
    words = re.findall(r"\b\w+\b", text.lower())
    if len(words) >= 80 and (len(set(words)) / len(words)) < 0.22:
        return True
    return False


def clamp_text(text: str, max_chars: int = DEFAULT_MAX_RATIONALE_CHARS) -> str:
    """Safely trim text to at most max_chars without splitting mid-word when possible."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rstrip()
    last_space = clipped.rfind(" ")
    if last_space > max_chars // 2:
        clipped = clipped[:last_space].rstrip()
    return clipped + "..."


def _check_response_not_truncated(response: Any) -> None:
    """Raise StructuredResponseFormatError if Gemini stopped due to MAX_TOKENS truncation."""
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        finish = str(getattr(cand, "finish_reason", "") or "").upper()
        if "MAX_TOKENS" in finish or finish == "LENGTH":
            raise StructuredResponseFormatError(f"Truncated Gemini response (finish_reason={finish})")


def parse_structured_response(
    response: Any,
    schema_cls: type[BaseModel],
    *,
    max_rationale_chars: int = DEFAULT_MAX_RATIONALE_CHARS,
) -> dict:
    """Safely parse and validate a Gemini structured JSON response without accepting truncated/looping output."""
    _check_response_not_truncated(response)

    parsed_attr = getattr(response, "parsed", None)
    if parsed_attr is not None:
        if isinstance(parsed_attr, schema_cls):
            validated = parsed_attr.model_dump()
        else:
            validated = schema_cls.model_validate(parsed_attr).model_dump()
    else:
        raw_text = getattr(response, "text", None)
        if raw_text is None or not str(raw_text).strip():
            raise json.JSONDecodeError("Empty response text from Gemini", "", 0)

        text = str(raw_text).strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            candidate = _extract_json_object_text(text)
            parsed = json.loads(candidate)

        validated = schema_cls.model_validate(parsed).model_dump()

    rat = validated.get("rationale")
    if isinstance(rat, str) and is_repetitive_or_oversized_text(rat, max_chars=max_rationale_chars):
        raise StructuredResponseFormatError(
            f"Repetitive or oversized rationale ({len(rat)} chars; limit {max_rationale_chars})"
        )
    summary = validated.get("summary")
    if isinstance(summary, str) and is_repetitive_or_oversized_text(summary, max_chars=max_rationale_chars):
        raise StructuredResponseFormatError(
            f"Repetitive or oversized summary ({len(summary)} chars; limit {max_rationale_chars})"
        )
    return validated


def extract_usage_counts(response: Any) -> tuple[int, int, int]:
    """Extract (input_tokens, output_tokens, total_tokens) from a Gemini response."""
    um = getattr(response, "usage_metadata", None)
    in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
    tot_tok = int(getattr(um, "total_token_count", in_tok + out_tok) or (in_tok + out_tok))
    return in_tok, out_tok, tot_tok


def call_structured_gemini_with_retry(
    generate_fn: Callable[[], Any],
    schema_cls: type[BaseModel],
    *,
    max_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES,
    max_parse_retries: int = DEFAULT_MAX_PARSE_RETRIES,
    base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS,
    transient_backoff_seconds: float = DEFAULT_TRANSIENT_BACKOFF_SECONDS,
    max_delay_seconds: float = DEFAULT_MAX_RETRY_DELAY_SECONDS,
    max_rationale_chars: int = DEFAULT_MAX_RATIONALE_CHARS,
    sleep_fn: Callable[[float], None] = time.sleep,
    retry_stats: dict[str, int] | None = None,
) -> tuple[dict, dict[str, Any]]:
    """Call Gemini with 429/transient backoff plus bounded retries on truncated/malformed/looping JSON."""
    parse_attempts = max(0, int(max_parse_retries))
    stats = retry_stats if retry_stats is not None else {"rate_limit": 0, "transient": 0, "parse": 0}
    stats.setdefault("rate_limit", 0)
    stats.setdefault("transient", 0)
    stats.setdefault("parse", 0)
    total_in = 0
    total_out = 0
    total_tok = 0
    calls_made = 0

    for parse_attempt in range(parse_attempts + 1):
        response = call_generate_content_with_retry(
            generate_fn,
            max_retries=max_retries,
            base_backoff_seconds=base_backoff_seconds,
            transient_backoff_seconds=transient_backoff_seconds,
            max_delay_seconds=max_delay_seconds,
            sleep_fn=sleep_fn,
            retry_stats=stats,
        )
        calls_made += 1
        in_tok, out_tok, tot_tok = extract_usage_counts(response)
        total_in += in_tok
        total_out += out_tok
        total_tok += tot_tok
        try:
            validated = parse_structured_response(
                response,
                schema_cls,
                max_rationale_chars=max_rationale_chars,
            )
            total_retries = stats["rate_limit"] + stats["transient"] + stats["parse"]
            return validated, {
                "calls": calls_made,
                "input_tokens": total_in,
                "output_tokens": total_out,
                "total_tokens": total_tok,
                "retries": total_retries,
                "retry_breakdown": dict(stats),
            }
        except (json.JSONDecodeError, ValidationError, StructuredResponseFormatError):
            if parse_attempt >= parse_attempts:
                raise
            stats["parse"] += 1
    raise RuntimeError("Unreachable structured retry state")


class VisualCreativeObservation(BaseModel):
    """Structured multimodal observation returned by Gemini for an ad creative."""

    summary: str = Field(description="Concise factual summary of what is shown across the media.")
    visible_elements: list[str] = Field(
        default_factory=list,
        description="Key people, objects, products, settings, or scenes visible.",
    )
    on_screen_text: list[str] = Field(
        default_factory=list,
        description="Exact headlines, captions, addresses, or overlays visible in the media.",
    )
    cta_visual: str | None = Field(
        default=None,
        description="Call-to-action or next step shown in the visual if present.",
    )
    segment_notes: list[str] = Field(
        default_factory=list,
        description="Timestamped scene observations corresponding to supplied video frames.",
    )


def resolve_gemini_api_key(env_path: Path | None = None) -> str | None:
    """Resolve GEMINI_API_KEY from environment or .env without hardcoding secrets."""
    if env_path is not None and env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        default_env = Path(__file__).resolve().parents[1] / ".env"
        if default_env.exists():
            load_dotenv(dotenv_path=default_env, override=False)

    raw = (os.getenv("GEMINI_API_KEY") or "").strip()
    if raw in _PLACEHOLDER_KEYS:
        return None
    return raw


def build_thinking_config(
    thinking_level: str | None = None,
    *,
    include_thoughts: bool = False,
) -> Any | None:
    """Build a google-genai ThinkingConfig (default MINIMAL, include_thoughts=False)."""
    raw_level = (
        thinking_level
        if thinking_level is not None
        else (os.getenv("GEMINI_THINKING_LEVEL") or DEFAULT_THINKING_LEVEL)
    )
    level_str = str(raw_level or "").strip().upper()
    if not level_str or level_str in {"NONE", "OFF"}:
        return None
    if not hasattr(types, "ThinkingConfig") or not hasattr(types, "ThinkingLevel"):
        return None
    if not hasattr(types.ThinkingLevel, level_str):
        raise ValueError(f"Unsupported GEMINI_THINKING_LEVEL: {raw_level!r}")
    level_enum = getattr(types.ThinkingLevel, level_str)
    return types.ThinkingConfig(thinking_level=level_enum, include_thoughts=include_thoughts)


class GeminiVisionAnalyzer:
    """Optional Gemini multimodal client using the official google-genai SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        client: Any | None = None,
        env_path: Path | None = None,
        max_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES,
        max_parse_retries: int = DEFAULT_MAX_PARSE_RETRIES,
        max_output_tokens: int = DEFAULT_VISION_MAX_OUTPUT_TOKENS,
        thinking_level: str | None = None,
        include_thoughts: bool = False,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key if api_key is not None else resolve_gemini_api_key(env_path)
        if self.api_key in _PLACEHOLDER_KEYS:
            self.api_key = None
        self.model_name = model_name or os.getenv("GEMINI_MEDIA_MODEL") or "gemini-2.5-flash"
        self._client = client
        self.max_retries = max_retries
        self.max_parse_retries = max_parse_retries
        self.max_output_tokens = max_output_tokens
        self.thinking_level = thinking_level
        self.include_thoughts = include_thoughts
        self._sleep_fn = sleep_fn

    @property
    def is_available(self) -> bool:
        return self._client is not None or self.api_key is not None

    def _get_client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY is not configured.")
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def analyze_media(
        self,
        ad_id: str,
        ad_copy: str | None,
        cta: str | None,
        media_items: list[dict],
    ) -> dict:
        """Analyze extracted image/video frames using Gemini and return observation + token usage."""
        if not self.is_available:
            return {
                "status": "api_key_unavailable",
                "observation": None,
                "usage": {
                    "model": self.model_name,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                },
                "error": "GEMINI_API_KEY unavailable; skipped multimodal LLM inspection.",
            }

        parts: list[Any] = [
            (
                f"You are inspecting ad creative '{ad_id}'. "
                "Report ONLY directly observable visual details, on-screen text, timestamps, "
                "and layout. Do NOT invent unseen claims or performance numbers.\n"
                f"Ad copy: {ad_copy or '(none)'}\n"
                f"CTA: {cta or '(none)'}\n"
                f"Media items count: {len(media_items)}"
            )
        ]

        frame_count = 0
        for idx, item in enumerate(media_items, start=1):
            if not item.get("exists"):
                continue
            label = f"Asset {idx} ({item['media_type']}): {item['media_path']}"
            parts.append(label)
            for frame in item.get("extracted_frames", []):
                jpeg_bytes = frame.get("jpeg_bytes")
                if not jpeg_bytes:
                    continue
                if frame.get("timestamp_str") is not None:
                    win = f" [window {frame['segment_window']}]" if frame.get("segment_window") else ""
                    parts.append(f"Frame at {frame['timestamp_str']}{win}:")
                parts.append(types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"))
                frame_count += 1

        if frame_count == 0:
            return {
                "status": "no_visual_frames",
                "observation": None,
                "usage": {
                    "model": self.model_name,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                },
                "error": "No decoded image or video frames available for inspection.",
            }

        retry_stats: dict[str, int] = {"rate_limit": 0, "transient": 0, "parse": 0}
        thinking_cfg = build_thinking_config(
            self.thinking_level,
            include_thoughts=self.include_thoughts,
        )
        try:
            client = self._get_client()
            obs, usage_counts = call_structured_gemini_with_retry(
                lambda: client.models.generate_content(
                    model=self.model_name,
                    contents=parts,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=self.max_output_tokens,
                        thinking_config=thinking_cfg,
                        response_mime_type="application/json",
                        response_schema=VisualCreativeObservation,
                    ),
                ),
                VisualCreativeObservation,
                max_retries=self.max_retries,
                max_parse_retries=self.max_parse_retries,
                sleep_fn=self._sleep_fn,
                retry_stats=retry_stats,
            )
        except Exception as exc:
            total_retries = retry_stats["rate_limit"] + retry_stats["transient"] + retry_stats["parse"]
            err_msg = f"{type(exc).__name__}: {clamp_text(str(exc), 300)}"
            return {
                "status": "api_error",
                "observation": None,
                "usage": {
                    "model": self.model_name,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "retries": total_retries,
                    "retry_breakdown": dict(retry_stats),
                    "error": err_msg,
                },
                "error": err_msg,
            }

        return {
            "status": "inspected_with_gemini",
            "observation": obs,
            "usage": {
                "model": self.model_name,
                "calls": usage_counts["calls"],
                "input_tokens": usage_counts["input_tokens"],
                "output_tokens": usage_counts["output_tokens"],
                "total_tokens": usage_counts["total_tokens"],
                "retries": usage_counts["retries"],
                "retry_breakdown": usage_counts["retry_breakdown"],
            },
            "error": None,
        }
