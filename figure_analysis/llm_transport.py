"""Shared building blocks for every vision-LLM call in the pipeline.

Both call paths -- the OpenAI-SDK structured client
(:mod:`figure_analysis.openai_client`, detailed analysis / paper synthesis) and
the ``requests``-based classify/triage helper (``legacy/figure_triage.py``) --
use these helpers so request construction, image encoding, JSON parsing,
retry back-off, connection reuse and token/latency accounting behave the same.

Nothing here is backend specific beyond what the OpenAI-compatible wire
format requires; vLLM / Qwen differences stay in the callers.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class TruncatedOutputError(RuntimeError):
    """The server stopped because of ``max_tokens`` (finish_reason=length).

    Never parsed or silently accepted: callers either retry with a larger
    budget or surface the failure (the figure is kept for a later retry).
    """

    def __init__(self, message: str, *, partial_text: str = "", max_tokens: int | None = None):
        super().__init__(message)
        self.partial_text = partial_text
        self.max_tokens = max_tokens


# --------------------------------------------------------------------------
# JSON parsing
# --------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", flags=re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def strip_json_fence(text: str) -> str:
    text = _THINK_RE.sub("", text).strip()
    fence = _FENCE_RE.match(text)
    if fence:
        return fence.group(1).strip()
    return text


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a model response into a JSON object (tolerates fences / prose)."""
    cleaned = strip_json_fence(text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise
        data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("Structured response JSON must be an object")
    return data


# --------------------------------------------------------------------------
# Retry policy
# --------------------------------------------------------------------------

RETRYABLE_HTTP_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})


def retry_wait_seconds(attempt: int, *, retry_after: float | None = None) -> float:
    """Exponential backoff (2^attempt, capped at 30 s) or Retry-After (capped 60 s)."""
    if retry_after is not None and retry_after > 0:
        return min(float(retry_after), 60.0)
    return min(2.0 ** attempt, 30.0)


def is_rate_limit_error(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status == 429:
        return True
    text = str(exc).lower()
    return "rate limit" in text or "error code: 429" in text


def is_transient_error(exc: BaseException) -> bool:
    """Network / server-side failures worth retrying with the *same* request."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    name = type(exc).__name__
    if name in {"APITimeoutError", "APIConnectionError", "InternalServerError",
                "RateLimitError", "Timeout", "ConnectTimeout", "ReadTimeout",
                "ConnectionError"}:
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    return isinstance(status, int) and status in RETRYABLE_HTTP_STATUS


# --------------------------------------------------------------------------
# HTTP connection reuse (requests path)
# --------------------------------------------------------------------------

_session_lock = threading.Lock()
_sessions: dict[str, Any] = {}


def shared_requests_session(base_url: str):
    """One pooled ``requests.Session`` per base URL (keep-alive across calls)."""
    import requests
    from requests.adapters import HTTPAdapter

    key = base_url.rstrip("/")
    with _session_lock:
        session = _sessions.get(key)
        if session is None:
            session = requests.Session()
            pool = max(4, int(os.environ.get("LLM_MAX_CONCURRENCY", "8") or 8) * 2)
            adapter = HTTPAdapter(pool_connections=pool, pool_maxsize=pool)
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            _sessions[key] = session
        return session


# --------------------------------------------------------------------------
# Image preparation (single encode, content hash, optional trim/downscale)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedImage:
    png_bytes: bytes
    width: int
    height: int
    source_width: int
    source_height: int
    sha256: str

    @property
    def b64(self) -> str:
        return base64.b64encode(self.png_bytes).decode("ascii")

    @property
    def data_url(self) -> str:
        return f"data:image/png;base64,{self.b64}"


def trim_uniform_border(arr: np.ndarray, *, threshold: int = 245, pad: int = 6) -> np.ndarray:
    """Crop near-white margins (PDF crops often carry large blank borders).

    Only pixels that are *all channels* >= ``threshold`` count as background,
    so faint axis labels / light curves are kept. ``pad`` px of margin remain.
    """
    if arr.ndim == 2:
        mask = arr < threshold
    else:
        mask = (arr[..., :3] < threshold).any(axis=-1)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return arr
    h, w = arr.shape[:2]
    y0, y1 = max(0, rows[0] - pad), min(h, rows[-1] + 1 + pad)
    x0, x1 = max(0, cols[0] - pad), min(w, cols[-1] + 1 + pad)
    if (y1 - y0) * (x1 - x0) >= 0.98 * h * w:
        return arr
    return arr[y0:y1, x0:x1]


def _load_rgb(image: np.ndarray | Path | str) -> np.ndarray:
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return np.asarray(im.convert("RGB"))
    return np.asarray(image)


def _encode(arr: np.ndarray, *, max_side: int | None, trim: bool) -> PreparedImage:
    src_h, src_w = arr.shape[:2]
    if trim:
        arr = trim_uniform_border(arr)
    h, w = arr.shape[:2]
    scale = 1.0 if not max_side else min(1.0, max_side / max(h, w))
    if scale < 1.0:
        nh, nw = int(h * scale), int(w * scale)
        im = Image.fromarray(arr).resize((nw, nh), Image.Resampling.LANCZOS)
    else:
        im = Image.fromarray(arr)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    data = buf.getvalue()
    return PreparedImage(
        png_bytes=data,
        width=im.width,
        height=im.height,
        source_width=src_w,
        source_height=src_h,
        sha256=hashlib.sha256(data).hexdigest(),
    )


class _ImageCache:
    """Small LRU of encoded images keyed by (path, mtime, size, options)."""

    def __init__(self, max_entries: int = 64) -> None:
        self._data: OrderedDict[tuple, PreparedImage] = OrderedDict()
        self._lock = threading.Lock()
        self.max_entries = max_entries
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple) -> PreparedImage | None:
        with self._lock:
            item = self._data.get(key)
            if item is not None:
                self._data.move_to_end(key)
                self.hits += 1
            else:
                self.misses += 1
            return item

    def put(self, key: tuple, value: PreparedImage) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.hits = self.misses = 0


IMAGE_CACHE = _ImageCache()


def prepare_image(
    image: np.ndarray | Path | str,
    *,
    max_side: int | None = 2048,
    trim_whitespace: bool = False,
) -> PreparedImage:
    """Encode an image for a vision request (PNG, RGB).

    With default arguments the PNG bytes are identical to the historical
    ``OpenAIVisionClient.encode_image`` output. Path inputs are memoised so a
    repair / truncation retry does not decode + re-encode the file again.
    """
    key = None
    if isinstance(image, (str, Path)):
        path = Path(image)
        try:
            st = path.stat()
            key = (str(path.resolve()), st.st_mtime_ns, st.st_size, max_side, trim_whitespace)
        except OSError:
            key = None
        if key is not None:
            cached = IMAGE_CACHE.get(key)
            if cached is not None:
                return cached
    prepared = _encode(_load_rgb(image), max_side=max_side, trim=trim_whitespace)
    if key is not None:
        IMAGE_CACHE.put(key, prepared)
    return prepared


# --------------------------------------------------------------------------
# Per-call accounting + optional JSONL trace
# --------------------------------------------------------------------------


@dataclass
class CallRecord:
    """Timing and token accounting for one HTTP inference request."""

    stage: str = ""
    backend: str = ""
    model: str = ""
    api_style: str = ""
    started_at: float = field(default_factory=time.time)
    latency_s: float = 0.0
    ttft_s: Optional[float] = None
    queue_wait_s: float = 0.0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    max_tokens: Optional[int] = None
    response_format: str = ""
    attempt: int = 1
    image_count: int = 0
    image_bytes: int = 0
    image_pixels: int = 0
    output_chars: int = 0
    ok: bool = True
    error: str = ""
    tags: dict[str, Any] = field(default_factory=dict)

    @property
    def decode_tokens_per_s(self) -> Optional[float]:
        """Generation throughput; uses TTFT when streamed (excludes prefill)."""
        if not self.completion_tokens:
            return None
        if self.ttft_s is not None and self.latency_s > self.ttft_s:
            return max(0, self.completion_tokens - 1) / (self.latency_s - self.ttft_s)
        return self.completion_tokens / self.latency_s if self.latency_s > 0 else None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["decode_tokens_per_s"] = self.decode_tokens_per_s
        return payload


class CallTrace:
    """Thread-safe sink for :class:`CallRecord` (in memory + optional JSONL)."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else None
        self.records: list[CallRecord] = []
        self._lock = threading.Lock()
        self.context: dict[str, Any] = {}

    def add(self, record: CallRecord) -> None:
        if self.context:
            merged = dict(self.context)
            merged.update(record.tags)
            record.tags = merged
        with self._lock:
            self.records.append(record)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    def totals(self) -> dict[str, Any]:
        with self._lock:
            recs = list(self.records)
        out: dict[str, Any] = {}
        for rec in recs:
            bucket = out.setdefault(rec.stage or "other", {
                "requests": 0, "failed": 0, "prompt_tokens": 0,
                "completion_tokens": 0, "latency_s": 0.0, "truncated": 0,
            })
            bucket["requests"] += 1
            bucket["failed"] += 0 if rec.ok else 1
            bucket["prompt_tokens"] += rec.prompt_tokens or 0
            bucket["completion_tokens"] += rec.completion_tokens or 0
            bucket["latency_s"] += rec.latency_s
            bucket["truncated"] += 1 if rec.finish_reason == "length" else 0
        return out


_trace_lock = threading.Lock()
_global_trace: CallTrace | None = None


def get_trace() -> CallTrace:
    """Process-wide trace; JSONL file when ``XRD_LLM_TRACE`` is set."""
    global _global_trace
    with _trace_lock:
        if _global_trace is None:
            _global_trace = CallTrace(os.environ.get("XRD_LLM_TRACE") or None)
        return _global_trace


def set_trace(trace: CallTrace | None) -> None:
    global _global_trace
    with _trace_lock:
        _global_trace = trace


def usage_tokens(usage: Any) -> tuple[Optional[int], Optional[int]]:
    """(prompt, completion) from SDK objects or plain dicts (Chat or Responses)."""
    if usage is None:
        return None, None

    def get(name: str) -> Optional[int]:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    prompt = get("prompt_tokens")
    completion = get("completion_tokens")
    if prompt is None:
        prompt = get("input_tokens")
    if completion is None:
        completion = get("output_tokens")
    return prompt, completion


def stable_hash(*parts: Any) -> str:
    """sha256 over JSON-serialised parts (used for content-addressed cache keys)."""
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, bytes):
            digest.update(part)
        else:
            digest.update(json.dumps(part, sort_keys=True, default=str).encode("utf-8"))
        digest.update(b"\x1f")
    return digest.hexdigest()
