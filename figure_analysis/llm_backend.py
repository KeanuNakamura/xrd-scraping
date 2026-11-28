"""Configurable LLM inference backend (OpenAI API or local Qwen via OpenAI-compatible HTTP).

This module resolves endpoint settings only. Pipeline stages, prompts, and
schemas remain unchanged; callers keep using the same parsers and Pydantic models.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

BackendName = Literal["openai", "qwen"]
ApiStyle = Literal["responses", "chat_completions"]

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_QWEN_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_QWEN_MODEL = "Qwen/Qwen3.5-27B"
DEFAULT_QWEN_API_KEY = "EMPTY"
DEFAULT_OPENAI_ANALYSIS_MODEL = "gpt-4.1"
DEFAULT_OPENAI_TRIAGE_MODEL = "gpt-4.1-mini"
DEFAULT_TIMEOUT_S = 300.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_QWEN_MAX_CONCURRENCY = 1
DEFAULT_OPENAI_MAX_CONCURRENCY = 8

_concurrency_lock = threading.Lock()
_concurrency_semaphore: threading.Semaphore | None = None
_concurrency_limit: int | None = None


@dataclass(frozen=True)
class LLMEndpoint:
    """Resolved connection settings for one inference request."""

    backend: BackendName
    base_url: str
    api_key: str
    analysis_model: str
    triage_model: str
    timeout_s: float
    max_retries: int
    max_concurrency: int
    api_style: ApiStyle

    @property
    def model(self) -> str:
        """Default model for structured analysis / enrichment."""
        return self.analysis_model


def resolve_backend(override: str | None = None) -> BackendName:
    """Select inference backend.

    Preference order:
    1. Explicit ``override`` or ``LLM_BACKEND``
    2. ``qwen`` when ``QWEN_BASE_URL`` is set (local server intended)
    3. ``openai`` (legacy default)
    """
    raw = (override or os.environ.get("LLM_BACKEND") or "").strip().lower()
    if raw in {"openai", "qwen"}:
        return raw  # type: ignore[return-value]
    if raw:
        raise ValueError(
            f"Invalid LLM_BACKEND={raw!r}; expected 'openai' or 'qwen'."
        )
    if (os.environ.get("QWEN_BASE_URL") or "").strip():
        return "qwen"
    return "openai"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def resolve_timeout_s() -> float:
    return _env_float(
        "LLM_TIMEOUT",
        _env_float("OPENAI_TIMEOUT", DEFAULT_TIMEOUT_S),
    )


def resolve_max_retries() -> int:
    return max(
        1,
        _env_int(
            "LLM_MAX_RETRIES",
            _env_int("OPENAI_MAX_RETRIES", DEFAULT_MAX_RETRIES),
        ),
    )


def resolve_max_concurrency(backend: BackendName | None = None) -> int:
    backend = backend or resolve_backend()
    default = (
        DEFAULT_QWEN_MAX_CONCURRENCY
        if backend == "qwen"
        else DEFAULT_OPENAI_MAX_CONCURRENCY
    )
    return max(1, _env_int("LLM_MAX_CONCURRENCY", default))


def resolve_analysis_model_for_backend(
    backend: BackendName,
    override: str | None = None,
) -> str:
    if (override or "").strip():
        return override.strip()
    if backend == "qwen":
        return (
            os.environ.get("QWEN_MODEL", "").strip()
            or os.environ.get("OPENAI_ANALYSIS_MODEL", "").strip()
            or os.environ.get("OPENAI_MODEL", "").strip()
            or DEFAULT_QWEN_MODEL
        )
    return (
        os.environ.get("OPENAI_ANALYSIS_MODEL", "").strip()
        or os.environ.get("OPENAI_MODEL", "").strip()
        or DEFAULT_OPENAI_ANALYSIS_MODEL
    )


def resolve_triage_model_for_backend(
    backend: BackendName,
    override: str | None = None,
) -> str:
    if (override or "").strip():
        return override.strip()
    if backend == "qwen":
        # Same local checkpoint serves classify/triage and enrichment.
        return (
            os.environ.get("QWEN_TRIAGE_MODEL", "").strip()
            or os.environ.get("QWEN_MODEL", "").strip()
            or os.environ.get("OPENAI_TRIAGE_MODEL", "").strip()
            or DEFAULT_QWEN_MODEL
        )
    return (
        os.environ.get("OPENAI_TRIAGE_MODEL", "").strip()
        or DEFAULT_OPENAI_TRIAGE_MODEL
    )


def resolve_endpoint(*, backend: BackendName | None = None) -> LLMEndpoint:
    """Resolve API base URL, key, models, and transport style for the active backend."""
    chosen = backend or resolve_backend()
    timeout_s = resolve_timeout_s()
    max_retries = resolve_max_retries()
    max_concurrency = resolve_max_concurrency(chosen)

    if chosen == "qwen":
        base_url = (
            os.environ.get("QWEN_BASE_URL", "").strip()
            or os.environ.get("OPENAI_BASE_URL", "").strip()
            or DEFAULT_QWEN_BASE_URL
        ).rstrip("/")
        api_key = (
            os.environ.get("QWEN_API_KEY", "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
            or DEFAULT_QWEN_API_KEY
        )
        return LLMEndpoint(
            backend="qwen",
            base_url=base_url,
            api_key=api_key,
            analysis_model=resolve_analysis_model_for_backend("qwen"),
            triage_model=resolve_triage_model_for_backend("qwen"),
            timeout_s=timeout_s,
            max_retries=max_retries,
            max_concurrency=max_concurrency,
            api_style="chat_completions",
        )

    base_url = (
        os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_OPENAI_BASE_URL
    ).rstrip("/")
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    return LLMEndpoint(
        backend="openai",
        base_url=base_url,
        api_key=api_key,
        analysis_model=resolve_analysis_model_for_backend("openai"),
        triage_model=resolve_triage_model_for_backend("openai"),
        timeout_s=timeout_s,
        max_retries=max_retries,
        max_concurrency=max_concurrency,
        # Official OpenAI path keeps the existing Responses + strict schema client.
        # Non-default OPENAI_BASE_URL (proxies / compatible servers) uses chat.
        api_style=(
            "responses"
            if base_url.rstrip("/") == DEFAULT_OPENAI_BASE_URL.rstrip("/")
            else "chat_completions"
        ),
    )


def resolve_chat_connection(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    purpose: Literal["analysis", "triage", "agent"] = "triage",
) -> tuple[str, str, str]:
    """Resolve (api_key, base_url, model) for Chat Completions call sites.

    Explicit kwargs always win. Otherwise the active ``LLM_BACKEND`` endpoint
    supplies defaults so classify / triage / agent / panel-locator share one
    Qwen or OpenAI configuration.
    """
    endpoint = resolve_endpoint()
    key = (api_key or "").strip() or endpoint.api_key
    url = (base_url or "").strip().rstrip("/") or endpoint.base_url
    if (model or "").strip():
        model_name = model.strip()
    elif purpose == "analysis":
        model_name = endpoint.analysis_model
    else:
        model_name = endpoint.triage_model
    return key, url, model_name


def inference_concurrency_semaphore() -> threading.Semaphore:
    """Process-wide gate so all stages share one Qwen concurrency budget."""
    global _concurrency_semaphore, _concurrency_limit
    limit = resolve_max_concurrency()
    with _concurrency_lock:
        if _concurrency_semaphore is None or _concurrency_limit != limit:
            _concurrency_semaphore = threading.Semaphore(limit)
            _concurrency_limit = limit
            logger.debug("LLM concurrency semaphore set to %d", limit)
        return _concurrency_semaphore


def reset_concurrency_semaphore_for_tests() -> None:
    """Clear the process-wide semaphore (unit tests only)."""
    global _concurrency_semaphore, _concurrency_limit
    with _concurrency_lock:
        _concurrency_semaphore = None
        _concurrency_limit = None
