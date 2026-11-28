"""Runtime configuration for figure-analysis vision calls (OpenAI or Qwen)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from figure_analysis.llm_backend import (
    DEFAULT_OPENAI_ANALYSIS_MODEL,
    DEFAULT_OPENAI_TRIAGE_MODEL,
    ApiStyle,
    BackendName,
    resolve_endpoint,
    resolve_max_concurrency,
    resolve_max_retries,
    resolve_timeout_s,
)

# Task-specific defaults: expensive enrichment vs cheap classify/triage.
# When LLM_BACKEND=qwen these resolve to QWEN_MODEL instead.
DEFAULT_ANALYSIS_MODEL = DEFAULT_OPENAI_ANALYSIS_MODEL
DEFAULT_TRIAGE_MODEL = DEFAULT_OPENAI_TRIAGE_MODEL


def resolve_analysis_model(override: str | None = None) -> str:
    """Model for full scientific figure enrichment (structured vision)."""
    endpoint = resolve_endpoint()
    if (override or "").strip():
        return override.strip()
    return endpoint.analysis_model


def resolve_triage_model(override: str | None = None) -> str:
    """Model for XRD classification and layout/ClipDrop triage."""
    endpoint = resolve_endpoint()
    if (override or "").strip():
        return override.strip()
    return endpoint.triage_model


def env_flag(name: str, default: bool = False) -> bool:
    """Parse a truthy/falsey environment flag."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Config:
    """Vision-client configuration loaded from CLI / environment."""

    openai_api_key: str = ""
    model: str = DEFAULT_ANALYSIS_MODEL
    output_dir: Path = Path("outputs/run")
    cache_dir: Path = Path(".cache")
    use_cache: bool = True
    max_retries: int = 2
    debug: bool = False
    verbose: bool = True
    request_timeout_s: float = 120.0
    max_api_retries: int = 3
    temperature: float = 0.0
    backend: BackendName = "openai"
    base_url: str = "https://api.openai.com/v1"
    api_style: ApiStyle = "responses"
    max_concurrency: int = 8
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        endpoint = resolve_endpoint()
        model = overrides.pop("model", None)
        model = resolve_analysis_model(model)

        api_key = overrides.pop("openai_api_key", None)
        if api_key is None:
            api_key = endpoint.api_key

        backend = overrides.pop("backend", None) or endpoint.backend
        base_url = overrides.pop("base_url", None) or endpoint.base_url
        api_style = overrides.pop("api_style", None) or endpoint.api_style

        if "use_cache" not in overrides:
            overrides["use_cache"] = env_flag("OPENAI_USE_CACHE", True)
        if "request_timeout_s" not in overrides:
            overrides["request_timeout_s"] = resolve_timeout_s()
        if "max_api_retries" not in overrides:
            overrides["max_api_retries"] = resolve_max_retries()
        if "max_concurrency" not in overrides:
            overrides["max_concurrency"] = resolve_max_concurrency(backend)

        cache_dir = overrides.pop("cache_dir", None)
        if cache_dir is None:
            cache_dir = Path(os.environ.get("OPENAI_CACHE_DIR", ".cache"))
        return cls(
            openai_api_key=api_key,
            model=model,
            cache_dir=Path(cache_dir),
            backend=backend,
            base_url=base_url,
            api_style=api_style,
            **overrides,
        )

    def require_api_key(self) -> None:
        if self.backend == "qwen":
            # Local/tunneled servers commonly use a placeholder key.
            if not self.openai_api_key:
                self.openai_api_key = "EMPTY"
            return
        if not self.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Export it or place it in the environment. "
                "For a local Qwen server, set LLM_BACKEND=qwen and QWEN_BASE_URL instead."
            )
