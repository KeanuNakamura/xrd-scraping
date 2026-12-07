"""Detailed-analysis strategy settings (profiles + environment overrides).

Two profiles ship today:

``baseline`` (default)
    Exactly the v7 production behaviour: long system prompt, full schema
    embedded in the chat prompt, every field emitted, no ``max_tokens``,
    classify on every crop. Kept immutable so GPU A/B runs have a reference.

``optimized`` (experimental, opt-in until validated on GPU)
    Compact output format (``figure_analysis.compact``), short prompt, no
    embedded schema, bounded generation with one escalation on truncation,
    compact classify output, classify skipped when the caption clearly says
    XRD (the detailed call returns ``is_xrd`` itself), whitespace trimming.

Every individual knob can be overridden with an ``XRD_*`` environment
variable (see :data:`ENV_VARS`) or by passing fields to
:meth:`AnalysisSettings.resolve`. Nothing here talks to the network.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal, Optional

AnalysisMode = Literal["baseline", "compact"]
ResponseFormat = Literal["auto", "json_object", "json_schema", "none"]
ProfileName = Literal["baseline", "optimized"]

PROFILES: dict[str, dict[str, Any]] = {
    "baseline": dict(
        mode="baseline",
        response_format="auto",
        max_tokens=None,
        max_tokens_ceiling=None,
        image_max_side=2048,
        trim_whitespace=False,
        classify_compact=False,
        skip_classify_on_xrd_caption=False,
        stream=False,
    ),
    "optimized": dict(
        mode="compact",
        response_format="json_object",
        max_tokens=1536,
        max_tokens_ceiling=4096,
        image_max_side=2048,
        trim_whitespace=True,
        classify_compact=True,
        skip_classify_on_xrd_caption=True,
        stream=False,
    ),
}

# field name -> environment variable
ENV_VARS: dict[str, str] = {
    "mode": "XRD_ANALYSIS_MODE",
    "response_format": "XRD_RESPONSE_FORMAT",
    "max_tokens": "XRD_ANALYSIS_MAX_TOKENS",
    "max_tokens_ceiling": "XRD_ANALYSIS_MAX_TOKENS_CEILING",
    "image_max_side": "XRD_ANALYSIS_MAX_SIDE",
    "trim_whitespace": "XRD_TRIM_WHITESPACE",
    "classify_compact": "XRD_CLASSIFY_COMPACT",
    "skip_classify_on_xrd_caption": "XRD_SKIP_CLASSIFY_ON_XRD_CAPTION",
    "stream": "XRD_LLM_STREAM",
}

_BOOL_FIELDS = {"trim_whitespace", "classify_compact", "skip_classify_on_xrd_caption", "stream"}
_INT_FIELDS = {"max_tokens", "max_tokens_ceiling", "image_max_side"}


def _parse(field_name: str, raw: str) -> Any:
    raw = raw.strip()
    if field_name in _BOOL_FIELDS:
        return raw.lower() in {"1", "true", "yes", "on"}
    if field_name in _INT_FIELDS:
        if raw.lower() in {"", "0", "none", "off"}:
            return None
        return int(raw)
    return raw.lower()


@dataclass(frozen=True)
class AnalysisSettings:
    profile: str = "baseline"
    mode: AnalysisMode = "baseline"
    response_format: ResponseFormat = "auto"
    max_tokens: Optional[int] = None
    max_tokens_ceiling: Optional[int] = None
    image_max_side: Optional[int] = 2048
    trim_whitespace: bool = False
    classify_compact: bool = False
    skip_classify_on_xrd_caption: bool = False
    stream: bool = False

    @classmethod
    def resolve(cls, profile: str | None = None, **overrides: Any) -> "AnalysisSettings":
        """Profile defaults < environment variables < explicit overrides."""
        name = (profile or os.environ.get("XRD_ANALYSIS_PROFILE") or "baseline").strip().lower()
        if name not in PROFILES:
            raise ValueError(
                f"Unknown analysis profile {name!r}; expected one of {sorted(PROFILES)}"
            )
        values: dict[str, Any] = dict(PROFILES[name])
        for field_name, env in ENV_VARS.items():
            raw = os.environ.get(env)
            if raw is not None and raw.strip() != "":
                values[field_name] = _parse(field_name, raw)
        for key, value in overrides.items():
            if value is not None:
                values[key] = value
        settings = cls(profile=name, **values)
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.mode not in ("baseline", "compact"):
            raise ValueError(f"XRD_ANALYSIS_MODE must be baseline|compact, got {self.mode!r}")
        if self.response_format not in ("auto", "json_object", "json_schema", "none"):
            raise ValueError(
                "XRD_RESPONSE_FORMAT must be auto|json_object|json_schema|none, "
                f"got {self.response_format!r}"
            )
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

    def with_overrides(self, **changes: Any) -> "AnalysisSettings":
        return replace(self, **{k: v for k, v in changes.items() if v is not None})

    @property
    def analysis_prompt_version(self) -> str:
        """Resume/cache fingerprint component for the detailed-analysis prompt."""
        from figure_analysis.compact import COMPACT_FORMAT_VERSION
        from figure_analysis.versions import ANALYSIS_PROMPT_VERSION

        if self.mode == "baseline":
            return ANALYSIS_PROMPT_VERSION
        return f"{ANALYSIS_PROMPT_VERSION}+{COMPACT_FORMAT_VERSION}"

    def fingerprint(self) -> dict[str, Any]:
        """Settings that change model *outputs* (used in cache keys)."""
        data = asdict(self)
        data.pop("profile", None)
        data.pop("stream", None)  # transport detail; identical outputs
        data.pop("skip_classify_on_xrd_caption", None)  # gate policy, not the call
        data.pop("classify_compact", None)
        return data
