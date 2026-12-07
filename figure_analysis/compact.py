"""Compact model-facing representation for detailed XRD figure analysis.

Why this exists
---------------
On a local, memory-bandwidth-bound server (e.g. a 27B model on a DGX Spark),
detailed analysis latency is dominated by autoregressive decoding: every
generated token costs ~0.2 s at ~4-5 tok/s. The baseline (v7) output asks the
model to emit *every* schema field for *every* curve -- most of them empty
(``"fwhm": null``, ``"lattice_parameters": []`` ...) -- usually pretty-printed.

The compact format ("c1") keeps exactly the same information but:

* uses short keys (documented in :data:`COMPACT_KEY_LEGEND`);
* omits empty / null fields entirely;
* is emitted as single-line JSON;
* asks for 2θ peaks with one decimal (the baseline post-processor already
  rounds to 0.1°, so no information is lost).

:func:`expand_compact` deterministically reconstructs a
:class:`~figure_analysis.schemas.FigureAnalysisPayload`, so the dataset JSON
(``analysis_to_dataset_dict``) is byte-for-byte the same shape as baseline.

Expansion is tolerant (accepts long baseline keys, numeric strings such as
``"28.4°"``, scalar-instead-of-list, ``"b"``/``"broad"``...), which removes
most schema-repair round trips that would otherwise cost another LLM call.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, Optional

from figure_analysis.schemas import FigureAnalysisPayload, LatticeParameters, XrdCurve

COMPACT_FORMAT_VERSION = "c1"

# Short key -> baseline field name (figure level and curve level).
FIGURE_KEYS = {
    "x": "is_xrd",
    "s": "sample",
    "r": "axis_range",  # [x_min, x_max]
    "c": "curves",
    "t": "trends",
    "f": "composition",
    "g": "space_group",
    "fw": "fwhm",
    "lp": "lattice_parameters",
    "pf": "profile_function",
}
CURVE_KEYS = {
    "l": "condition",
    "p": "peak_positions",
    "ph": "phases",
    "w": "peak_width",
    "f": "composition",
    "g": "space_group",
    "fw": "fwhm",
    "lp": "lattice_parameters",
    "pf": "profile_function",
}
LATTICE_KEYS = {
    "ph": "phase",
    "a": "a_A",
    "b": "b_A",
    "c": "c_A",
    "al": "alpha_deg",
    "be": "beta_deg",
    "ga": "gamma_deg",
    "v": "volume_A3",
    "g": "space_group",
}
_WIDTH_CODES = {"b": "broad", "m": "moderate", "n": "narrow"}

# Bounds used for guided decoding (json_schema mode) and for runaway detection.
# Generous relative to real figures; they only stop degenerate repetition.
MAX_CURVES = 24
MAX_PEAKS_PER_CURVE = 60
MAX_TRENDS = 6
MAX_LIST_ITEMS = 12

COMPACT_KEY_LEGEND = """\
KEYS (omit any key whose value would be null/empty):
x: 1 if the image contains an XRD pattern else 0
s: sample name
r: [x_min, x_max] visible 2θ axis range
c: curves, one per distinct experimental curve: \
{l: condition/label, p: [peak 2θ, ascending, 1 decimal], ph: [phases], \
w: peak width "b"|"m"|"n" (broad/moderate/narrow), f: [compositions], \
g: [space groups], fw: FWHM °2θ, lp: [lattice], pf: profile function}
t: [short trends]
f, g, fw, lp, pf at top level: values shared by the whole figure
lp item: {ph: phase, a, b, c (Å), al, be, ga (°), v (Å^3), g: space group}"""


COMPACT_SYSTEM_PROMPT = f"""\
You extract XRD metadata from one scientific figure plus its caption/context.
Output ONE line of minified JSON in the compact format below. No prose.

RULES
1. If the image has no X-ray diffraction pattern (micrograph, photo, map, \
schematic, table, other spectrum), output {{"x":0}} and nothing else.
2. Never invent. Every value must be visible in the figure or stated in the \
caption/context. Do not recall standard/reference peaks, phases, compositions, \
space groups, FWHM, lattice constants or profile functions from general knowledge.
3. Peaks (p): estimate 2θ of clearly visible, significant maxima from the x-axis \
(precision ~0.1-0.5°); use values stated in the text when given. Report major \
peaks only (ignore noise, baseline artifacts, reference sticks); merge peaks \
closer than ~0.4°. Keep all peaks inside r. Do not leave p empty just because \
values are not printed.
4. Phases (ph): only when identified by labels, legend, caption or text.
5. One curve entry per visually distinct experimental curve (use its label, \
treatment, temperature or sample name as l). Reference/database stick patterns \
are not curves.
6. w is a visual judgement. fw only when a numeric FWHM is printed/stated.
7. f, g: only explicitly stated formulas / space-group symbols (figure, caption \
or text); never inferred from a phase name. lp, pf: only when the caption/text \
reports them. Put a value on the curve it belongs to; use top level only for \
values shared by the whole figure; never repeat a value at both levels.
8. t: at most 3 short, directly visible comparisons (e.g. "peaks sharpen with \
temperature"); no mechanisms.

{COMPACT_KEY_LEGEND}

EXAMPLE
{{"x":1,"s":"TiO2","r":[10,80],"c":[{{"l":"400 °C","p":[25.3,37.8,48.0],\
"ph":["anatase"],"w":"b"}},{{"l":"800 °C","p":[25.3,27.4,36.1,48.0,54.3],\
"ph":["anatase","rutile"],"w":"n"}}],"t":["rutile peaks appear at 800 °C"]}}"""


_LATTICE_TEXT_RE = re.compile(
    r"(lattice\s+(parameter|constant)s?|unit[\s-]*cell|cell\s+(parameter|volume)"
    r"|\b[abc]\s*=\s*\d+(\.\d+)?\s*(Å|A\b|nm)|rietveld|refine)",
    re.IGNORECASE,
)
_PROFILE_TEXT_RE = re.compile(
    r"(pseudo[\s-]*voigt|voigt|gaussian|lorentzian|pearson\s*vii|profile\s+function"
    r"|peak\s+shape|thompson[\s-]*cox)",
    re.IGNORECASE,
)


def context_mentions_lattice_or_profile(*texts: Optional[str]) -> bool:
    """Cheap deterministic check used only for prompt *hints* (never gating output)."""
    blob = " ".join(t for t in texts if t)
    return bool(_LATTICE_TEXT_RE.search(blob) or _PROFILE_TEXT_RE.search(blob))


def build_compact_user_prompt(
    *,
    caption: Optional[str] = None,
    text: Optional[str] = None,
    figure_number: Optional[int] = None,
) -> str:
    """User turn for compact mode: context only, instructions live in the system prompt."""
    parts: list[str] = []
    if figure_number is not None:
        parts.append(f"Figure {figure_number}.")
    caption_clean = (caption or "").strip()
    text_clean = (text or "").strip()
    if caption_clean:
        parts.append(f"Caption: {caption_clean}")
    if text_clean and text_clean != caption_clean:
        parts.append(f"Context: {text_clean}")
    if not context_mentions_lattice_or_profile(caption_clean, text_clean):
        # Deterministic hint: nothing in the context looks like lattice
        # parameters or a profile function, so lp/pf are almost surely empty.
        parts.append("(Context reports no lattice parameters or profile function.)")
    parts.append("Return compact JSON.")
    return "\n".join(parts)


# --------------------------------------------------------------------------
# JSON schema for guided decoding (vLLM xgrammar / outlines, OpenAI non-strict)
# --------------------------------------------------------------------------


def _str_list(max_items: int = MAX_LIST_ITEMS) -> dict[str, Any]:
    return {"type": "array", "items": {"type": "string"}, "maxItems": max_items}


def _lattice_schema() -> dict[str, Any]:
    props: dict[str, Any] = {"ph": {"type": "string"}, "g": {"type": "string"}}
    for key in ("a", "b", "c", "al", "be", "ga", "v"):
        props[key] = {"type": "number"}
    return {"type": "object", "properties": props, "additionalProperties": False}


def compact_json_schema(*, bounded: bool = True) -> dict[str, Any]:
    """JSON schema of the compact format (all keys optional).

    ``bounded`` adds ``maxItems`` limits that stop degenerate repetition under
    guided decoding without constraining legitimate figures.
    """

    def arr(items: dict[str, Any], limit: int) -> dict[str, Any]:
        node: dict[str, Any] = {"type": "array", "items": items}
        if bounded:
            node["maxItems"] = limit
        return node

    lit = {
        "f": arr({"type": "string"}, MAX_LIST_ITEMS),
        "g": arr({"type": "string"}, MAX_LIST_ITEMS),
        "fw": {"type": "number"},
        "lp": arr(_lattice_schema(), MAX_LIST_ITEMS),
        "pf": {"type": "string"},
    }
    curve = {
        "type": "object",
        "properties": {
            "l": {"type": "string"},
            "p": arr({"type": "number"}, MAX_PEAKS_PER_CURVE),
            "ph": arr({"type": "string"}, MAX_LIST_ITEMS),
            "w": {"type": "string", "enum": ["b", "m", "n"]},
            **lit,
        },
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "x": {"type": "integer", "enum": [0, 1]},
            "s": {"type": "string"},
            "r": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
            },
            "c": arr(curve, MAX_CURVES),
            "t": arr({"type": "string"}, MAX_TRENDS),
            **lit,
        },
        "required": ["x"],
        "additionalProperties": False,
    }


# --------------------------------------------------------------------------
# Deterministic expansion
# --------------------------------------------------------------------------

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _to_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    match = _NUM_RE.search(str(value))
    return float(match.group(0)) if match else None


def _to_float_list(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, (int, float, str)) and not isinstance(value, bool):
        if isinstance(value, str) and ("," in value or " " in value.strip()):
            return [float(m) for m in _NUM_RE.findall(value)]
        value = [value]
    out: list[float] = []
    if isinstance(value, Iterable):
        for item in value:
            if isinstance(item, dict):  # {"position": 28.4} style
                item = item.get("position_2theta", item.get("position", item.get("p")))
            f = _to_float(item)
            if f is not None:
                out.append(f)
    return out


def _to_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _to_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        value = [value]
    out: list[str] = []
    for item in value:
        text = _to_str(item)
        if text is not None and text not in out:
            out.append(text)
    return out


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "y", "t"}


def _pick(src: dict[str, Any], short: str, long: str) -> Any:
    if short in src:
        return src[short]
    return src.get(long)


def _expand_width(value: Any) -> Optional[str]:
    text = _to_str(value)
    if text is None:
        return None
    return _WIDTH_CODES.get(text.lower(), text)


def _expand_lattice(raw: Any) -> list[LatticeParameters]:
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out: list[LatticeParameters] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        kwargs: dict[str, Any] = {}
        for short, long in LATTICE_KEYS.items():
            value = _pick(item, short, long)
            if long in {"phase", "space_group"}:
                kwargs[long] = _to_str(value)
            else:
                kwargs[long] = _to_float(value)
        out.append(LatticeParameters(**kwargs))
    return out


def _expand_literature(src: dict[str, Any]) -> dict[str, Any]:
    return {
        "composition": _to_str_list(_pick(src, "f", "composition")),
        "space_group": _to_str_list(_pick(src, "g", "space_group")),
        "fwhm": _to_float(_pick(src, "fw", "fwhm")),
        "lattice_parameters": _expand_lattice(_pick(src, "lp", "lattice_parameters")),
        "profile_function": _to_str(_pick(src, "pf", "profile_function")),
    }


def _expand_curve(raw: Any) -> Optional[XrdCurve]:
    if not isinstance(raw, dict):
        return None
    return XrdCurve(
        condition=_to_str(_pick(raw, "l", "condition") or raw.get("label")),
        peak_positions=_to_float_list(_pick(raw, "p", "peak_positions") or raw.get("peaks")),
        phases=_to_str_list(_pick(raw, "ph", "phases")),
        peak_width=_expand_width(_pick(raw, "w", "peak_width")),
        **_expand_literature(raw),
    )


def expand_compact(raw: dict[str, Any]) -> FigureAnalysisPayload:
    """Reconstruct the full baseline payload from a compact (or baseline) dict."""
    if not isinstance(raw, dict):
        raise TypeError(f"compact payload must be an object, got {type(raw).__name__}")
    is_xrd = _to_bool(_pick(raw, "x", "is_xrd"))
    if not is_xrd:
        return FigureAnalysisPayload(is_xrd=False)

    x_min = x_max = None
    axis = raw.get("r")
    if isinstance(axis, (list, tuple)) and len(axis) >= 2:
        x_min, x_max = _to_float(axis[0]), _to_float(axis[1])
    else:
        x_min, x_max = _to_float(raw.get("x_min")), _to_float(raw.get("x_max"))
    if x_min is not None and x_max is not None and x_min > x_max:
        x_min, x_max = x_max, x_min

    curves_raw = _pick(raw, "c", "curves") or []
    if isinstance(curves_raw, dict):
        curves_raw = [curves_raw]
    curves = [c for c in (_expand_curve(item) for item in curves_raw) if c is not None]

    return FigureAnalysisPayload(
        is_xrd=True,
        sample=_to_str(_pick(raw, "s", "sample")),
        curves=curves,
        trends=_to_str_list(_pick(raw, "t", "trends")),
        x_min=x_min,
        x_max=x_max,
        **_expand_literature(raw),
    )


def compress_payload(payload: FigureAnalysisPayload) -> dict[str, Any]:
    """Inverse of :func:`expand_compact` (used by tests, mocks and token studies)."""
    if not payload.is_xrd:
        return {"x": 0}

    def lit(obj: Any) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if obj.composition:
            out["f"] = list(obj.composition)
        if obj.space_group:
            out["g"] = list(obj.space_group)
        if obj.fwhm is not None:
            out["fw"] = obj.fwhm
        if obj.lattice_parameters:
            items = []
            for lp in obj.lattice_parameters:
                item = {
                    short: getattr(lp, long)
                    for short, long in LATTICE_KEYS.items()
                    if getattr(lp, long) is not None
                }
                items.append(item)
            out["lp"] = items
        if obj.profile_function:
            out["pf"] = obj.profile_function
        return out

    width_codes = {v: k for k, v in _WIDTH_CODES.items()}
    out: dict[str, Any] = {"x": 1}
    if payload.sample:
        out["s"] = payload.sample
    if payload.x_min is not None and payload.x_max is not None:
        out["r"] = [payload.x_min, payload.x_max]
    curves = []
    for curve in payload.curves:
        item: dict[str, Any] = {}
        if curve.condition:
            item["l"] = curve.condition
        if curve.peak_positions:
            item["p"] = [round(float(p), 1) for p in curve.peak_positions]
        if curve.phases:
            item["ph"] = list(curve.phases)
        if curve.peak_width:
            item["w"] = width_codes.get(curve.peak_width, curve.peak_width)
        item.update(lit(curve))
        curves.append(item)
    if curves:
        out["c"] = curves
    if payload.trends:
        out["t"] = list(payload.trends)
    out.update(lit(payload))
    return out
