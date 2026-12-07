"""Scientific scoring of detailed-analysis outputs.

Two kinds of comparison, never mixed up in reports:

* **ground truth** (:func:`score_against_truth`): prediction vs a reference
  whose correctness is known (synthetic-by-construction or human-verified);
* **agreement** (:func:`agreement`): optimized output vs baseline output --
  only says whether behaviour changed, not which one is right.

Peak matching
-------------
Predicted and true 2θ positions are matched one-to-one (greedy by distance,
which is optimal for 1-D sorted sets within a tolerance). Default tolerance
0.5° 2θ: visual estimates from a ~600-1000 px wide plot spanning ~70° are
quantised at roughly 0.1° per pixel, and line widths/peak widths add a few
pixels; 0.25° and 1.0° are reported as well. Recall counts only *significant*
true peaks (≥10 % of the curve max); a prediction matching a minor true peak
is not a false positive.

Curve association
-----------------
Predicted curves are assigned to true curves by the Hungarian algorithm on a
cost mixing label similarity and peak-set F1, so peaks attributed to the
wrong curve are penalised. Unmatched true curves contribute all their peaks
as misses; unmatched predicted curves contribute all their peaks as false
positives.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable, Optional

import numpy as np

DEFAULT_TOLERANCES = (0.25, 0.5, 1.0)
PRIMARY_TOLERANCE = 0.5


# --------------------------------------------------------------------------
# Normalisation helpers
# --------------------------------------------------------------------------


def norm_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    text = text.replace("°c", " c").replace("℃", " c").replace("°", " ")
    return re.sub(r"[^a-z0-9.+\-/]+", " ", text).strip()


def norm_formula(value: Any) -> str:
    return re.sub(r"[\s_{}$]", "", unicodedata.normalize("NFKC", str(value or ""))).lower()


def norm_space_group(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).replace("−", "-").replace("̄", "")
    return re.sub(r"[\s_{}$]", "", text).lower()


def label_similarity(a: Any, b: Any) -> float:
    """Token Jaccard similarity of normalised labels (1.0 when both empty)."""
    ta, tb = set(norm_text(a).split()), set(norm_text(b).split())
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# --------------------------------------------------------------------------
# Peaks
# --------------------------------------------------------------------------


def match_peaks(pred: Iterable[float], truth: Iterable[float], tol: float) -> list[tuple[float, float]]:
    """One-to-one matching within ``tol`` (greedy by ascending distance)."""
    p = sorted(float(x) for x in pred)
    t = sorted(float(x) for x in truth)
    pairs = sorted(
        ((abs(a - b), i, j) for i, a in enumerate(p) for j, b in enumerate(t) if abs(a - b) <= tol),
    )
    used_p: set[int] = set()
    used_t: set[int] = set()
    out = []
    for _, i, j in pairs:
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        out.append((p[i], t[j]))
    return out


def peak_counts(
    pred: list[float], sig: list[float], all_true: list[float], tol: float
) -> dict[str, float]:
    """TP/FP/FN with the significant/minor rule; mean abs error over TP."""
    tp_sig = match_peaks(pred, sig, tol)
    tp_any = match_peaks(pred, all_true, tol)
    tp = len(tp_sig)
    fp = len(pred) - len(tp_any)
    fn = len(sig) - tp
    err = [abs(a - b) for a, b in tp_any]
    return {"tp": tp, "fp": max(0, fp), "fn": max(0, fn), "abs_err_sum": float(sum(err)),
            "abs_err_n": len(err)}


def _prf(tp: float, fp: float, fn: float) -> dict[str, Optional[float]]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if precision is None or recall is None or precision + recall == 0:
        f1 = None if precision is None and recall is None else 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


# --------------------------------------------------------------------------
# Curve association
# --------------------------------------------------------------------------


def _assign(cost: np.ndarray) -> list[tuple[int, int]]:
    if cost.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(cost)
        return list(zip(rows.tolist(), cols.tolist()))
    except ImportError:  # pragma: no cover - scipy is a hard dependency
        out, used = [], set()
        for i in range(cost.shape[0]):
            j = min((j for j in range(cost.shape[1]) if j not in used),
                    key=lambda j: cost[i, j], default=None)
            if j is not None:
                used.add(j)
                out.append((i, j))
        return out


def _set_f1(pred: Iterable[str], truth: Iterable[str], norm) -> tuple[int, int, int]:
    p = {norm(x) for x in pred if str(x).strip()}
    t = {norm(x) for x in truth if str(x).strip()}
    return len(p & t), len(p - t), len(t - p)


def _collect(analysis: dict | None, key: str) -> list[str]:
    if not analysis:
        return []
    values = list(analysis.get(key) or [])
    for curve in analysis.get("curves") or []:
        values.extend(curve.get(key) or [])
    return values


def score_against_truth(
    analysis: dict | None,
    truth: dict,
    *,
    is_xrd_pred: Optional[bool] = None,
    tolerances: Iterable[float] = DEFAULT_TOLERANCES,
) -> dict[str, Any]:
    """Score one figure. ``analysis`` is the dataset dict (or None for non-XRD)."""
    pred_is_xrd = bool(analysis) if is_xrd_pred is None else bool(is_xrd_pred)
    out: dict[str, Any] = {
        "case_id": truth.get("case_id"),
        "category": truth.get("category"),
        "truth_is_xrd": bool(truth.get("is_xrd")),
        "pred_is_xrd": pred_is_xrd,
        "is_xrd_correct": pred_is_xrd == bool(truth.get("is_xrd")),
    }
    if not truth.get("is_xrd"):
        out["hallucinated_xrd"] = pred_is_xrd
        return out
    if not analysis:
        out["missed_xrd"] = True
        true_curves = truth.get("curves") or []
        for tol in tolerances:
            fn = sum(len(c["peaks_significant"]) for c in true_curves)
            out[f"peaks@{tol}"] = {"tp": 0, "fp": 0, "fn": fn, "abs_err_sum": 0.0, "abs_err_n": 0}
        out["curve_count_pred"] = 0
        out["curve_count_true"] = len(true_curves)
        return out

    pred_curves = list(analysis.get("curves") or [])
    true_curves = list(truth.get("curves") or [])
    out["curve_count_pred"] = len(pred_curves)
    out["curve_count_true"] = len(true_curves)
    out["curve_count_correct"] = len(pred_curves) == len(true_curves)

    # Association cost: 1 - (0.5*label_sim + 0.5*peak F1 @ primary tol)
    cost = np.ones((len(pred_curves), len(true_curves)))
    for i, pc in enumerate(pred_curves):
        for j, tc in enumerate(true_curves):
            c = peak_counts(pc.get("peak_positions") or [], tc["peaks_significant"],
                            tc["peaks_all"], PRIMARY_TOLERANCE)
            f1 = _prf(c["tp"], c["fp"], c["fn"])["f1"] or 0.0
            sim = label_similarity(pc.get("condition"), tc.get("label")) if tc.get("label") else 0.5
            cost[i, j] = 1.0 - (0.5 * sim + 0.5 * f1)
    pairs = _assign(cost)
    matched_pred = {i for i, _ in pairs}
    matched_true = {j for _, j in pairs}

    label_hits = sum(
        1 for i, j in pairs
        if true_curves[j].get("label")
        and label_similarity(pred_curves[i].get("condition"), true_curves[j]["label"]) >= 0.5
    )
    labelled_true = sum(1 for c in true_curves if c.get("label"))
    out["curve_label_accuracy"] = label_hits / labelled_true if labelled_true else None

    for tol in tolerances:
        agg = {"tp": 0, "fp": 0, "fn": 0, "abs_err_sum": 0.0, "abs_err_n": 0}
        for i, j in pairs:
            c = peak_counts(pred_curves[i].get("peak_positions") or [],
                            true_curves[j]["peaks_significant"], true_curves[j]["peaks_all"], tol)
            for k in agg:
                agg[k] += c[k]
        for i, pc in enumerate(pred_curves):
            if i not in matched_pred:
                agg["fp"] += len(pc.get("peak_positions") or [])
        for j, tc in enumerate(true_curves):
            if j not in matched_true:
                agg["fn"] += len(tc["peaks_significant"])
        out[f"peaks@{tol}"] = agg

    # Literature / identity fields: set-level, figure ∪ curve level (placement
    # between levels is a stylistic choice, not an error).
    for key, norm in (("composition", norm_formula), ("space_group", norm_space_group),
                      ("phases", norm_text)):
        truth_values = list(truth.get(key) or [])
        for c in true_curves:
            truth_values.extend(c.get(key) or [])
        tp, fp, fn = _set_f1(_collect(analysis, key), truth_values, norm)
        out[key] = {"tp": tp, "fp": fp, "fn": fn}

    # Hallucination of literature-only numeric fields the truth never states.
    halluc = 0
    for obj in [analysis] + pred_curves:
        if obj.get("fwhm") is not None:
            halluc += 1
        if obj.get("lattice_parameters"):
            halluc += 1
        if obj.get("profile_function"):
            halluc += 1
    out["hallucinated_literature_fields"] = halluc

    reference_sticks = truth.get("reference_sticks") or []
    out["reference_counted_as_curve"] = bool(reference_sticks) and len(pred_curves) > len(true_curves)
    return out


def aggregate(scores: list[dict[str, Any]], tolerances: Iterable[float] = DEFAULT_TOLERANCES) -> dict[str, Any]:
    """Micro-averaged metrics across figures."""
    n = len(scores)
    xrd = [s for s in scores if s["truth_is_xrd"]]
    non = [s for s in scores if not s["truth_is_xrd"]]
    out: dict[str, Any] = {
        "figures": n,
        "is_xrd_accuracy": sum(s["is_xrd_correct"] for s in scores) / n if n else None,
        "xrd_recall": sum(s["pred_is_xrd"] for s in xrd) / len(xrd) if xrd else None,
        "non_xrd_false_positive_rate": sum(s["pred_is_xrd"] for s in non) / len(non) if non else None,
    }
    if xrd:
        counted = [s for s in xrd if "curve_count_correct" in s]
        out["curve_count_accuracy"] = (
            sum(s["curve_count_correct"] for s in counted) / len(xrd)
        )
        labels = [s["curve_label_accuracy"] for s in xrd if s.get("curve_label_accuracy") is not None]
        out["curve_label_accuracy"] = sum(labels) / len(labels) if labels else None
        for tol in tolerances:
            tp = sum(s[f"peaks@{tol}"]["tp"] for s in xrd)
            fp = sum(s[f"peaks@{tol}"]["fp"] for s in xrd)
            fn = sum(s[f"peaks@{tol}"]["fn"] for s in xrd)
            err_n = sum(s[f"peaks@{tol}"]["abs_err_n"] for s in xrd)
            err = sum(s[f"peaks@{tol}"]["abs_err_sum"] for s in xrd)
            out[f"peaks@{tol}"] = {**_prf(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn,
                                   "mae_deg": err / err_n if err_n else None}
        for key in ("composition", "space_group", "phases"):
            tp = sum(s.get(key, {}).get("tp", 0) for s in xrd)
            fp = sum(s.get(key, {}).get("fp", 0) for s in xrd)
            fn = sum(s.get(key, {}).get("fn", 0) for s in xrd)
            out[key] = {**_prf(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn}
        out["hallucinated_literature_fields"] = sum(
            s.get("hallucinated_literature_fields", 0) for s in xrd
        )
        out["reference_counted_as_curve"] = sum(
            1 for s in xrd if s.get("reference_counted_as_curve")
        )
    return out


# --------------------------------------------------------------------------
# Agreement (no ground truth)
# --------------------------------------------------------------------------


def agreement(candidate: dict | None, reference: dict | None, tol: float = PRIMARY_TOLERANCE) -> dict[str, Any]:
    """How closely ``candidate`` reproduces ``reference`` (e.g. baseline output).

    ``None`` means "no detailed analysis" (the classify gate rejected the
    figure) and is treated as a non-XRD answer.
    """
    def _is_xrd(a: dict | None) -> bool:
        # Dataset-format analyses omit is_xrd: a dict means XRD, None means not.
        return a is not None and bool(a.get("is_xrd", True))

    ref_xrd, cand_xrd = _is_xrd(reference), _is_xrd(candidate)
    if ref_xrd != cand_xrd:
        return {"is_xrd_agree": False}
    if not ref_xrd:
        return {"is_xrd_agree": True}
    ref_curves = [
        {"label": c.get("condition"), "peaks_significant": c.get("peak_positions") or [],
         "peaks_all": c.get("peak_positions") or [], "phases": c.get("phases") or [],
         "composition": c.get("composition") or [], "space_group": c.get("space_group") or []}
        for c in reference.get("curves") or []
    ]
    pseudo_truth = {
        "case_id": None, "category": None, "is_xrd": True, "curves": ref_curves,
        "composition": reference.get("composition") or [],
        "space_group": reference.get("space_group") or [],
    }
    s = score_against_truth(candidate, pseudo_truth, tolerances=(tol,))
    peaks = s[f"peaks@{tol}"]
    return {
        "is_xrd_agree": True,
        "curve_count_agree": s.get("curve_count_correct"),
        "peak_agreement": _prf(peaks["tp"], peaks["fp"], peaks["fn"]),
        "composition": s["composition"],
        "space_group": s["space_group"],
        "phases": s["phases"],
    }


def schema_check(analysis: dict | None) -> list[str]:
    """Missing-key report against the public dataset schema (backward compat)."""
    if analysis is None:
        return []
    required = ["sample", "curves", "trends", "composition", "space_group", "fwhm",
                "lattice_parameters", "profile_function"]
    curve_keys = ["condition", "peak_positions", "phases", "peak_width", "composition",
                  "space_group", "fwhm", "lattice_parameters", "profile_function"]
    problems = [f"missing:{k}" for k in required if k not in analysis]
    for i, c in enumerate(analysis.get("curves") or []):
        problems += [f"curves[{i}].missing:{k}" for k in curve_keys if k not in c]
        if any(not isinstance(p, (int, float)) for p in c.get("peak_positions") or []):
            problems.append(f"curves[{i}].non_numeric_peak")
    return problems
