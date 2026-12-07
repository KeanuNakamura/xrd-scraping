"""Compare two pipeline output trees figure-by-figure (agreement, not accuracy).

Use after running ``scripts/scrape_and_digitize.py`` on the same PDFs twice,
once per analysis profile, into different output roots:

    python -m benchmarks.compare_results results_baseline/ results_optimized/ \
        --out benchmarks/results/e2e_compare.json

Figures are matched by paper directory + figure number + image file name.
Reports per-figure is_xrd agreement, curve-count agreement, peak-set F1 vs
the reference tree (±0.5° 2θ), composition / space-group set agreement, and a
schema check of every candidate analysis (backward compatibility). It also
sums the per-paper ``enrichment_metrics`` (wall time, API calls, tokens) from
``digitization_manifest.json`` when present.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import score  # noqa: E402
from figure_analysis.paper_layout import (  # noqa: E402
    figure_entries_from_analysis_payload,
    load_figure_analysis_payload,
)


def _index(root: Path) -> dict[tuple[str, Any, str], dict | None]:
    """(paper, figure, image name) → dataset analysis if the entry is XRD, else None."""
    out: dict[tuple[str, Any, str], dict | None] = {}
    for paper in sorted(p for p in root.iterdir() if p.is_dir()):
        payload = load_figure_analysis_payload(paper)
        if payload is None:
            continue
        for entry in figure_entries_from_analysis_payload(payload):
            key = (paper.name, entry.get("figure"), Path(str(entry.get("figure_path") or "")).name)
            analysis = entry.get("analysis")
            is_xrd = entry.get("is_xrd")
            if is_xrd is None and isinstance(analysis, dict):
                is_xrd = analysis.get("is_xrd", True)
            out[key] = analysis if (is_xrd and isinstance(analysis, dict)) else None
    return out


def _metrics(root: Path) -> dict[str, Any] | None:
    metrics = []
    for manifest in sorted(root.glob("*/digitization_manifest.json")):
        try:
            m = json.loads(manifest.read_text(encoding="utf-8")).get("enrichment_metrics")
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(m, dict):
            metrics.append(m)
    if not metrics:
        return None
    total: dict[str, Any] = {"papers": len(metrics)}
    for key in ("wall_seconds", "classify_api_calls", "analyze_api_calls",
                "skipped_classify_caption", "analyzed_xrd", "gated_not_xrd", "failed"):
        total[key] = round(sum(float(m.get(key) or 0) for m in metrics), 2)
    tokens: dict[str, dict[str, float]] = {}
    for m in metrics:
        for stage, t in (m.get("tokens") or {}).items():
            agg = tokens.setdefault(stage, {})
            for k, v in t.items():
                agg[k] = agg.get(k, 0) + (v or 0)
    total["tokens"] = tokens
    return total


def compare(reference: Path, candidate: Path) -> dict[str, Any]:
    ref, cand = _index(reference), _index(candidate)
    shared = sorted(set(ref) & set(cand), key=str)
    rows = []
    for key in shared:
        r_x, c_x = ref[key], cand[key]
        a = score.agreement(c_x, r_x)
        row = {"paper": key[0], "figure": key[1], "image": key[2],
               "is_xrd_ref": r_x is not None, "is_xrd_cand": c_x is not None,
               "is_xrd_agree": a["is_xrd_agree"]}
        if "peak_agreement" in a:
            row.update({"curve_count_agree": a["curve_count_agree"],
                        "peak_f1": a["peak_agreement"]["f1"],
                        "composition_f1": a["composition"].get("f1"),
                        "space_group_f1": a["space_group"].get("f1")})
        if c_x is not None:
            row["schema_missing"] = score.schema_check(c_x)
        rows.append(row)

    def mean(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(statistics.mean(vals), 4) if vals else None

    both_xrd = [r for r in rows if r["is_xrd_ref"] and r["is_xrd_cand"]]
    summary = {
        "reference": str(reference), "candidate": str(candidate),
        "figures_reference": len(ref), "figures_candidate": len(cand),
        "figures_compared": len(rows),
        "only_in_reference": len(set(ref) - set(cand)),
        "only_in_candidate": len(set(cand) - set(ref)),
        "is_xrd_agreement": round(sum(r["is_xrd_agree"] for r in rows) / len(rows), 4) if rows else None,
        "xrd_both": len(both_xrd),
        "curve_count_agreement": (round(sum(bool(r["curve_count_agree"]) for r in both_xrd)
                                        / len(both_xrd), 4) if both_xrd else None),
        "peak_f1_mean": mean("peak_f1"),
        "composition_f1_mean": mean("composition_f1"),
        "space_group_f1_mean": mean("space_group_f1"),
        "schema_violations": sum(1 for r in rows if r.get("schema_missing")),
    }
    for name, root in (("reference", reference), ("candidate", candidate)):
        summary[f"{name}_enrichment_metrics"] = _metrics(root)
    return {"summary": summary, "figures": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    result = compare(args.reference, args.candidate)
    print(json.dumps(result["summary"], indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
