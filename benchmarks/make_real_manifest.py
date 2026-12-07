"""Build a benchmark manifest from real pipeline output (no inference).

Collects figure crops plus their caption / text context from one or more
``results/<paper>/`` directories produced by ``scrape_and_digitize.py`` and
writes a manifest that ``benchmarks.run_benchmark`` accepts. Images are
referenced by absolute path (or copied with ``--copy-images``), so nothing in
the results tree is modified.

Ground truth is optional. To score accuracy against human labels, fill in the
template written with ``--write-annotation-template`` (one entry per case,
format documented in ``benchmarks/datasets/real/README.md``) and pass it back
with ``--annotations``. Without annotations, run_benchmark reports agreement
with the baseline config only — that is *consistency*, not accuracy.

    python -m benchmarks.make_real_manifest results/ \
        --out benchmarks/datasets/real/manifest.json --limit 40 \
        --write-annotation-template benchmarks/datasets/real/annotations.template.json
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from figure_analysis.paper_layout import (  # noqa: E402
    NON_XRD_FIGURES_DIR,
    XRD_FIGURES_DIR,
    figure_entries_from_analysis_payload,
    load_figure_analysis_payload,
    resolve_figure_image_path,
)

ANNOTATION_FIELDS_DOC = {
    "is_xrd": "true/false — is this an XRD pattern figure?",
    "x_range": "[min, max] 2θ of the x axis as printed, or null",
    "curves": "one object per DATA curve (not reference sticks): "
              "{label, peaks_significant: [2θ...], peaks_all: [2θ...] (optional), "
              "phases: [...], composition: [...], space_group: [...], simulated: bool}",
    "composition": "figure-level formulas (any curve)",
    "space_group": "figure-level space groups",
    "reference_sticks": "list of reference-pattern labels drawn as sticks (not curves)",
}


def _paper_dirs(roots: list[Path]) -> list[Path]:
    out: list[Path] = []
    for root in roots:
        if load_figure_analysis_payload(root) is not None:
            out.append(root)
            continue
        for child in sorted(p for p in root.iterdir() if p.is_dir()):
            if load_figure_analysis_payload(child) is not None:
                out.append(child)
    return out


def _resolve_image(paper_dir: Path, entry: dict[str, Any]) -> Path | None:
    found = resolve_figure_image_path(paper_dir, entry.get("figure_path") or "")
    if found is not None:
        return found
    name = Path(str(entry.get("figure_path") or "")).name
    for sub in (XRD_FIGURES_DIR, NON_XRD_FIGURES_DIR):
        candidate = paper_dir / sub / name
        if name and candidate.is_file():
            return candidate
    return None


def collect_cases(roots: list[Path]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for paper_dir in _paper_dirs(roots):
        payload = load_figure_analysis_payload(paper_dir) or {}
        for entry in figure_entries_from_analysis_payload(payload):
            image = _resolve_image(paper_dir, entry)
            if image is None:
                continue
            analysis = entry.get("analysis") if isinstance(entry.get("analysis"), dict) else {}
            cases.append({
                "case_id": f"{paper_dir.name}__{image.stem}",
                "category": "real",
                "image": str(image.resolve()),
                "caption": entry.get("caption") or "",
                "text": entry.get("text") or "",
                "figure_number": entry.get("figure"),
                # What the production run decided at the time (informational;
                # NOT ground truth).
                "pipeline_is_xrd": analysis.get("is_xrd"),
            })
    return cases


def annotation_template(cases: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "_instructions": (
            "Fill one entry per case from the FIGURE IMAGE ONLY (zoom in; do not "
            "copy previously digitized curves or model outputs). Read peak "
            "positions to the nearest ~0.1-0.2° 2θ; list in peaks_significant every "
            "peak >= ~10% of that curve's maximum. Delete entries you skip."
        ),
        "_fields": ANNOTATION_FIELDS_DOC,
        "annotations": {
            c["case_id"]: {
                "is_xrd": None, "x_range": None, "curves": [], "composition": [],
                "space_group": [], "reference_sticks": [],
                "_image": c["image"], "_caption": c["caption"][:300],
            } for c in cases
        },
    }


def merge_annotations(cases: list[dict[str, Any]], path: Path) -> int:
    raw = json.loads(path.read_text(encoding="utf-8"))
    ann = raw.get("annotations", raw)
    n = 0
    for case in cases:
        gt = ann.get(case["case_id"])
        if not isinstance(gt, dict) or gt.get("is_xrd") is None:
            continue
        gt = {k: v for k, v in gt.items() if not k.startswith("_")}
        for curve in gt.get("curves", []):
            curve.setdefault("peaks_all", list(curve.get("peaks_significant", [])))
            for key in ("phases", "composition", "space_group"):
                curve.setdefault(key, [])
            curve.setdefault("simulated", False)
        gt.setdefault("case_id", case["case_id"])
        gt.setdefault("category", "real")
        case["ground_truth"] = gt
        n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", type=Path,
                        help="results/ root(s) or individual paper directories")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks/datasets/real/manifest.json")
    parser.add_argument("--limit", type=int, default=0, help="random sample size (0 = all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--xrd-only", action="store_true",
                        help="keep only figures the production run marked is_xrd=true")
    parser.add_argument("--copy-images", action="store_true",
                        help="copy crops next to the manifest (portable dataset)")
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--write-annotation-template", type=Path, default=None)
    args = parser.parse_args(argv)

    cases = collect_cases(args.roots)
    if args.xrd_only:
        cases = [c for c in cases if c.get("pipeline_is_xrd") is True]
    if args.limit and len(cases) > args.limit:
        cases = sorted(random.Random(args.seed).sample(cases, args.limit),
                       key=lambda c: c["case_id"])
    if not cases:
        print("No figures found (expected <paper>/<stem>.figure_analysis.json).", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.copy_images:
        img_dir = args.out.parent / "images"
        img_dir.mkdir(exist_ok=True)
        for c in cases:
            dest = img_dir / f"{c['case_id']}{Path(c['image']).suffix}"
            shutil.copy2(c["image"], dest)
            c["image"] = f"images/{dest.name}"

    annotated = merge_annotations(cases, args.annotations) if args.annotations else 0
    manifest = {
        "dataset": "real",
        "version": "real-v1",
        "ground_truth_kind": "human_annotation" if annotated else "none",
        "significant_rel_intensity": 0.1,
        "annotated_cases": annotated,
        "cases": cases,
    }
    args.out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.write_annotation_template:
        args.write_annotation_template.parent.mkdir(parents=True, exist_ok=True)
        args.write_annotation_template.write_text(
            json.dumps(annotation_template(cases), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out} ({len(cases)} cases, {annotated} annotated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
