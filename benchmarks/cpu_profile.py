"""CPU-side costs of the per-figure path (no inference). MEASURED on this host.

Times the operations the pipeline performs around each LLM call so their
share of end-to-end time can be judged against inference latency:

* classify image prep: legacy (PNG-encode twice: cache hash + request) vs
  current (encode once);
* analysis image prep: decode + LANCZOS downscale + PNG encode (cold) vs the
  memoised path used by repair / truncation retries (warm);
* whitespace trim; resume fingerprint (file sha256);
* response handling: JSON parse + compact expansion + post_validate +
  dataset dict; checkpoint write of a 20-figure figure_analysis.json.

    python -m benchmarks.cpu_profile --out benchmarks/results/cpu_profile
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "legacy"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _time(fn, repeat: int = 7) -> dict:
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": round(statistics.median(samples), 3),
            "min_ms": round(min(samples), 3), "n": repeat}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks/results/cpu_profile")
    parser.add_argument("--repeat", type=int, default=7)
    args = parser.parse_args(argv)

    import cv2

    import figure_triage as ft
    from benchmarks.mock_server import Oracle, OracleModel
    from figure_analysis.analyzer import analysis_to_dataset_dict, post_validate
    from figure_analysis.compact import compress_payload, expand_compact
    from figure_analysis.enrich_resume import image_file_sha256
    from figure_analysis.image_util import downscale_bgr
    from figure_analysis.llm_transport import IMAGE_CACHE, parse_json_object, prepare_image
    from figure_analysis.paper_layout import write_json_atomic
    from figure_analysis.schemas import FigureAnalysisResult

    images = [ROOT / "examples/figure_2.png", ROOT / "examples/scrape/fig_5.png",
              ROOT / "examples/figure_1.png"]
    results: dict = {"host_note": "single core timings on the benchmark host", "images": {}}
    for path in images:
        bgr = cv2.imread(str(path))
        small = downscale_bgr(bgr, max_side=1280)
        r: dict = {"shape": list(bgr.shape)}
        r["classify_prep_legacy_encode_twice"] = _time(
            lambda: (ft._image_content_hash(small), ft._encode_image_png_b64(small)), args.repeat)
        r["classify_prep_current_encode_once"] = _time(
            lambda: ft._sha256_bytes(ft._encode_png_bytes(small)), args.repeat)

        def cold():
            IMAGE_CACHE.clear()
            prepare_image(path, max_side=2048)

        r["analysis_prep_cold"] = _time(cold, args.repeat)
        prepare_image(path, max_side=2048)
        r["analysis_prep_memoised"] = _time(lambda: prepare_image(path, max_side=2048), args.repeat)

        def trim_cold():
            IMAGE_CACHE.clear()
            prepare_image(path, max_side=2048, trim_whitespace=True)

        r["analysis_prep_cold_with_trim"] = _time(trim_cold, args.repeat)
        r["resume_sha256"] = _time(lambda: image_file_sha256(path), args.repeat)
        results["images"][path.name] = r

    manifest = json.loads((ROOT / "benchmarks/datasets/synthetic/manifest.json").read_text())
    case = next(c for c in manifest["cases"] if c["case_id"] == "syn_stacked_ncm")
    oracle = Oracle({"cases": [case]}, OracleModel())
    base_text = oracle.analysis_text(case, compact=False)
    comp_text = oracle.analysis_text(case, compact=True)

    def handle_baseline():
        raw = parse_json_object(base_text)
        res = FigureAnalysisResult.model_validate(raw)
        analysis_to_dataset_dict(post_validate(res))

    def handle_compact():
        raw = parse_json_object(comp_text)
        res = FigureAnalysisResult.model_validate(expand_compact(raw).model_dump())
        analysis_to_dataset_dict(post_validate(res))

    results["response_handling_baseline"] = _time(handle_baseline, 50)
    results["response_handling_compact"] = _time(handle_compact, 50)
    payload = oracle.analysis_payload(case)
    results["compress_roundtrip"] = _time(lambda: expand_compact(compress_payload(payload)), 50)

    entry = {"figure": 1, "caption": "x" * 400, "text": "y" * 1500,
             "analysis": json.loads(base_text)}
    doc = {"title": "t", "figures": [dict(entry, figure=i) for i in range(20)]}
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "p.figure_analysis.json"
        results["checkpoint_write_20_figures"] = _time(lambda: write_json_atomic(target, doc), 20)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cpu_profile.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
