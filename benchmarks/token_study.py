"""Offline token accounting: baseline vs compact requests (no server needed).

For every case in a manifest this builds the *exact* request text each mode
sends (system prompt, embedded schema, user prompt) and the response a
schema-following model would emit for the ground truth, then counts tokens
with the configured offline tokenizer (see ``benchmarks/tokens.py``). It also
estimates Qwen-VL visual tokens for each image at several client-side
resolutions, with and without whitespace trimming.

These are MEASURED token counts of deterministic text under a PROXY
tokenizer (exact if ``XRD_TOKENIZER_JSON`` points at the Qwen tokenizer).
Latency columns are ESTIMATES = tokens / rate; they are not measurements.

    python -m benchmarks.token_study --out benchmarks/results/token_study
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "legacy"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.mock_server import Oracle, OracleModel  # noqa: E402
from benchmarks.tokens import get_counter, qwen_image_tokens  # noqa: E402


def _schema_text() -> str:
    from figure_analysis.openai_client import to_openai_strict_schema
    from figure_analysis.schemas import FigureAnalysisPayload

    schema = json.dumps(to_openai_strict_schema(FigureAnalysisPayload.model_json_schema()), indent=2)
    return ("Respond with a single JSON object only — no markdown fences, no commentary. "
            "The JSON must match this schema:\n" + schema)


def request_tokens(case: dict, count) -> dict:
    from figure_analysis.compact import COMPACT_SYSTEM_PROMPT, build_compact_user_prompt
    from figure_analysis.prompts import SYSTEM_PROMPT, build_user_prompt
    from figure_triage import XRD_CLASSIFY_SYSTEM_PROMPT, build_xrd_classify_user_prompt

    oracle = Oracle({"cases": [case]}, OracleModel(peak_jitter_deg=0.0))
    kw = dict(caption=case["caption"], text=case.get("text") or None,
              figure_number=case.get("figure_number"))
    base_out = oracle.analysis_text(case, compact=False)
    base_min = json.dumps(json.loads(base_out), separators=(",", ":"), ensure_ascii=False)
    comp_out = oracle.analysis_text(case, compact=True)
    cls_base = json.dumps(oracle.classify(case, compact=False))
    cls_comp = json.dumps(oracle.classify(case, compact=True), separators=(",", ":"))
    return {
        "baseline": {
            "system": count(SYSTEM_PROMPT),
            "embedded_schema_chat_only": count(_schema_text()),
            "user": count(build_user_prompt(**kw)),
            "output_pretty": count(base_out),
            "output_minified": count(base_min),
        },
        "compact": {
            "system": count(COMPACT_SYSTEM_PROMPT),
            "embedded_schema_chat_only": 0,
            "user": count(build_compact_user_prompt(**kw)),
            "output": count(comp_out),
        },
        "classify": {
            "system": count(XRD_CLASSIFY_SYSTEM_PROMPT),
            "user_baseline": count(build_xrd_classify_user_prompt(caption=case["caption"])),
            "user_compact": count(build_xrd_classify_user_prompt(caption=case["caption"],
                                                                 compact=True)),
            "output_baseline": count(cls_base),
            "output_compact": count(cls_comp),
        },
    }


def image_tokens(path: Path, sides=(2048, 1536, 1280, 1024)) -> dict:
    from figure_analysis.llm_transport import prepare_image

    out = {}
    for trim in (False, True):
        for side in sides:
            img = prepare_image(path, max_side=side, trim_whitespace=trim)
            out[f"{'trim_' if trim else ''}{side}"] = {
                "px": [img.width, img.height],
                "qwen_tokens": qwen_image_tokens(img.width, img.height),
                "png_kb": round(len(img.png_bytes) / 1024, 1),
            }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "benchmarks/datasets/synthetic/manifest.json")
    parser.add_argument("--extra-images", nargs="*", type=Path,
                        default=sorted((ROOT / "examples").glob("*.png"))
                        + sorted((ROOT / "examples/scrape").glob("*.png")))
    parser.add_argument("--decode-tps", type=float, default=4.3,
                        help="single-stream decode rate used for ESTIMATED seconds")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks/results/token_study")
    args = parser.parse_args(argv)

    count = get_counter()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = []
    for case in manifest["cases"]:
        t = request_tokens(case, count)
        img = image_tokens(args.manifest.parent / case["image"])
        rows.append({"case_id": case["case_id"], "category": case["category"],
                     "is_xrd": case["ground_truth"]["is_xrd"], "tokens": t, "image": img})
    extra = []
    for path in args.extra_images:
        if "digitized" in path.name or "overlay" in path.name or "clean" in path.name:
            continue
        extra.append({"image": str(path.relative_to(ROOT)), "tokens": image_tokens(path)})

    xrd = [r for r in rows if r["is_xrd"]]

    def mean(fn, items=xrd):
        vals = [fn(r) for r in items]
        return statistics.mean(vals) if vals else 0.0

    b_out = mean(lambda r: r["tokens"]["baseline"]["output_pretty"])
    b_min = mean(lambda r: r["tokens"]["baseline"]["output_minified"])
    c_out = mean(lambda r: r["tokens"]["compact"]["output"])
    b_prompt = mean(lambda r: sum(r["tokens"]["baseline"][k] for k in
                                  ("system", "embedded_schema_chat_only", "user")))
    c_prompt = mean(lambda r: sum(r["tokens"]["compact"][k] for k in ("system", "user")))
    cls_b = mean(lambda r: r["tokens"]["classify"]["output_baseline"], rows)
    cls_c = mean(lambda r: r["tokens"]["classify"]["output_compact"], rows)
    summary = {
        "tokenizer": count.name,
        "kind": "measured token counts of deterministic text (proxy tokenizer); "
                "seconds are estimates at the stated decode rate",
        "decode_tps_assumed": args.decode_tps,
        "xrd_cases": len(xrd),
        "analysis_output_tokens_mean": {"baseline_pretty": b_out, "baseline_minified": b_min,
                                        "compact": c_out,
                                        "reduction_vs_pretty": 1 - c_out / b_out if b_out else None,
                                        "reduction_vs_minified": 1 - c_out / b_min if b_min else None},
        "analysis_text_prompt_tokens_mean": {"baseline_chat": b_prompt, "compact": c_prompt},
        "classify_output_tokens_mean": {"baseline": cls_b, "compact": cls_c},
        "estimated_decode_seconds_per_xrd_figure": {
            "baseline_pretty": b_out / args.decode_tps, "compact": c_out / args.decode_tps},
        "real_example_images": extra,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "token_study.json").write_text(
        json.dumps({"summary": summary, "cases": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    lines = [
        "# Offline token study (no inference)", "",
        f"Tokenizer: `{count.name}` (proxy unless it is the Qwen tokenizer). "
        "Token counts are measured on the exact request text; seconds are ESTIMATES "
        f"at {args.decode_tps} tok/s single-stream decode.", "",
        "| case | baseline out (pretty) | baseline out (minified) | compact out | Δ vs pretty | "
        "baseline text prompt (chat) | compact text prompt | img tok @2048 | img tok trim@2048 | img tok @1280 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        b, c, im = r["tokens"]["baseline"], r["tokens"]["compact"], r["image"]
        delta = 1 - c["output"] / b["output_pretty"] if b["output_pretty"] else 0
        lines.append(
            f"| {r['case_id']} | {b['output_pretty']} | {b['output_minified']} | {c['output']} | "
            f"{-100 * delta:.0f}% | {b['system'] + b['embedded_schema_chat_only'] + b['user']} | "
            f"{c['system'] + c['user']} | {im['2048']['qwen_tokens']} | "
            f"{im['trim_2048']['qwen_tokens']} | {im['1280']['qwen_tokens']} |")
    lines += ["", "## Means over XRD cases", "",
              f"- analysis output tokens: baseline pretty **{b_out:.0f}**, baseline minified "
              f"{b_min:.0f}, compact **{c_out:.0f}** "
              f"({100 * (1 - c_out / b_out):.0f}% fewer than pretty, "
              f"{100 * (1 - c_out / b_min):.0f}% fewer than minified)",
              f"- text prompt tokens (chat path, excl. image): baseline {b_prompt:.0f}, compact {c_prompt:.0f}",
              f"- classify output tokens (all cases): baseline {cls_b:.0f}, compact {cls_c:.0f}",
              f"- ESTIMATED decode time per XRD figure at {args.decode_tps} tok/s: "
              f"baseline {b_out / args.decode_tps:.0f}s → compact {c_out / args.decode_tps:.0f}s",
              "", "## Real example figures: visual tokens (Qwen-VL estimate)", "",
              "| image | px @2048 | tok @2048 | tok trim@2048 | tok @1536 | tok @1280 | tok @1024 |",
              "|---|---|---|---|---|---|---|"]
    for e in extra:
        t = e["tokens"]
        lines.append(f"| {e['image']} | {t['2048']['px'][0]}x{t['2048']['px'][1]} | "
                     f"{t['2048']['qwen_tokens']} | {t['trim_2048']['qwen_tokens']} | "
                     f"{t['1536']['qwen_tokens']} | {t['1280']['qwen_tokens']} | "
                     f"{t['1024']['qwen_tokens']} |")
    (args.out / "token_study.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
