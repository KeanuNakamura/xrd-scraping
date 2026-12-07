"""Detailed-analysis benchmark: latency, tokens, throughput and accuracy.

Runs the *production* per-figure path (classify gate → ``analyze_figure_image``)
for every case of a dataset manifest, under one or more experiment configs,
at one or more concurrency levels, for N trials, cold or warm cache. Works
against any OpenAI-compatible endpoint configured by the usual environment
(``LLM_BACKEND``, ``QWEN_BASE_URL``, ``QWEN_MODEL``, ``OPENAI_API_KEY`` ...).

Outputs (``--out``, default ``benchmarks/results/<UTC timestamp>/``):

* ``environment.json`` - endpoint, model, git commit, configs, tokenizer, host
* ``calls.jsonl``      - one row per HTTP request (tokens, latency, TTFT,
                         finish_reason, retries, image size), tagged by run
* ``figures.jsonl``    - one row per figure per run (wall time, is_xrd,
                         dataset analysis, errors, ground-truth scores)
* ``runs.json``        - aggregates per (config, concurrency, trial, cache)
* ``summary.md``       - human-readable tables (median/p90 latency, tokens,
                         figures/hour, accuracy, agreement with baseline)

Examples::

    # simulated end-to-end check (no GPU): start benchmarks.mock_server first
    LLM_BACKEND=qwen QWEN_BASE_URL=http://127.0.0.1:8011/v1 QWEN_MODEL=mock \
      python -m benchmarks.run_benchmark --configs baseline,optimized --simulated

    # DGX Spark (see GPU_VALIDATION.md)
    python -m benchmarks.run_benchmark --configs benchmarks/configs/gpu_core.json \
      --concurrency 1,4,8 --trials 3 --stream
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]

import sys  # noqa: E402

for _p in (ROOT, ROOT / "legacy"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks import score as scoring  # noqa: E402

BUILTIN_CONFIGS: dict[str, dict[str, Any]] = {
    # Immutable reference: exactly the pre-optimization request.
    "baseline": {"profile": "baseline"},
    # Baseline prompts + a generation bound (reliability guard only).
    "baseline_guarded": {"profile": "baseline", "overrides": {"max_tokens": 3072,
                                                             "max_tokens_ceiling": 6144}},
    # Compact output only (isolates the output-format effect).
    "compact_only": {"profile": "baseline", "overrides": {
        "mode": "compact", "response_format": "json_object", "max_tokens": 1536,
        "max_tokens_ceiling": 4096}},
    # Full optimized profile.
    "optimized": {"profile": "optimized"},
    "optimized_json_schema": {"profile": "optimized", "overrides": {"response_format": "json_schema"}},
    "optimized_side1536": {"profile": "optimized", "overrides": {"image_max_side": 1536}},
    "optimized_side1280": {"profile": "optimized", "overrides": {"image_max_side": 1280}},
    "optimized_side1024": {"profile": "optimized", "overrides": {"image_max_side": 1024}},
    "optimized_no_trim": {"profile": "optimized", "overrides": {"trim_whitespace": False}},
}


@dataclass
class Experiment:
    name: str
    profile: str
    overrides: dict[str, Any] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)


def load_experiments(spec: str) -> list[Experiment]:
    """Comma-separated built-in names and/or JSON files (list of experiments)."""
    out: list[Experiment] = []
    for item in [s.strip() for s in spec.split(",") if s.strip()]:
        path = Path(item)
        if path.suffix == ".json" and path.is_file():
            for raw in json.loads(path.read_text(encoding="utf-8")):
                out.append(Experiment(raw["name"], raw.get("profile", "baseline"),
                                      raw.get("overrides", {}), raw.get("env", {})))
        elif item in BUILTIN_CONFIGS:
            cfg = BUILTIN_CONFIGS[item]
            out.append(Experiment(item, cfg["profile"], dict(cfg.get("overrides", {}))))
        else:
            raise SystemExit(f"Unknown config {item!r}; built-ins: {sorted(BUILTIN_CONFIGS)}")
    return out


def load_manifest(path: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    cases = []
    for case in manifest["cases"]:
        case = dict(case)
        case["image_path"] = str((base / case["image"]).resolve())
        cases.append(case)
    return manifest, cases


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _percentile(values: list[float], q: float) -> Optional[float]:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


@dataclass
class RunContext:
    experiment: Experiment
    concurrency: int
    trial: int
    cache: str  # cold | warm
    cache_dir: Path
    time_scale: float = 1.0


def run_one(ctx: RunContext, cases: list[dict], *, stream: bool, trace_path: Path) -> dict:
    """Process every case once under ``ctx``; return per-figure rows + aggregates."""
    from figure_analysis.analysis_settings import AnalysisSettings
    from figure_analysis.analyzer import analysis_to_dataset_dict, analyze_figure_image
    from figure_analysis.caption_hints import caption_xrd_hint
    from figure_analysis.config import Config
    from figure_analysis.llm_backend import reset_concurrency_semaphore_for_tests
    from figure_analysis.llm_transport import IMAGE_CACHE, CallTrace, set_trace
    from figure_analysis.openai_client import OpenAIVisionClient
    from figure_triage import classify_xrd_figure_image

    exp = ctx.experiment
    saved_env = {k: os.environ.get(k) for k in list(exp.env) +
                 ["LLM_MAX_CONCURRENCY", "OPENAI_CACHE_DIR", "XRD_ANALYSIS_PROFILE"]}
    os.environ.update(exp.env)
    os.environ["LLM_MAX_CONCURRENCY"] = str(ctx.concurrency)
    os.environ["OPENAI_CACHE_DIR"] = str(ctx.cache_dir)
    # classify_compact is resolved from the environment inside figure_triage.
    os.environ["XRD_ANALYSIS_PROFILE"] = exp.profile
    reset_concurrency_semaphore_for_tests()
    IMAGE_CACHE.clear()

    overrides = dict(exp.overrides)
    if stream:
        overrides["stream"] = True
    settings = AnalysisSettings.resolve(exp.profile, **overrides)
    if "classify_compact" in exp.overrides:
        os.environ["XRD_CLASSIFY_COMPACT"] = "1" if exp.overrides["classify_compact"] else "0"

    cfg = Config.from_env(use_cache=True, cache_dir=ctx.cache_dir)
    client = OpenAIVisionClient(cfg)
    tags = {"config": exp.name, "concurrency": ctx.concurrency, "trial": ctx.trial,
            "cache": ctx.cache}
    trace = CallTrace(trace_path)
    trace.context = tags
    set_trace(trace)

    rows: list[dict] = []
    rows_lock = threading.Lock()

    def one(case: dict) -> None:
        t0 = time.time()
        row: dict[str, Any] = {**tags, "case_id": case["case_id"], "category": case["category"]}
        try:
            hint = caption_xrd_hint(case["caption"])
            if settings.skip_classify_on_xrd_caption and hint == "likely_xrd":
                needs, row["classify"] = True, "skipped_caption"
            else:
                cls = classify_xrd_figure_image(case["image_path"], caption=case["caption"],
                                                use_cache=True)
                needs = cls.needs_full_analysis
                row["classify"] = {"is_xrd": cls.is_xrd, "confidence": cls.confidence}
            if needs:
                result = analyze_figure_image(
                    case["image_path"], client=client,
                    cache_key=f"bench/{case['case_id']}", caption=case["caption"],
                    text=case.get("text") or None, figure_number=case.get("figure_number"),
                    settings=settings,
                )
                row["is_xrd"] = bool(result.is_xrd)
                row["analysis"] = analysis_to_dataset_dict(result)
            else:
                row["is_xrd"] = False
                row["analysis"] = None
            row["ok"] = True
        except Exception as exc:  # noqa: BLE001 - recorded, run continues
            row["ok"] = False
            row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            row["is_xrd"] = None
            row["analysis"] = None
        row["wall_s"] = (time.time() - t0) / ctx.time_scale
        with rows_lock:
            rows.append(row)

    t_start = time.time()
    try:
        with ThreadPoolExecutor(max_workers=ctx.concurrency) as pool:
            list(pool.map(one, cases))
    finally:
        set_trace(None)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        os.environ.pop("XRD_CLASSIFY_COMPACT", None)
        reset_concurrency_semaphore_for_tests()
    wall = (time.time() - t_start) / ctx.time_scale

    # Attach ground-truth scores where available.
    by_id = {c["case_id"]: c for c in cases}
    for row in rows:
        gt = by_id[row["case_id"]].get("ground_truth")
        if gt is not None and row["ok"]:
            row["score"] = scoring.score_against_truth(row["analysis"], gt,
                                                       is_xrd_pred=row["is_xrd"])
        row["schema_problems"] = scoring.schema_check(row["analysis"])

    calls = [r.to_dict() for r in trace.records]
    for c in calls:  # simulated-time correction for latencies
        for key in ("latency_s", "ttft_s", "queue_wait_s"):
            if c.get(key) is not None:
                c[key] = c[key] / ctx.time_scale
        tokens, lat, ttft = c.get("completion_tokens"), c.get("latency_s"), c.get("ttft_s")
        if tokens and lat:
            if ttft is not None and lat > ttft:
                c["decode_tokens_per_s"] = max(0, tokens - 1) / (lat - ttft)
            else:
                c["decode_tokens_per_s"] = tokens / lat
    return {"rows": rows, "calls": calls, "wall_s": wall,
            "cache_hits": client.cache_hits, "truncations": client.truncations,
            "repairs": client.repairs}


def summarize_run(ctx: RunContext, result: dict) -> dict:
    rows, calls = result["rows"], result["calls"]
    ok_rows = [r for r in rows if r["ok"]]
    analyze_calls = [c for c in calls if c["stage"] == "analyze" and c["ok"]]
    classify_calls = [c for c in calls if c["stage"] == "classify" and c["ok"]]
    lat = [c["latency_s"] for c in analyze_calls]
    fig_wall = [r["wall_s"] for r in ok_rows]

    def tok(cs, key):
        vals = [c[key] for c in cs if c.get(key) is not None]
        return {"sum": sum(vals), "mean": statistics.mean(vals) if vals else None,
                "median": statistics.median(vals) if vals else None}

    decode = [c["decode_tokens_per_s"] for c in analyze_calls if c.get("decode_tokens_per_s")]
    ttft = [c["ttft_s"] for c in analyze_calls if c.get("ttft_s") is not None]
    scores = [r["score"] for r in ok_rows if "score" in r]
    summary = {
        "config": ctx.experiment.name, "profile": ctx.experiment.profile,
        "overrides": ctx.experiment.overrides, "concurrency": ctx.concurrency,
        "trial": ctx.trial, "cache": ctx.cache,
        "figures": len(rows), "failed_figures": len(rows) - len(ok_rows),
        "wall_s": result["wall_s"],
        "figures_per_hour": 3600.0 * len(ok_rows) / result["wall_s"] if result["wall_s"] else None,
        "requests": {"analyze": len([c for c in calls if c["stage"] == "analyze"]),
                     "classify": len([c for c in calls if c["stage"] == "classify"]),
                     "failed": len([c for c in calls if not c["ok"]]),
                     "retries": len([c for c in calls if c.get("attempt", 1) > 1]),
                     "truncated": len([c for c in calls if c.get("finish_reason") == "length"])},
        "analyze_latency_s": {"median": _percentile(lat, 0.5), "p90": _percentile(lat, 0.9),
                              "max": max(lat) if lat else None, "n": len(lat)},
        "figure_wall_s": {"median": _percentile(fig_wall, 0.5), "p90": _percentile(fig_wall, 0.9)},
        "analyze_prompt_tokens": tok(analyze_calls, "prompt_tokens"),
        "analyze_completion_tokens": tok(analyze_calls, "completion_tokens"),
        "classify_prompt_tokens": tok(classify_calls, "prompt_tokens"),
        "classify_completion_tokens": tok(classify_calls, "completion_tokens"),
        "decode_tokens_per_s_median": statistics.median(decode) if decode else None,
        "ttft_s_median": statistics.median(ttft) if ttft else None,
        "cache_hits": result["cache_hits"], "truncations": result["truncations"],
        "repairs": result["repairs"],
        "schema_problem_figures": sum(1 for r in rows if r.get("schema_problems")),
        "accuracy": scoring.aggregate(scores) if scores else None,
    }
    return summary


def agreement_vs_baseline(all_rows: list[dict], reference_config: str = "baseline") -> dict:
    """Per-config agreement with the reference config (trial 0, first concurrency)."""
    ref = {r["case_id"]: r for r in all_rows
           if r["config"] == reference_config and r["trial"] == 0 and r["ok"]}
    out: dict[str, Any] = {}
    for cfg in sorted({r["config"] for r in all_rows} - {reference_config}):
        rows = [r for r in all_rows if r["config"] == cfg and r["trial"] == 0 and r["ok"]]
        seen: set[str] = set()
        agg = {"figures": 0, "is_xrd_agree": 0, "peak_tp": 0, "peak_fp": 0, "peak_fn": 0}
        for r in rows:
            if r["case_id"] in seen or r["case_id"] not in ref:
                continue
            seen.add(r["case_id"])
            a = scoring.agreement(r["analysis"], ref[r["case_id"]]["analysis"])
            agg["figures"] += 1
            agg["is_xrd_agree"] += int(a["is_xrd_agree"])
            if "peak_agreement" in a:
                pa = a["peak_agreement"]
                # Re-derive counts from precision/recall is lossy; store raw F1 list instead.
                agg.setdefault("peak_f1", []).append(pa["f1"])
        if agg.get("peak_f1"):
            vals = [v for v in agg["peak_f1"] if v is not None]
            agg["peak_f1_mean"] = statistics.mean(vals) if vals else None
            del agg["peak_f1"]
        out[cfg] = agg
    return out


def trial_self_agreement(all_rows: list[dict]) -> list[dict]:
    """Noise floor: each later cold trial vs trial 0 of the same config/concurrency."""
    out: list[dict] = []
    keys = sorted({(r["config"], r["concurrency"]) for r in all_rows})
    for cfg, conc in keys:
        rows = [r for r in all_rows if r["config"] == cfg and r["concurrency"] == conc
                and r.get("cache") == "cold" and r["ok"]]
        ref = {r["case_id"]: r for r in rows if r["trial"] == 0}
        for trial in sorted({r["trial"] for r in rows} - {0}):
            f1s, agree, n = [], 0, 0
            for r in rows:
                if r["trial"] != trial or r["case_id"] not in ref:
                    continue
                a = scoring.agreement(r["analysis"], ref[r["case_id"]]["analysis"])
                n += 1
                agree += int(a["is_xrd_agree"])
                if a.get("peak_agreement", {}).get("f1") is not None:
                    f1s.append(a["peak_agreement"]["f1"])
            out.append({"config": cfg, "concurrency": conc, "trial": trial, "figures": n,
                        "is_xrd_agree": agree,
                        "peak_f1_mean": statistics.mean(f1s) if f1s else None})
    return out


def _fmt(v: Any, nd: int = 1) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def write_summary_md(path: Path, env: dict, runs: list[dict], agree: dict,
                     self_agree: list[dict] | None = None) -> None:
    sim = env.get("simulated")
    lines = [
        "# Detailed-analysis benchmark summary",
        "",
        f"- **Data kind:** {'SIMULATED (mock server, performance model — not real inference)' if sim else 'MEASURED against a live endpoint'}",
        f"- Endpoint: `{env['endpoint']['base_url']}` backend=`{env['endpoint']['backend']}` model=`{env['endpoint']['analysis_model']}`",
        f"- Commit: `{env['git_commit']}`  Dataset: `{env['dataset']}` ({env['figures']} figures, ground truth: {env['ground_truth_kind']})",
        f"- Started: {env['started_utc']}",
        "",
        "## Latency / tokens / throughput",
        "",
        "| config | conc | trial | cache | fig/h | analyze p50 s | p90 s | out tok (mean) | in tok (mean) | classify out tok (sum) | dec tok/s | TTFT s | req | trunc | fail |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        lines.append("| " + " | ".join([
            r["config"], str(r["concurrency"]), str(r["trial"]), r["cache"],
            _fmt(r["figures_per_hour"], 0), _fmt(r["analyze_latency_s"]["median"]),
            _fmt(r["analyze_latency_s"]["p90"]), _fmt(r["analyze_completion_tokens"]["mean"], 0),
            _fmt(r["analyze_prompt_tokens"]["mean"], 0),
            _fmt(r["classify_completion_tokens"]["sum"], 0),
            _fmt(r["decode_tokens_per_s_median"], 2), _fmt(r["ttft_s_median"], 2),
            str(r["requests"]["analyze"] + r["requests"]["classify"]),
            str(r["requests"]["truncated"]), str(r["failed_figures"]),
        ]) + " |")
    lines += ["", "`out tok`/`in tok` are per analysis request; `dec tok/s` is the median over "
              "analysis requests of (completion−1)/(latency−TTFT) when streamed (`--stream`), "
              "otherwise completion/latency (includes prefill and queueing, so it understates "
              "decode speed for short outputs).",
              "", "## Scientific accuracy vs ground truth (trial 0, cold)", "",
              "| config | conc | is_xrd acc | curve count acc | label acc | peak P@0.5 | R@0.5 | F1@0.5 | F1@0.25 | MAE ° | comp F1 | SG F1 | phase F1 | halluc. lit |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        a = r.get("accuracy")
        if not a or r["trial"] != 0 or r["cache"] != "cold":
            continue
        p5, p25 = a.get("peaks@0.5", {}), a.get("peaks@0.25", {})
        lines.append("| " + " | ".join([
            r["config"], str(r["concurrency"]), _fmt(a.get("is_xrd_accuracy"), 2),
            _fmt(a.get("curve_count_accuracy"), 2), _fmt(a.get("curve_label_accuracy"), 2),
            _fmt(p5.get("precision"), 2), _fmt(p5.get("recall"), 2), _fmt(p5.get("f1"), 2),
            _fmt(p25.get("f1"), 2), _fmt(p5.get("mae_deg"), 2),
            _fmt(a.get("composition", {}).get("f1"), 2), _fmt(a.get("space_group", {}).get("f1"), 2),
            _fmt(a.get("phases", {}).get("f1"), 2), _fmt(a.get("hallucinated_literature_fields"), 0),
        ]) + " |")
    if agree:
        lines += ["", "## Agreement with baseline (NOT ground truth)", "",
                  "| config | figures | is_xrd agree | mean peak-set F1 vs baseline |", "|---|---|---|---|"]
        for cfg, a in agree.items():
            lines.append(f"| {cfg} | {a['figures']} | {a['is_xrd_agree']} | {_fmt(a.get('peak_f1_mean'), 2)} |")
    if self_agree:
        lines += ["", "## Trial-to-trial agreement (noise floor; trial N vs trial 0, cold)", "",
                  "| config | conc | trial | figures | is_xrd agree | mean peak-set F1 vs trial 0 |",
                  "|---|---|---|---|---|---|"]
        for a in self_agree:
            lines.append(f"| {a['config']} | {a['concurrency']} | {a['trial']} | {a['figures']} | "
                         f"{a['is_xrd_agree']} | {_fmt(a.get('peak_f1_mean'), 2)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "benchmarks/datasets/synthetic/manifest.json")
    parser.add_argument("--configs", default="baseline,optimized")
    parser.add_argument("--concurrency", default="1", help="comma list, e.g. 1,4,8")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--warm", action="store_true",
                        help="also re-run each trial with the warm cache")
    parser.add_argument("--stream", action="store_true", help="stream to measure TTFT")
    parser.add_argument("--cases", default="", help="comma list of case_ids to include")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--simulated", action="store_true",
                        help="endpoint is benchmarks.mock_server (reads its time scale)")
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args(argv)

    from figure_analysis.llm_backend import resolve_endpoint

    if not args.manifest.is_file():
        from benchmarks.synthetic import build_dataset

        build_dataset(args.manifest.parent)
    manifest, cases = load_manifest(args.manifest)
    if args.cases:
        wanted = {c.strip() for c in args.cases.split(",")}
        cases = [c for c in cases if c["case_id"] in wanted]
    experiments = load_experiments(args.configs)
    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    endpoint = resolve_endpoint()

    time_scale = 1.0
    if args.simulated:
        import requests

        mock_cfg = requests.get(endpoint.base_url + "/mock/config", timeout=10).json()
        time_scale = float(mock_cfg["perf"]["time_scale"])

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or (ROOT / "benchmarks/results" / (("sim_" if args.simulated else "") + stamp))
    out.mkdir(parents=True, exist_ok=True)
    try:
        from benchmarks.tokens import get_counter

        tokenizer_name = get_counter().name
    except Exception:
        tokenizer_name = None
    env = {
        "started_utc": stamp, "simulated": args.simulated, "time_scale": time_scale,
        "git_commit": _git_commit(), "dataset": manifest.get("dataset"),
        "dataset_version": manifest.get("version"),
        "ground_truth_kind": manifest.get("ground_truth_kind", "unknown"),
        "figures": len(cases),
        "endpoint": {"backend": endpoint.backend, "base_url": endpoint.base_url,
                     "analysis_model": endpoint.analysis_model,
                     "triage_model": endpoint.triage_model, "api_style": endpoint.api_style,
                     "timeout_s": endpoint.timeout_s},
        "experiments": [e.__dict__ for e in experiments], "concurrency": levels,
        "trials": args.trials, "stream": args.stream, "offline_tokenizer": tokenizer_name,
        "host": {"python": platform.python_version(), "platform": platform.platform(),
                 "cpus": os.cpu_count()},
    }
    if args.simulated:
        env["mock_config"] = mock_cfg
    (out / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    trace_path = out / "calls.jsonl"
    runs: list[dict] = []
    all_rows: list[dict] = []
    cache_root = Path(tempfile.mkdtemp(prefix="xrd_bench_cache_"))
    try:
        for exp in experiments:
            for level in levels:
                for trial in range(args.trials):
                    cache_dir = cache_root / f"{exp.name}_c{level}_t{trial}"
                    passes = ["cold", "warm"] if args.warm else ["cold"]
                    for cache in passes:
                        ctx = RunContext(exp, level, trial, cache, cache_dir, time_scale)
                        print(f"[bench] {exp.name} conc={level} trial={trial} {cache} ...",
                              flush=True)
                        result = run_one(ctx, cases, stream=args.stream, trace_path=trace_path)
                        summary = summarize_run(ctx, result)
                        runs.append(summary)
                        all_rows.extend(result["rows"])
                        with (out / "figures.jsonl").open("a", encoding="utf-8") as fh:
                            for row in result["rows"]:
                                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        print(f"[bench]   wall={summary['wall_s']:.1f}s "
                              f"fig/h={_fmt(summary['figures_per_hour'], 0)} "
                              f"out_tok_mean={_fmt(summary['analyze_completion_tokens']['mean'], 0)} "
                              f"failed={summary['failed_figures']}", flush=True)
    finally:
        if not args.keep_cache:
            shutil.rmtree(cache_root, ignore_errors=True)

    agree = agreement_vs_baseline(all_rows) if any(e.name == "baseline" for e in experiments) else {}
    self_agree = trial_self_agreement(all_rows)
    (out / "runs.json").write_text(json.dumps({"runs": runs, "agreement_vs_baseline": agree,
                                               "trial_self_agreement": self_agree},
                                              indent=2), encoding="utf-8")
    write_summary_md(out / "summary.md", env, runs, agree, self_agree)
    print(f"[bench] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
