# GPU_VALIDATION — validating the detailed-analysis optimizations on the DGX Spark

Everything in this branch was developed on a CPU-only container with **no
access to the inference server**. Nothing here has been measured on the GPU.
This document is the procedure that turns the hypotheses in
`OPTIMIZATION_REPORT.md` into measurements and decides what, if anything,
becomes the production default.

Production behavior is unchanged until you act: the default profile is
`baseline`, which sends byte-identical requests to the pre-optimization code
(commit `11432fa`).

---

## 0. What is being validated

| id | change | flag | expected effect (hypothesis) |
|---|---|---|---|
| H1 | compact output format `c1` (short keys, omitted empties, minified) | `XRD_ANALYSIS_MODE=compact` | ~60% fewer analysis output tokens → ~60% less decode time per XRD figure |
| H2 | compact system prompt (no embedded schema) | (part of compact mode) | ~2.1k fewer text prompt tokens per analysis call (prefill only; small) |
| H3 | bounded generation + one escalation on truncation | `XRD_ANALYSIS_MAX_TOKENS`, `..._CEILING` | removes runaway generations; no effect on normal outputs |
| H4 | compact classify (no `reason`) | `XRD_CLASSIFY_COMPACT=1` | classify output ~32 → ~11 tokens |
| H5 | skip classify when the caption is clearly XRD | `XRD_SKIP_CLASSIFY_ON_XRD_CAPTION=1` | one fewer request (image prefill + decode) per such figure |
| H6 | whitespace trim before encoding | `XRD_TRIM_WHITESPACE=1` | 0–8% fewer image tokens on real crops (small) |
| H7 | request concurrency (vLLM continuous batching) | `LLM_MAX_CONCURRENCY`, `--paper-workers` | aggregate throughput rises with batch size while per-request decode slows less than linearly |
| H8 | guided decoding with a bounded schema | `XRD_RESPONSE_FORMAT=json_schema` | fewer malformed outputs; may cost some speed |
| H9 | smaller analysis image | `XRD_ANALYSIS_MAX_SIDE=1536/1280` | fewer image tokens; **risk to peak-position precision** |

`XRD_ANALYSIS_PROFILE=optimized` = H1–H6 with json_object, `max_tokens` 1536,
ceiling 4096, image side 2048. The output written to
`<paper>.figure_analysis.json` has the same schema in every profile: compact
responses are expanded back into `FigureAnalysisResult` before anything is
saved.

Why decode is the target: a 27B model in BF16 is ~54 GB of weights; GB10
memory bandwidth is ~273 GB/s, so single-stream decode is bounded near
5 tok/s — consistent with the ~4.3 tok/s you observed. Each output token
costs ~0.23 s at batch 1; prefill of a few thousand tokens costs a few
seconds. Output tokens and batching are therefore the two levers.

---

## 1. Prerequisites

On the **pipeline host** (laptop or wherever the repo runs):

```bash
git fetch origin claude/magical-mayer-r37fa0
git checkout claude/magical-mayer-r37fa0
python -m pip install -r requirements.txt
git submodule update --init          # PlotDigitizer (only needed for the full pipeline)
python -m pytest -q tests/           # expect all passing (OCR tests skip without tesseract)
```

On the **DGX Spark**: a running vLLM server as in `docs/QWEN_DGX_SPARK.md`,
reachable from the pipeline host (SSH tunnel to `127.0.0.1:8000`). Add, if
your vLLM build accepts them (check `vllm serve --help`):

* `--max-num-seqs 16` — upper bound on concurrent sequences (needed for H7)
* prefix caching on (default in recent vLLM V1 engines; otherwise
  `--enable-prefix-caching`) — the system prompt is shared across requests
* `--limit-mm-per-prompt '{"image": 1}'` — one image per request

Record the exact serve command; you will paste it into the results.

### Environment variables (pipeline host)

```bash
export LLM_BACKEND=qwen
export QWEN_BASE_URL=http://127.0.0.1:8000/v1
export QWEN_MODEL=Qwen/Qwen3.5-27B        # the --served-model-name
export QWEN_API_KEY=EMPTY
export LLM_TIMEOUT=600                    # generous: long baseline outputs at batch>1
export LLM_MAX_RETRIES=2
# Optional, for exact Qwen token counts in the offline study (no download needed
# if you already have the model directory locally):
# export XRD_TOKENIZER_JSON=/path/to/Qwen3.5-27B/tokenizer.json
```

`run_benchmark` sets `LLM_MAX_CONCURRENCY`, `XRD_ANALYSIS_PROFILE`, the cache
directory and the trace path itself for each run; do not set them globally.

### Preflight (2 minutes)

```bash
curl -s $QWEN_BASE_URL/models | python3 -m json.tool          # model id matches QWEN_MODEL
XRD_LIVE_QWEN_TEST=1 python -m pytest tests/test_llm_backend.py::LiveQwenIntegrationTests -v
# Harness check against one synthetic figure, both profiles:
python -m benchmarks.run_benchmark --configs baseline,optimized \
  --cases syn_single_tio2,nonxrd_bar --out benchmarks/results/gpu_00_preflight
```

Proceed only if `summary.md` shows `fail 0` for both configs.

---

## 2. Experiment order

Run in this order; each step's outcome decides whether the next is worth
running. Every command writes a self-contained directory under
`benchmarks/results/` (environment, per-request JSONL, per-figure JSONL,
aggregates, summary). Commit those directories (they are small) on the
branch together with your notes.

Cold cache is the default (each run gets a fresh response cache), so
repeated trials really hit the server.

### Step 1 — Baseline reproduction (≈ 25 min)

```bash
python -m benchmarks.run_benchmark --configs baseline --concurrency 1 --trials 2 --stream \
  --out benchmarks/results/gpu_01_baseline
```

Check in `summary.md` / `calls.jsonl`:
* `dec tok/s` (streamed: excludes prefill) ≈ 4–5 tok/s. If it is far off,
  stop and investigate the server before anything else.
* TTFT per analysis call (prefill + queue) — note it.
* "Trial-to-trial agreement" table (trial 1 vs trial 0): this is the
  **noise floor**. Differences between configs smaller than this spread are
  not real.

The synthetic figures produce shorter outputs than real papers (~300 vs the
~900–1000 tokens you observed), so also do Step 5's baseline run on real
figures before judging absolute times.

### Step 2 — Core comparison at concurrency 1 (≈ 45 min)

```bash
python -m benchmarks.run_benchmark --configs benchmarks/configs/gpu_core.json \
  --concurrency 1 --trials 3 --stream --out benchmarks/results/gpu_02_core
```

Configs: `baseline`, `compact_only` (H1–H3 only), `optimized` (H1–H6).
This isolates the output-format effect from the classify-gate changes.

### Step 3 — Concurrency sweep (≈ 60 min)

```bash
python -m benchmarks.run_benchmark --configs baseline,optimized \
  --concurrency 1,2,4,8 --trials 1 --stream --out benchmarks/results/gpu_03_concurrency
```

Look at `fig/h` vs concurrency and p90 latency. Also watch the server log /
`nvidia-smi` for KV-cache preemption or OOM. If 8 is still scaling, add 12
and 16 (bounded by `--max-num-seqs`).

### Step 4 — Ablations at the chosen concurrency C (≈ 60 min)

```bash
python -m benchmarks.run_benchmark --configs benchmarks/configs/gpu_ablation.json \
  --concurrency C --trials 2 --stream --out benchmarks/results/gpu_04_ablation
```

`optimized_json_schema` (H8), `optimized_no_trim` (H6), `optimized_side1536`,
`optimized_side1280` (H9), `baseline_guarded` (H3 applied to baseline). If
vLLM rejects `json_schema` with HTTP 400, the client falls back to
`json_object` automatically: check `calls.jsonl` for a second request with
a different format, and treat H8 as unsupported on this build.

### Step 5 — Real figures (≈ 1–2 h incl. annotation)

Build a dataset from papers you already processed (any results root of
`scrape_and_digitize.py`), annotate 20–40 figures by hand from the images
(instructions in `benchmarks/datasets/real/README.md`), then:

```bash
python -m benchmarks.make_real_manifest results/ --limit 40 --seed 0 --copy-images \
  --out benchmarks/datasets/real/manifest.json \
  --annotations benchmarks/datasets/real/annotations.json
python -m benchmarks.run_benchmark --manifest benchmarks/datasets/real/manifest.json \
  --configs benchmarks/configs/gpu_core.json --concurrency 1 --trials 2 --stream \
  --out benchmarks/results/gpu_05_real
```

If you add `optimized_side1280` etc. here, do it only after the core
configs pass. Without annotations, the summary still reports agreement with
the baseline config — useful, but **not** accuracy.

The real-figure dataset stays local (git-ignored); commit only the results
directory.

### Step 6 — End-to-end pipeline on a few PDFs (≈ 1 h)

Same 3–5 PDFs, two output roots, everything else identical:

```bash
XRD_LLM_TRACE=results_base/llm_trace.jsonl LLM_MAX_CONCURRENCY=1 \
  python scripts/scrape_and_digitize.py papers/ results_base/ --analysis-profile baseline --overwrite
XRD_LLM_TRACE=results_opt/llm_trace.jsonl LLM_MAX_CONCURRENCY=C \
  python scripts/scrape_and_digitize.py papers/ results_opt/ --analysis-profile optimized \
  --paper-workers 2 --enrich-workers C --overwrite
python -m benchmarks.compare_results results_base/ results_opt/ \
  --out benchmarks/results/gpu_06_e2e_compare.json
```

(`mkdir -p results_base results_opt` first so the trace file can be created.)
This checks the real enrichment path (GROBID context, resume, checkpoints,
file moves) and gives per-paper wall time and token totals
(`enrichment_metrics` in each `digitization_manifest.json`).

---

## 3. Acceptance criteria

Judge accuracy on ground truth (synthetic + annotated real), and use
agreement-with-baseline only as supporting evidence. "Δ" is candidate minus
baseline, averaged over trials. If the baseline's own trial-to-trial spread
(Step 1) is larger than a threshold below, use the spread as the threshold.

### Promote `compact_only` / `optimized` only if ALL hold

Scientific (real annotated set **and** synthetic set):

| metric (summary.md) | requirement |
|---|---|
| peak F1 @0.5° | Δ ≥ −0.02 |
| peak recall @0.5° | Δ ≥ −0.03 |
| peak F1 @0.25° | Δ ≥ −0.03 (position precision) |
| peak MAE ° | Δ ≤ +0.05° |
| is_xrd accuracy | no more than 1 additional error per 40 figures |
| curve count accuracy, label accuracy | Δ ≥ −0.05 |
| composition / space-group / phase F1 | Δ ≥ −0.05 |
| hallucinated literature fields | not higher than baseline |
| failed figures | not higher than baseline |
| truncations after escalation (`finish_reason=length` on the last attempt) | 0 |

Performance (Step 2 and Step 5, concurrency 1):

| metric | requirement |
|---|---|
| analyze p50 latency (XRD figures) | ≥ 30% lower than baseline |
| analysis completion tokens (mean) | ≥ 40% lower than baseline |

For H5 (classify skip): in Step 5, count figures whose caption hint was
`likely_xrd` but whose ground truth is non-XRD. Accept only if the detailed
analysis returned `is_xrd=false` for all of them (it is the same model making
the same decision, but verify).

### Concurrency (H7)

Choose `C` = the smallest concurrency reaching ≥ 90% of the best `fig/h`,
with zero failures/timeouts and p90 analyze latency < `LLM_TIMEOUT / 2`.
Accuracy at C must meet the table above versus concurrency 1 (batching can
change numerics slightly; temperature is 0).

### Ablations

* **H8 json_schema**: adopt only if no 400 fallbacks, accuracy within the
  table, and p50 latency not worse than json_object by more than 5%.
* **H9 image side**: adopt a smaller side only if peak F1@0.25 Δ ≥ −0.02 and
  MAE Δ ≤ +0.03° **on real figures** (synthetic figures are too clean to
  judge this). Peak positions must come from the image itself; never trade
  away resolution because digitized curves exist.
* **H6 trim**: keep if `optimized` vs `optimized_no_trim` accuracy is equal;
  the saving is small either way.
* **H3 guard on baseline** (`baseline_guarded`): adopt if accuracy equals
  baseline and truncations are 0; it only bounds runaway generations.

### Reject / roll back if any of

* any schema violation (`compare_results` `schema_violations > 0`),
* systematic loss of a field class (e.g. lattice parameters or FWHM present
  in baseline but consistently empty in compact on real figures — check the
  per-figure `analysis` in `figures.jsonl`),
* truncation escalations on more than 5% of XRD figures (raise
  `XRD_ANALYSIS_MAX_TOKENS` and re-test rather than accept),
* results that cannot be reproduced on a second trial.

---

## 4. Promotion

Promote by configuration, not by code change, first:

```bash
# .env / compose / shell
XRD_ANALYSIS_PROFILE=optimized        # or individual XRD_* variables
LLM_MAX_CONCURRENCY=C
XRD_ENRICH_WORKERS=C                  # figures in flight within one paper
XRD_PAPER_WORKERS=2                   # papers in flight (GROBID stays serial)
```

For a single component, set only its variable (e.g. `XRD_ANALYSIS_MODE=compact`
plus the token bounds) and leave the profile at `baseline`.

After a period of clean production use, make it the code default by
changing the fallback in `figure_analysis/analysis_settings.py`
(`AnalysisSettings.resolve`: `... or "baseline"`) and update
`docs/QWEN_DGX_SPARK.md` and the README. Keep the `baseline` profile
forever as the reference.

Resume behavior: the enrichment fingerprint includes the analysis prompt
version (`v7` for baseline, `v7+c1` for compact), so switching profiles
re-analyzes figures on the next run instead of mixing outputs. The response
cache is content-addressed (prompt, schema, options and image bytes are in
the key), so the two profiles never share cached answers.

## 5. Revert

```bash
unset XRD_ANALYSIS_PROFILE XRD_ANALYSIS_MODE XRD_RESPONSE_FORMAT \
      XRD_ANALYSIS_MAX_TOKENS XRD_ANALYSIS_MAX_TOKENS_CEILING XRD_ANALYSIS_MAX_SIDE \
      XRD_TRIM_WHITESPACE XRD_CLASSIFY_COMPACT XRD_SKIP_CLASSIFY_ON_XRD_CAPTION
export LLM_MAX_CONCURRENCY=1 XRD_PAPER_WORKERS=1
```

or pass `--analysis-profile baseline`. Requests are then identical to the
pre-optimization code. Outputs written by the optimized profile keep the
same schema; re-run with `--enrich-overwrite` if you want them regenerated
by baseline.

---

## 6. Expected output files

| path | content |
|---|---|
| `benchmarks/results/gpu_0N_*/environment.json` | endpoint, model, git commit, configs, tokenizer, host |
| `…/calls.jsonl` | one row per request: stage, tokens, latency, TTFT, finish_reason, attempt, image px/bytes |
| `…/figures.jsonl` | one row per figure per run: classify decision, analysis, error, GT scores |
| `…/runs.json` | aggregates per (config, concurrency, trial, cache) + agreement vs baseline |
| `…/summary.md` | the tables used for the criteria above |
| `benchmarks/results/gpu_06_e2e_compare.json` | end-to-end agreement + enrichment metrics |
| `results_*/llm_trace.jsonl` | per-request trace of the full pipeline |

Please also add to `PROGRESS.md`: the vLLM version and serve command, the
chosen C, and accept/reject for each of H1–H9 with the run directory that
supports it.

## 7. Known limitations of this validation

* The synthetic set is clean and simple (13 figures, 10 XRD); it is good for
  exact scoring and regression, not for estimating real-world accuracy.
* Real-figure accuracy rests on your annotations; peak positions read by
  eye carry ~0.1–0.2° uncertainty, which is why 0.5° is the primary
  tolerance and 0.25° a secondary one.
* Offline token counts used proxy tokenizers (o200k_base and DeepSeek); the
  *relative* reduction agreed across both (−62/−63%), but absolute Qwen
  counts come only from server `usage` in these runs.
* The mock-server concurrency results in `benchmarks/results/simulated_*`
  rely on an **assumed** batching slowdown; Step 3 replaces them.
* Temperature is 0, but batched inference is not guaranteed bit-exact;
  repeat trials to measure the spread.
* Not covered: OpenAI backend timing (the profiles work there too; json_object
  and `max_tokens` behave the same, Responses API uses `max_output_tokens`),
  FP8/AWQ quantized weights, speculative decoding, other models. These are
  listed as follow-ups in `OPTIMIZATION_REPORT.md`.
