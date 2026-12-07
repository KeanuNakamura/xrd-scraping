# PROGRESS — XRD detailed-analysis optimization & refactor

Branch: `claude/magical-mayer-r37fa0`. Pre-optimization baseline commit: `11432fa`
(the `baseline` analysis profile reproduces its requests byte-for-byte).

Documents: [`OPTIMIZATION_REPORT.md`](OPTIMIZATION_REPORT.md) ·
[`REFACTORING_REPORT.md`](REFACTORING_REPORT.md) ·
[`GPU_VALIDATION.md`](GPU_VALIDATION.md) · [`benchmarks/README.md`](benchmarks/README.md)

## Status

| Area | State |
|------|-------|
| Repo audit + pipeline map | done (OPTIMIZATION_REPORT §1) |
| Offline baseline: token accounting (2 proxy tokenizers) | done, MEASURED (`benchmarks/results/token_study*`) |
| Offline baseline: CPU costs | done, MEASURED (`benchmarks/results/cpu_profile`) |
| Shared LLM transport (`figure_analysis/llm_transport.py`) | done |
| Compact output mode (`figure_analysis/compact.py`) | done, opt-in (`XRD_ANALYSIS_PROFILE=optimized`) |
| Compact classify + caption-based classify skip | done, opt-in |
| Bounded generation + truncation escalation | done, opt-in |
| Content-addressed analysis cache | done (all profiles; correctness fix) |
| Bounded retry policy, no nested retries | done (all profiles) |
| Enrichment moved to `figure_analysis/enrichment.py` | done |
| Paper layout helpers moved to `figure_analysis/paper_layout.py` | done |
| Checkpoint/resume caption-loss bug | fixed |
| Paper-level concurrency (`--paper-workers`, serial GROBID) | done, default 1 |
| `--analysis-profile` on both CLIs | done, default baseline |
| Deployment env knobs (compose, .env.example, k8s) | done, baseline defaults |
| Dead code (Finder duplicates, unused `extractors/`) | removed |
| Benchmark framework (`benchmarks/`) | done |
| Synthetic ground-truth dataset (13 figures) | done |
| Real-figure dataset builder + annotation template | done (needs your figures + labels) |
| Mock vLLM server + simulated concurrency sweep | done, SIMULATED |
| End-to-end result comparison (`compare_results.py`) | done |
| Tests | 248 pass, 33 skip (OCR, tesseract missing) |
| Reports + GPU_VALIDATION.md | done |
| **GPU validation** | **not started; needs the DGX Spark (GPU_VALIDATION.md)** |

## What is measured vs not

* MEASURED offline: compact answers are 62–63% fewer output tokens than
  the baseline's pretty JSON on the same content (two tokenizers). The
  analysis text prompt drops 2802 → 732 tokens, classify output 32 → 11.
  CPU work is < 0.1% of a request.
* SIMULATED: request counts (23 → 13 for 13 figures), lossless expansion,
  harness behavior under concurrency.
* NOT measured: GPU latency, real batching gains, model accuracy in compact
  mode. Defaults stay `baseline` until GPU_VALIDATION.md criteria pass.

## Next steps (on the DGX Spark)

1. GPU_VALIDATION.md Steps 1–3 (baseline reproduction, core comparison,
   concurrency sweep): ~2–3 h of unattended runs.
2. Annotate 20–40 real figures; Step 5.
3. Record accept/reject per hypothesis H1–H9 below with the run directory.

| hypothesis | result | evidence (run dir) |
|---|---|---|
| H1 compact output | pending | |
| H2 compact prompt | pending | |
| H3 bounded generation | pending | |
| H4 compact classify | pending | |
| H5 caption classify skip | pending | |
| H6 whitespace trim | pending | |
| H7 concurrency C = ? | pending | |
| H8 json_schema | pending | |
| H9 smaller image | pending | |

vLLM version / serve command used: _(fill in)_

## Resume commands (development)

```bash
pip install -r requirements.txt   # on Debian's Python, drop the pip==/setuptools== pins
git submodule update --init       # PlotDigitizer
python -m pytest -q tests/
python -m benchmarks.token_study  # offline; proxy tokenizer or chars/3.6 fallback
```

## Decisions log

- Production default stays `baseline`. Everything new is opt-in
  (`XRD_ANALYSIS_PROFILE=optimized` or individual `XRD_*` variables) until
  validated on the DGX Spark.
- Output tokens and batching are the levers (decode is memory-bandwidth
  bound at ~4–5 tok/s); CPU and prefill work were only trimmed where free.
- Image resolution stays 2048 px: peak positions must be read from the
  image, and resolution limits position precision. Smaller sides are
  ablations only.
- Two-stage refinement, per-attribute parallel calls, a paper-context call
  and CV/digitized-curve peak hints were rejected (OPTIMIZATION_REPORT §5).
- Offline token counts use proxies (o200k_base, DeepSeek BPE from a pip
  wheel) because Hugging Face is unreachable from the dev container. Qwen
  counts must come from server `usage` (recorded in `calls.jsonl`).
- GROBID stays serialized under `--paper-workers` (its fulltext endpoint is
  fragile under concurrency, per `k8s/run.sh`).
- Real-figure datasets are git-ignored (publisher images, personal labels).

## Known issues / notes

- Tesseract is not installed in the dev container, so OCR tests skip (33,
  the same as before).
- The published Docker image (`keanu375/xrd-pipeline:v3` in compose.yaml)
  predates this branch. The new environment variables have no effect until
  the image is rebuilt (CI publishes it on pushes to `main`).
- The synthetic figures produce shorter answers (~300 tokens baseline) than
  real papers (~900–1000), so absolute times from the synthetic set
  understate production. Use the real-figure run for absolute numbers.
- Pushing from the dev session failed with HTTP 403 (the GitHub App lacks
  access to the repository). All commits are on the local branch.
