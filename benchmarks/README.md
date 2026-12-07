# benchmarks/

Reproducible measurement of the detailed-analysis path: latency, tokens,
throughput, and scientific accuracy. The step-by-step DGX Spark procedure is
in [`../GPU_VALIDATION.md`](../GPU_VALIDATION.md); this file is the reference.

| file | what it does | needs a GPU? |
|---|---|---|
| `synthetic.py` | renders 13 figures with exact ground truth (`datasets/synthetic/`) | no |
| `make_real_manifest.py` | builds a dataset from real pipeline output (+ optional human labels) | no |
| `score.py` | peak matching (1-to-1, ±0.25/0.5/1.0°), curve association, set F1, hallucination counts | no |
| `run_benchmark.py` | runs the **production** classify → analyze path per figure under configs × concurrency × trials | live endpoint (or mock) |
| `mock_server.py` | OpenAI-compatible **simulator** (batched-decode performance model + oracle answers) | no |
| `token_study.py` | offline token accounting of prompts/outputs/images with a proxy tokenizer | no |
| `cpu_profile.py` | CPU-side costs around each request (image prep, parsing, checkpoint writes) | no |
| `configs/*.json` | experiment sets for the GPU runs | – |

## Labels used throughout

* **MEASURED** — produced against a real inference server, or offline
  measurements of CPU time / token counts on exact request text.
* **SIMULATED** — produced against `mock_server.py`. Validates harness,
  request counts and token volumes; says nothing about real speed or accuracy.
* **ESTIMATED** — arithmetic from measured token counts and an assumed rate
  (e.g. 4.3 tok/s single-stream decode).

`summary.md` states the data kind at the top; `--simulated` sets it.

## Experiment configs

Built-ins (`--configs a,b,c`) and JSON files (`--configs configs/gpu_core.json`)
can be mixed. A JSON file is a list of
`{"name", "profile", "overrides": {AnalysisSettings fields}, "env": {...}}`.

| name | what changes vs baseline |
|---|---|
| `baseline` | nothing — the pre-optimization request, byte-for-byte |
| `baseline_guarded` | + `max_tokens` 3072 (ceiling 6144); reliability guard only |
| `compact_only` | compact output format + bounded tokens; classify unchanged |
| `optimized` | compact + bounded + whitespace trim + compact classify + caption-based classify skip |
| `optimized_json_schema` | optimized with vLLM guided decoding (`json_schema`, bounded arrays) |
| `optimized_no_trim` | optimized without whitespace trimming |
| `optimized_side1536/1280/1024` | optimized with a smaller analysis image |

## Outputs (`--out`, default `results/<UTC timestamp>/`)

* `environment.json` — endpoint, model, commit, configs, tokenizer, host, data kind
* `calls.jsonl` — one row per HTTP request: stage, prompt/completion tokens,
  latency, TTFT (with `--stream`), finish_reason, attempt, image px/bytes
* `figures.jsonl` — one row per figure per run: wall time, classify decision,
  dataset-format analysis, error, scores
* `runs.json` — aggregates per (config, concurrency, trial, cache state)
* `summary.md` — latency/token/throughput table, accuracy vs ground truth,
  agreement with baseline

## Quick local check (no GPU)

```bash
python -m benchmarks.mock_server --port 8011 --time-scale 0.002 &
LLM_BACKEND=qwen QWEN_BASE_URL=http://127.0.0.1:8011/v1 QWEN_MODEL=mock QWEN_API_KEY=EMPTY \
  python -m benchmarks.run_benchmark --configs baseline,optimized --concurrency 1,4 --simulated \
  --out /tmp/bench_sim
```

`pytest tests/integration` runs the same thing in seconds.

Simulated timings are only meaningful with `--time-scale` ≥ 0.002. The
server's scheduler tick is 4 ms of real time, i.e. `0.004 / time_scale`
simulated seconds, so very small scales (as used by the fast tests) make
latency/TTFT/decode-rate columns coarse and noisy. Token counts and request
counts are exact at any scale.

## Archived results in `results/`

| dir | kind |
|---|---|
| `token_study/` | MEASURED token counts (o200k_base proxy tokenizer); seconds are ESTIMATED |
| `token_study_deepseek_proxy/` | same with a second proxy tokenizer (robustness check) |
| `cpu_profile/` | MEASURED CPU timings on the CPU-only development container |
| `simulated_concurrency_sweep/` | SIMULATED; see its README for the assumed performance model |
