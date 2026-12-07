# OPTIMIZATION_REPORT — detailed XRD figure analysis

Branch `claude/magical-mayer-r37fa0`, baseline commit `11432fa`.

**Evidence labels used in this report**

* **MEASURED** — offline measurements made on this branch: token counts of
  exact request/response text with proxy tokenizers, CPU timings on the
  development container, unit/integration test outcomes.
* **SIMULATED** — results from `benchmarks/mock_server.py`, a performance
  model with an *assumed* batching curve. They validate plumbing and request
  counts, not speed or accuracy.
* **ESTIMATED** — arithmetic from measured token counts and the observed
  4.3 tok/s decode rate.
* **HYPOTHESIS** — expected but untested; `GPU_VALIDATION.md` lists the test.

No inference server was accessed. **No GPU latency or model-accuracy figure
in this report is measured.** Every optimization is opt-in; the production
default (`baseline` profile) sends byte-identical requests to `11432fa`.

---

## 1. Where the time goes

### Pipeline map (per paper)

```
GROBID fulltext + crops (CPU, seconds)
  → per figure: caption hint (regex, µs)
      → classify request   (image ≤1280 px, ~32 output tokens)        [LLM]
      → detailed analysis  (image ≤2048 px, ~900–1000 output tokens)   [LLM]  ← dominant
  → optional paper-level synthesis                                      [LLM]
  → optional triage / digitize (CPU)
```

Before this branch, papers ran one at a time, figures within a paper used 1
worker on qwen (4 on OpenAI), and `LLM_MAX_CONCURRENCY` defaulted to 1 for
qwen. So the vLLM server only ever saw one sequence at a time.

### Why decode dominates (ESTIMATED from hardware figures)

Qwen3.5-27B in BF16 ≈ 54 GB of weights. At batch 1, every output token
reads all of them: 273 GB/s ÷ 54 GB ≈ 5 tok/s upper bound, and the observed
rate was ~4.3 tok/s. At ~950 output tokens per detailed analysis, that is
**~220 s of decode per XRD figure**. Prefill of ~5–6k prompt tokens (text +
1.3–3.5k image tokens) is compute-bound and takes seconds, not minutes.

Consequences:

1. **Fewer output tokens** is the most direct lever: each saved token saves
   ~0.23 s at batch 1.
2. **Batching** is the other lever. Decode at batch 1 leaves compute idle;
   with B sequences in flight, each token step reads the weights once for all
   B. Aggregate throughput should rise substantially until KV-cache traffic or
   compute limits are reached (HYPOTHESIS H7; the size of the gain must be
   measured).
3. Image tokens, prompt length and CPU work are second-order. They are
   still trimmed where it costs nothing.

### CPU side (MEASURED, `benchmarks/results/cpu_profile/`)

| operation (single core, dev container) | median |
|---|---|
| classify image prep, old (PNG encode twice: hash + request) | 15–28 ms |
| classify image prep, new (encode once, hash the same bytes) | 7–14 ms |
| analysis image prep, cold (decode + LANCZOS + PNG) | 61–177 ms |
| analysis image prep, memoised (repair / truncation retry) | 0.013 ms |
| + whitespace trim | +18–42 ms |
| resume fingerprint (file sha256) | 0.2 ms |
| response parse + compact expansion + validation | 0.07 ms |
| checkpoint write, 20-figure JSON | 0.5 ms |

All of these are < 0.1% of a ~220 s analysis call. CPU optimization is not
worth more effort; the encode-once and memoisation changes are kept because
they are free.

---

## 2. Token accounting (MEASURED offline)

`benchmarks/token_study.py` renders the exact requests each profile sends
and counts tokens with a proxy tokenizer (Hugging Face is unreachable from
the dev container, so Qwen's tokenizer was not available). Outputs are the
same scientific answer (the synthetic ground truth) serialized the way each
profile asks for it. Two independent tokenizers were used to check
robustness.

Mean over the 10 synthetic XRD figures:

| | o200k_base | DeepSeek BPE |
|---|---|---|
| baseline output (pretty JSON, as the model tends to emit with the embedded indent=2 schema) | 312 | 305 |
| baseline output, minified | 201 | 217 |
| **compact `c1` output** | **114** | **116** |
| reduction vs pretty | **−63%** | **−62%** |
| reduction vs minified | −43% | −47% |

Other request components (o200k_base):

| | baseline | optimized |
|---|---|---|
| analysis text prompt (system + user, chat path) | 2802 | 732 |
| classify output | 32 | 11 |
| non-XRD analysis output | 75 | 5 |
| image tokens, real example crops @2048 (Qwen-VL 28×28 patch estimate) | 1270–3500 | same (trim saves 0–8%) |
| image tokens @1280 | — | 780–1930 (ablation only) |

The synthetic answers are shorter than real-paper outputs (~300 vs the
~900–1000 tokens observed in production), because real figures have more
curves, more peaks and more literature fields. The compression comes from
the format (keys, whitespace, empty fields), not from dropping content, so
the *relative* reduction is expected to carry over (HYPOTHESIS H1).
`benchmarks/results/token_study*/` has the per-case tables.

### ESTIMATED per-figure effect at batch 1 (4.3 tok/s)

| | baseline | optimized | note |
|---|---|---|---|
| synthetic XRD figure, decode | 72 s | 26 s | from the token table |
| production-size output (~950 tok) | ~220 s | ~85 s | assumes the measured −62% holds |
| classify (XRD caption) | ~7 s decode + prefill | skipped | H5 |
| prefill text saved | — | ~2.1k tokens/call | seconds, prompt-caching dependent |

---

## 3. What changed

### 3.1 Output-token reduction (the main lever)

**Compact output format `c1`** (`figure_analysis/compact.py`), behind
`XRD_ANALYSIS_MODE=compact` / profile `optimized`:

* Short keys (`x`=is_xrd, `s`=sample, `r`=x range, `c`=curves, `l`=label,
  `p`=peaks, `ph`=phases, `w`=width class, `f`/`g`=formula/space group,
  `fw`, `lp`, `pf`, `t`=trends). Empty/unknown fields are omitted, not written
  as `null`/`[]`. Minified, one line.
* Non-XRD figures answer `{"x":0}` (5 tokens instead of ~75).
* A compact system prompt (~680 tokens) restates the baseline's extraction
  rules (no invention, peaks read from the axis, reference sticks are not
  curves, literature fields only when stated) without the embedded JSON
  schema, plus one example line.
* `expand_compact()` deterministically converts the answer back into the
  existing `FigureAnalysisPayload`. It is tolerant (long keys, numeric
  strings, scalars where lists are expected, swapped axis bounds, peak
  objects). The dataset JSON written to disk is unchanged in shape.
  `compress_payload()` is its inverse; the round trip is tested to be
  lossless (`tests/test_compact_analysis.py`).
* Peaks are emitted at one decimal, which is what baseline post-validation
  already rounds to.
* A context hint ("Context reports no lattice parameters or profile
  function.") is added when a regex finds no such mention in
  caption/context, to discourage the model from inventing `lp`/`pf`. This
  is a behavioral nudge, not a gate. Its effect on recall of those fields
  must be checked on real figures (GPU_VALIDATION §3, "systematic loss of a
  field class").

**Classify** (`legacy/figure_triage.py`): compact variant without the
free-text `reason` (`max_tokens` 32, prompt version `v4_compact`) and,
in the optimized profile, **skipped entirely when the caption hint is
`likely_xrd`**. The detailed call returns `is_xrd` itself, so a mistaken
skip costs one analysis call and still yields the correct gate decision.

### 3.2 Bounded generation (reliability)

`max_tokens` on the first attempt (1536 in `optimized`). On
`finish_reason=length` the client retries **once** with the budget doubled,
up to the ceiling (4096). Partial JSON is never parsed or cached. This
bounds pathological repetition loops, which at 4.3 tok/s can otherwise burn
many minutes. The baseline profile still sends no `max_tokens` (it is
available as `baseline_guarded` for testing).

### 3.3 Concurrency

* `--paper-workers N` / `XRD_PAPER_WORKERS` processes PDFs concurrently.
  All papers share the process-wide `LLM_MAX_CONCURRENCY` semaphore, so the
  server load is set in one place. GROBID calls stay serialized
  (`XRD_GROBID_CONCURRENCY`, default 1), because GROBID's fulltext endpoint
  is fragile under parallel requests. Forced to 1 with `--digitize` /
  `--benchmark`. Default 1, so behavior is unchanged.
* `XRD_ENRICH_WORKERS` (figures within a paper) now defaults to
  `LLM_MAX_CONCURRENCY` on qwen instead of a hard 1, so raising the one knob
  is enough.
* Thread safety: client stats, the image memo, the pooled HTTP sessions and
  the trace sink are lock-protected; cache and checkpoint writes are atomic
  (temp file + rename).

Which concurrency to use is a measurement (GPU_VALIDATION Step 3). The
mock-server sweep (SIMULATED, assumed per-sequence slowdown 1+0.08·(B−1)):

| config | conc 1 | conc 4 | conc 8 |
|---|---|---|---|
| baseline fig/h | 36 | 129 | 187 |
| optimized fig/h | 80 | 307 | 396 |

This shows that the harness, the shared semaphore and the request pattern
behave as intended. The real curve on GB10 is unknown.

### 3.4 Requests and caching

* **Content-addressed response cache.** The key hashes backend, model,
  temperature, system prompt, user prompt, schema, request options and the
  image bytes. The old key was the figure file stem only, so a re-cropped
  figure, a prompt change or a model change could return a stale answer
  (correctness fix). Profiles never share entries. Invalid responses are not
  cached.
* **Retries** are an explicit bounded loop (`LLM_MAX_RETRIES`). Retries
  happen only on transient errors, rate limits and non-JSON gateway
  responses. The SDK's own retries are off, so retries are no longer nested
  (previously up to 4 tenacity attempts × SDK retries). A response-format
  fallback (json_schema → json_object → none) happens only on HTTP 400. A
  timeout used to trigger a second full request in another format, doubling
  the worst-case wait.
* **Repair** reuses the memoised image bytes.
* **Response formats**: `auto` (baseline behavior), `json_object`,
  `json_schema` (vLLM guided decoding with a schema whose arrays are bounded
  by `maxItems`), `none`.
* **Streaming** (`XRD_LLM_STREAM=1`) records time-to-first-token. It is
  off by default and only used for measurement.
* `<think>` blocks and code fences are stripped before parsing, in case a
  server ignores `enable_thinking=false`.

### 3.5 Images

Analysis images are prepared once per (path, mtime, size, options) and
memoised (LRU of 64 entries); the encoded bytes are identical to the old
encoder. Optional uniform-border trim (`XRD_TRIM_WHITESPACE`). Downscaling
below 2048 px is available only as an ablation: peak positions must be read
from the image, and resolution is the main determinant of position
precision.

### 3.6 Observability

`CallRecord` / `CallTrace` record every request: stage, prompt and
completion tokens, latency, TTFT, queue wait on the semaphore,
finish_reason, attempt, max_tokens, response format, image px/bytes.
`XRD_LLM_TRACE=path.jsonl` writes them during production runs, and
`enrichment_metrics` now carries per-stage token totals, the profile and
the classify-skip count.

---

## 4. Accuracy safeguards

* Baseline profile untouched and immutable; every comparison is against it.
* The same scoring code is used for synthetic (exact) and human-annotated
  real ground truth: 1-to-1 peak matching at ±0.25/0.5/1.0°, significant-peak
  recall (≥10% of curve max), minor true peaks not counted as false
  positives, Hungarian curve association, set F1 for composition / space
  group / phases, counts of hallucinated literature fields and of reference
  sticks reported as curves.
* Agreement-with-baseline and trial-to-trial agreement are reported
  separately and labeled as not-accuracy.
* Compact mode changes the *serialization* of the answer and the wording
  of the instructions; it does not remove any field from the schema. Model
  behavior under the new wording (H1) is the main accuracy risk and the
  first thing to validate.

---

## 5. Considered and not pursued

| idea | reason |
|---|---|
| Two-stage (cheap pass, then refine) | Adds a second decode for most figures; total output tokens go up, and refinement would need the image again. |
| Parallel per-attribute extraction (peaks / phases / literature as separate calls) | Same total output tokens plus repeated image prefill; only helps latency when batching is free, which is exactly what is unknown. |
| Paper-level context call before figures | Adds decode per paper without removing per-figure output. |
| Feeding CV-detected peaks or digitized curves as hints | No decode saving. Digitized curves are not reliable substitutes, and peak positions must come from the figure. |
| Dropping `trends` / literature fields | Would change the dataset. Kept; compact mode only stops spending tokens on empty fields. |
| Lower image resolution by default | Saves prefill only (not the bottleneck) and risks peak precision. Kept as an ablation. |

## 6. Follow-ups that need the GPU

In rough order of expected payoff (all HYPOTHESIS):

1. **Concurrency C** from Step 3, then `LLM_MAX_CONCURRENCY=C`,
   `XRD_PAPER_WORKERS=2`.
2. **FP8 weights** (if supported on GB10 in your vLLM build): about half the
   bytes per decode step, so roughly 1.6–1.9× single-stream decode. Needs
   the same accuracy run.
3. **A MoE vision model** with few active parameters: decode cost scales
   with active, not total, parameters.
4. **Speculative decoding** (n-gram / prompt lookup): the compact JSON has
   repetitive structure; vLLM support for multimodal models varies by
   version.
5. Prefix caching is likely already on; the shared system prompt benefits
   automatically.

## 7. Reproduce the offline numbers

```bash
python -m benchmarks.token_study                       # o200k_base (needs tiktoken cache) or chars/3.6 fallback
XRD_TOKENIZER_JSON=/path/to/tokenizer.json python -m benchmarks.token_study --out benchmarks/results/token_study_x
python -m benchmarks.cpu_profile
python -m benchmarks.mock_server --port 8011 --time-scale 0.002 &
LLM_BACKEND=qwen QWEN_BASE_URL=http://127.0.0.1:8011/v1 QWEN_MODEL=mock QWEN_API_KEY=EMPTY \
  python -m benchmarks.run_benchmark --configs baseline,optimized --concurrency 1,4,8 --simulated
```

With the real `tokenizer.json` of the served model, the first command gives
exact Qwen counts.
