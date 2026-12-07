# REFACTORING_REPORT

Branch `claude/magical-mayer-r37fa0`, baseline commit `11432fa`.
Scope: structural changes that support the optimization work, make the
pipeline easier to test, and remove dead code, without changing outputs,
CLIs or deployments.

## Compatibility guarantees

* **Output schema**: unchanged. `<paper>.figure_analysis.json`,
  `digitization_manifest.json`, the classify cache and dataset dicts have the
  same fields. `enrichment_metrics` gained keys (`tokens`,
  `analysis_profile`, `skipped_classify_caption`); nothing was removed or
  renamed.
* **CLI**: every existing flag of `scripts/scrape_and_digitize.py` and
  `scripts/analyze_figures.py` behaves as before. New flags
  (`--analysis-profile`, `--paper-workers`) default to the old behavior.
* **Imports**: functions moved out of `scripts/scrape_and_digitize.py` and
  `legacy/pdf_parser.py` are re-exported from their old locations, so
  external callers and tests that patch `scrape_and_digitize.<name>` keep
  working.
* **Requests**: the default `baseline` profile produces byte-identical LLM
  requests (tested in `tests/test_llm_transport.py`).
* **Deployments**: `compose.yaml`, `.env.example` and `k8s/` gained
  optional variables with baseline defaults; the Dockerfile and CI are
  unchanged (`pytest tests/` now also runs the integration tests, which use
  a local mock server on an ephemeral port and finish in seconds).
* **Tests**: none deleted, weakened or skipped. 248 pass, 33 skip (the
  same OCR tests as before, which need tesseract).

## Module changes

### New

| module | responsibility | came from |
|---|---|---|
| `figure_analysis/llm_transport.py` | JSON extraction (fences, `<think>`), retry classification, pooled `requests` sessions, `PreparedImage` + memoised encoder, whitespace trim, `CallRecord`/`CallTrace`, stable hashing | duplicated helpers in `openai_client.py` and `legacy/figure_triage.py` |
| `figure_analysis/analysis_settings.py` | `AnalysisSettings` + profiles, resolution order defaults < env < explicit | new (single source for every new knob) |
| `figure_analysis/compact.py` | compact output format, prompt, schema, expand/compress | new |
| `figure_analysis/enrichment.py` | per-paper enrichment loop: gate policy, workers, checkpoints, resume, file moves | ~600 lines of `enrich_figure_analysis_json` and helpers in `scripts/scrape_and_digitize.py` |
| `figure_analysis/paper_layout.py` | paper directory layout: figure dirs, crop moves, figure-number lookup, analysis JSON load/filter, orphan recovery, atomic JSON writes | `scripts/scrape_and_digitize.py` and `legacy/pdf_parser.py` (moved verbatim, then made atomic) |
| `benchmarks/` | measurement framework (see `benchmarks/README.md`) | new |

`scripts/scrape_and_digitize.py` went from 2226 to ~1600 lines, including
the new CLI options. `enrich_figure_analysis_json` is now a thin wrapper
that injects the module-level `classify_xrd_figure_image` /
`analyze_figure_image` (so existing patches still apply) into
`enrichment.enrich_paper`, whose dependencies are explicit parameters.

### Rewritten

`figure_analysis/openai_client.py`: one request path with
`RequestOptions` (stage, token bounds, response format, schema embedding,
image side, trim, stream). It contains the content-addressed cache, a
single bounded retry loop, a format fallback only on HTTP 400, truncation
escalation, streaming/TTFT, and token/latency accounting. Public names
(`OpenAIVisionClient`, `analyze_structured`, `to_openai_strict_schema`,
`encode_image`, and the private helpers the tests used) are kept.

### Touched

* `legacy/figure_triage.py`: classify uses the shared transport (pooled
  session, one PNG encode for hash + request, per-attempt trace records,
  usage capture). It gained the compact classify variant, and cache writes
  are atomic.
* `figure_analysis/analyzer.py`: `build_analysis_request()` chooses the
  prompt/options/parser per settings; the baseline path is unchanged.
* `figure_analysis/metrics.py`: token totals per stage, profile,
  classify-skip count.
* `figure_analysis/enrich_resume.py`: the resume fingerprint takes the
  analysis prompt version, so profiles do not resume each other's outputs.

### Removed (recoverable from history)

| path | why |
|---|---|
| `figure_analysis/config 2.py`, `io_util 2.py`, `openai_client 2.py`, `prompts 2.py`, `schemas 2.py` | Finder duplicates. Each is byte-identical to an older committed revision of its module (`config`/`openai_client` @ `4f09a27`, `prompts`/`schemas`/`io_util` @ `9cd9324`). Imported nowhere. |
| `figure_analysis/extractors/` (general, xrd, raman, xps) | Not imported by any module; the prompts live in `figure_analysis/prompts.py`. |

Restore any of them with, e.g.,
`git checkout 11432fa -- "figure_analysis/prompts 2.py"`.

Kept on purpose: the standalone tools in `scripts/` and `legacy/` that
nothing imports (`compare_figure_extraction.py`, `extract_axis_sidecars.py`,
`inspect_pdf_figure.py`, `preprocess_clipdrop_clean.py`,
`summarize_enrichment.py`, `xrd_article_scraper.py`, `plot_pattern.py`).
They are command-line entry points, not dead code.

## Bugs fixed along the way

| bug | effect before | fix |
|---|---|---|
| Analysis cache keyed by figure stem only | a changed crop, prompt, model or option could return a stale answer | content-addressed key (`CACHE_KEY_VERSION=ca1`) |
| Invalid/partial responses cached | a bad answer could be replayed forever | cache written only after successful parse + validation |
| Interrupted enrichment checkpoint dropped pending figures | on resume, unprocessed figures came back as "orphans" with **empty captions/context** | `checkpoint_figures()` keeps pending inputs; tested |
| Nested retries (tenacity × SDK) and a timeout → format-fallback request | worst-case wait several times `LLM_TIMEOUT` per call | one bounded loop; fallback only on HTTP 400 |
| Non-atomic JSON writes (analysis JSON, classify cache, rename step) | a crash mid-write left truncated JSON | per-writer temp file + atomic rename |
| `benchmarks.score.agreement` (found while writing the validation tools) | reported is_xrd agreement whenever both analyses existed | compares is_xrd properly; `None` means non-XRD |

## Configuration

All new behavior is configured through `AnalysisSettings`
(`figure_analysis/analysis_settings.py`): a named profile, overridden by
`XRD_*` environment variables, overridden by explicit arguments. The full
list is in `.env.example` and `GPU_VALIDATION.md §0`. There are no
hardcoded endpoints, keys or credentials. API keys still come only from the
environment.

## Logging and errors

* Enrichment logs one line per paper with profile, mode, workers, overwrite
  and image side, and one per figure decision (resume skip, caption skip,
  gate result, failure with reason). The CLI log format includes the thread
  name, because papers can now run concurrently.
* Per-figure failures are recorded in the figure entry (`analysis_error`,
  `association_status`) and in metrics. They never abort the paper, and a
  failing paper never aborts the batch (exit code 2 as before).
* Every LLM request can be traced to JSONL (`XRD_LLM_TRACE`) with tokens,
  latency, finish reason and attempt number.

## Tests added (71 new tests in 7 files)

| file | covers |
|---|---|
| `tests/test_compact_analysis.py` | expand/compress round trip, tolerant parsing, bounds, prompts, schema |
| `tests/test_llm_transport.py` | transport helpers, settings resolution, baseline request shape, compact options, truncation escalation, retry policy, 400 fallback, content-addressed cache, no caching of invalid payloads, streaming TTFT, Responses `incomplete` |
| `tests/test_enrichment_policies.py` | classify skip by profile, mode-aware resume, failed analysis kept, checkpoint helper, interrupted-run caption preservation, compact classify request |
| `tests/test_cli_concurrency.py` | `--paper-workers` overlap, failure isolation, serial GROBID, digitize forces 1, `--analysis-profile` |
| `tests/test_benchmark_scoring.py` | peak matching, minor peaks, curve association, hallucination, agreement semantics, noise-floor rows |
| `tests/test_real_manifest.py` | real-figure manifest, annotation merge, result-tree comparison |
| `tests/integration/test_benchmark_harness.py` | full benchmark against the mock server: both profiles, warm cache, truncation escalation, streaming |
