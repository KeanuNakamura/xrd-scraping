# PROGRESS — XRD detailed-analysis optimization & refactor

Branch: `claude/magical-mayer-r37fa0`. Pre-optimization baseline commit: `11432fa`
(the `baseline` analysis profile in code reproduces its requests byte-for-byte).

## Status

| Area | State |
|------|-------|
| Repo audit + pipeline map | done (see OPTIMIZATION_REPORT.md §1) |
| Offline baseline (prompt/output tokens, CPU costs) | in progress |
| Shared LLM transport (`figure_analysis/llm_transport.py`) | done |
| Compact output mode (`figure_analysis/compact.py`) | done, behind `XRD_ANALYSIS_PROFILE=optimized` |
| Content-addressed analysis cache | done |
| Bounded generation + truncation escalation | done |
| Enrichment moved to `figure_analysis/enrichment.py` | done |
| Checkpoint/resume caption-loss bug | fixed |
| Tests for new modules | in progress |
| Benchmark framework (`benchmarks/`) | pending |
| Synthetic ground-truth dataset | pending |
| Mock vLLM server | pending |
| Paper-level concurrency | pending |
| Dead-code cleanup | pending |
| Reports + GPU_VALIDATION.md | pending |

## Resume commands

```bash
pip install -r requirements.txt   # (pip/setuptools pins may need removing on Debian Python)
git submodule update --init       # PlotDigitizer
python -m pytest -q tests/
```

## Decisions log

- Production default stays `baseline`; everything new is opt-in (`XRD_ANALYSIS_PROFILE=optimized`
  or individual `XRD_*` variables) until validated on the DGX Spark.
- Token counts offline use proxies (o200k_base / DeepSeek BPE from a pip wheel) because
  Hugging Face is unreachable from this sandbox; Qwen counts must come from server `usage`.

## Known issues / notes

- Tesseract is not installed in this sandbox → OCR tests skip (33 skipped, same as before).
