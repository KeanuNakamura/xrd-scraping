# SIMULATED concurrency sweep (not a measurement)

Produced on a CPU-only container against `benchmarks/mock_server.py`:

    python -m benchmarks.mock_server --port 8011 --time-scale 0.002
    LLM_BACKEND=qwen QWEN_BASE_URL=http://127.0.0.1:8011/v1 QWEN_MODEL=mock OPENAI_API_KEY=x \
      python -m benchmarks.run_benchmark --configs baseline,optimized --concurrency 1,4,8 \
      --simulated --out benchmarks/results/simulated_concurrency_sweep

Performance-model assumptions (defaults of `PerfModel`): prefill 2500 tok/s,
single-sequence decode 4.3 tok/s (the observed DGX Spark figure), per-sequence
decode slowdown `1 + 0.08·(B−1)` at batch size B (**assumed**, not measured),
max 16 concurrent sequences. Latencies are reported in simulated seconds.

What this validates: the harness, the request counts (23 → 13 per 13 figures),
the per-request token volumes the compact format produces, and that compact
expansion is lossless (accuracy columns are identical by construction, since
the oracle emits the same answer in both formats).

What it does **not** validate: real decode speed, real batching efficiency on
the GB10, or the model's accuracy in compact mode. Those require the runs in
`GPU_VALIDATION.md`.
