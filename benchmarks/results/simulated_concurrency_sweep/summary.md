# Detailed-analysis benchmark summary

- **Data kind:** SIMULATED (mock server, performance model — not real inference)
- Endpoint: `http://127.0.0.1:8011/v1` backend=`qwen` model=`mock`
- Commit: `b3e9c82196799bb4fd9bc8227d1b6b3b5fd53950`  Dataset: `synthetic` (13 figures, ground truth: exact_by_construction)
- Started: 20261207T081323Z

## Latency / tokens / throughput

| config | conc | trial | cache | fig/h | analyze p50 s | p90 s | out tok (mean) | in tok (mean) | classify out tok (sum) | dec tok/s | TTFT s | req | trunc | fail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 1 | 0 | cold | 36 | 72.2 | 122.3 | 266 | 4037 | 425 | 3.90 | – | 23 | 0 | 0 |
| baseline | 4 | 0 | cold | 129 | 78.6 | 127.4 | 266 | 4037 | 425 | 3.08 | – | 23 | 0 | 0 |
| baseline | 8 | 0 | cold | 187 | 90.7 | 141.4 | 266 | 4037 | 425 | 2.62 | – | 23 | 0 | 0 |
| optimized | 1 | 0 | cold | 80 | 37.7 | 46.9 | 59 | 1305 | 30 | 1.60 | – | 13 | 0 | 0 |
| optimized | 4 | 0 | cold | 307 | 35.8 | 46.4 | 59 | 1305 | 30 | 1.77 | – | 13 | 0 | 0 |
| optimized | 8 | 0 | cold | 396 | 35.3 | 46.4 | 59 | 1305 | 30 | 1.92 | – | 13 | 0 | 0 |

`out tok`/`in tok` are per analysis request; `dec tok/s` is the median over analysis requests of (completion−1)/(latency−TTFT) when streamed (`--stream`), otherwise completion/latency (includes prefill and queueing, so it understates decode speed for short outputs).

## Scientific accuracy vs ground truth (trial 0, cold)

| config | conc | is_xrd acc | curve count acc | label acc | peak P@0.5 | R@0.5 | F1@0.5 | F1@0.25 | MAE ° | comp F1 | SG F1 | phase F1 | halluc. lit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.99 | 0.91 | 0.12 | 1.00 | 1.00 | 1.00 | 0 |
| baseline | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.99 | 0.91 | 0.12 | 1.00 | 1.00 | 1.00 | 0 |
| baseline | 8 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.99 | 0.91 | 0.12 | 1.00 | 1.00 | 1.00 | 0 |
| optimized | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.99 | 0.91 | 0.12 | 1.00 | 1.00 | 1.00 | 0 |
| optimized | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.99 | 0.91 | 0.12 | 1.00 | 1.00 | 1.00 | 0 |
| optimized | 8 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.99 | 0.91 | 0.12 | 1.00 | 1.00 | 1.00 | 0 |

## Agreement with baseline (NOT ground truth)

| config | figures | is_xrd agree | mean peak-set F1 vs baseline |
|---|---|---|---|
| optimized | 13 | 13 | 1.00 |
