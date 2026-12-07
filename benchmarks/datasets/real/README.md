# Real-figure benchmark dataset (local only)

The synthetic set (`../synthetic/`) has exact ground truth but simple,
clean renderings. Real publisher crops are harder (dense overlays, small
fonts, JPEG artefacts, insets) and are what the production pipeline sees, so
**promotion decisions need a real-figure run** (see `GPU_VALIDATION.md`).

Files here are git-ignored (publisher images and your labels stay local).

## 1. Build a manifest from existing pipeline output

```bash
python -m benchmarks.make_real_manifest results/ \
  --out benchmarks/datasets/real/manifest.json --limit 40 --seed 0 --copy-images \
  --write-annotation-template benchmarks/datasets/real/annotations.json
```

`results/` is any output root of `scripts/scrape_and_digitize.py`
(`<paper>/<stem>.figure_analysis.json` + `xrd_figures/`, `non_xrd_figures/`).
Captions and context text come from that JSON. Include some non-XRD figures
(do **not** pass `--xrd-only`) so the classify gate is exercised.

## 2. (Recommended) annotate 20-40 figures by hand

Edit `annotations.json`. For each case, from the **image only** (do not copy
previously digitized curves or any model output):

| field | meaning |
|---|---|
| `is_xrd` | true / false |
| `x_range` | `[min, max]` 2θ printed on the axis, or `null` |
| `curves` | one object per **data** curve (reference sticks are *not* curves): `label`, `peaks_significant` (every peak ≥ ~10% of that curve's maximum, 2θ to ~0.1–0.2°), optional `peaks_all`, `phases`, `composition`, `space_group`, `simulated` |
| `composition`, `space_group` | figure-level sets |
| `reference_sticks` | labels of reference patterns drawn as sticks |

Leave `is_xrd: null` to skip a case. Then merge:

```bash
python -m benchmarks.make_real_manifest results/ \
  --out benchmarks/datasets/real/manifest.json --limit 40 --seed 0 --copy-images \
  --annotations benchmarks/datasets/real/annotations.json
```

Use the same `--limit/--seed` so the same cases are selected.

## 3. Run

```bash
python -m benchmarks.run_benchmark --manifest benchmarks/datasets/real/manifest.json \
  --configs benchmarks/configs/gpu_core.json --concurrency 1 --trials 1
```

Without annotations the summary still reports **agreement with baseline**
(per-figure is_xrd agreement and peak-set F1 vs the baseline config). That is
a consistency check, not accuracy: the baseline can be wrong too.
