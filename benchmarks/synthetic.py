"""Synthetic XRD figures with exact ground truth.

Real literature figures have no machine-readable truth, so this generator
renders matplotlib figures whose peak positions, curve identities, phases,
compositions and space groups are known by construction. It covers the
layouts the pipeline must handle (single, overlaid, stacked/offset,
experimental + simulated, reference sticks, dense peaks, low resolution,
unusual axis range, multi-phase with markers) plus non-XRD distractors.

Limitations (stated in every report): synthetic plots are cleaner than
scanned/compressed journal figures and use matplotlib styling; accuracy on
them is an *upper bound* proxy, not a substitute for human-verified real
figures (see ``benchmarks/datasets/real/README.md``).

Usage::

    python -m benchmarks.synthetic --out benchmarks/datasets/synthetic
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

DATASET_VERSION = "syn-v1"
# Peaks below this fraction of the curve maximum are "minor": predictions that
# match them are not false positives, but missing them is not penalised.
SIGNIFICANT_REL_INTENSITY = 0.10


@dataclass
class Peak:
    pos: float
    rel: float  # relative intensity 0..1
    fwhm: float = 0.25


@dataclass
class CurveSpec:
    label: Optional[str]
    peaks: list[Peak]
    phases: list[str] = field(default_factory=list)
    composition: list[str] = field(default_factory=list)
    space_group: list[str] = field(default_factory=list)
    simulated: bool = False


@dataclass
class CaseSpec:
    case_id: str
    category: str
    caption: str
    text: str = ""
    curves: list[CurveSpec] = field(default_factory=list)
    is_xrd: bool = True
    layout: str = "overlay"  # overlay | stacked | single
    x_range: tuple[float, float] = (10.0, 80.0)
    sample: Optional[str] = None
    composition: list[str] = field(default_factory=list)
    space_group: list[str] = field(default_factory=list)
    sticks: list[float] = field(default_factory=list)  # reference pattern (not a curve)
    markers: dict[str, list[float]] = field(default_factory=dict)  # phase -> positions
    dpi: int = 150
    figsize: tuple[float, float] = (6.0, 4.0)
    non_xrd_kind: str = ""
    legend_title: str = ""


def _pv(x: np.ndarray, peak: Peak, eta: float = 0.5) -> np.ndarray:
    """Pseudo-Voigt profile with unit height."""
    hw = peak.fwhm / 2.0
    lor = 1.0 / (1.0 + ((x - peak.pos) / hw) ** 2)
    gau = np.exp(-np.log(2) * ((x - peak.pos) / hw) ** 2)
    return eta * lor + (1 - eta) * gau


def _pattern(x: np.ndarray, peaks: list[Peak], rng: np.random.Generator, noise: float) -> np.ndarray:
    y = np.zeros_like(x)
    for p in peaks:
        y += p.rel * _pv(x, p)
    y += 0.03 + 0.02 * np.exp(-(x - x[0]) / 15.0)  # background
    y += rng.normal(0.0, noise, size=x.shape)
    return y


def _peaks(pairs: list[tuple[float, float]], fwhm: float = 0.25) -> list[Peak]:
    return [Peak(pos, rel, fwhm) for pos, rel in pairs]


ANATASE = [(25.3, 1.0), (37.8, 0.2), (48.0, 0.35), (53.9, 0.2), (55.1, 0.2), (62.7, 0.14)]
RUTILE = [(27.4, 1.0), (36.1, 0.5), (41.2, 0.22), (54.3, 0.6), (56.6, 0.2), (69.0, 0.1)]
NCM = [(18.7, 1.0), (36.6, 0.35), (38.2, 0.12), (44.4, 0.55), (48.6, 0.12),
       (58.5, 0.13), (64.4, 0.2), (65.0, 0.14)]
SI = [(28.4, 1.0), (47.3, 0.55), (56.1, 0.3), (69.1, 0.08), (76.4, 0.11)]
LFP = [(17.2, 0.4), (20.8, 0.8), (25.6, 0.55), (29.7, 0.75), (32.2, 0.45), (35.6, 1.0)]


def case_specs() -> list[CaseSpec]:
    """The benchmark suite (deterministic)."""
    cases: list[CaseSpec] = [
        CaseSpec(
            "syn_single_tio2", "single",
            caption="Figure 1. XRD pattern of the TiO2 powder calcined at 500 °C.",
            text="The XRD pattern of TiO2 shows anatase reflections only.",
            curves=[CurveSpec("TiO2 500 °C", _peaks(ANATASE, 0.4), phases=["anatase"],
                              composition=["TiO2"])],
            layout="single", sample="TiO2",
        ),
        CaseSpec(
            "syn_overlay_temps", "multi_overlay",
            caption="Figure 2. XRD patterns of TiO2 annealed at 400, 600 and 800 °C.",
            text="With increasing temperature rutile peaks appear and peaks sharpen.",
            curves=[
                CurveSpec("400 °C", _peaks(ANATASE, 0.6), phases=[]),
                CurveSpec("600 °C", _peaks(ANATASE + [(27.4, 0.3)], 0.4)),
                CurveSpec("800 °C", _peaks(RUTILE, 0.25)),
            ],
            layout="overlay", composition=["TiO2"],
        ),
        CaseSpec(
            "syn_stacked_ncm", "stacked",
            caption="Figure 3. XRD patterns of LiNi0.8Co0.1Mn0.1O2 cathodes after 0, 50, "
                    "100 and 200 cycles (R-3m).",
            text="All patterns index to the layered R-3m structure.",
            curves=[CurveSpec(f"{n} cycles", _peaks(NCM, 0.2 + 0.05 * i))
                    for i, n in enumerate((0, 50, 100, 200))],
            layout="stacked", composition=["LiNi0.8Co0.1Mn0.1O2"], space_group=["R-3m"],
        ),
        CaseSpec(
            "syn_exp_sim", "experimental_vs_simulated",
            caption="Figure 4. Experimental and simulated PXRD patterns of the MOF.",
            text="The experimental pattern agrees with the pattern simulated from the "
                 "single-crystal structure.",
            curves=[
                CurveSpec("Experimental", _peaks([(6.8, 1.0), (9.6, 0.5), (11.8, 0.3),
                                                  (13.6, 0.25), (17.9, 0.15)], 0.2)),
                CurveSpec("Simulated", _peaks([(6.8, 1.0), (9.6, 0.55), (11.8, 0.35),
                                               (13.6, 0.2), (17.9, 0.2)], 0.1), simulated=True),
            ],
            layout="stacked", x_range=(5.0, 40.0),
        ),
        CaseSpec(
            "syn_ref_sticks", "reference_sticks",
            caption="Figure 5. XRD pattern of Si nanoparticles with the reference pattern "
                    "(JCPDS 27-1402) shown as vertical lines.",
            text="",
            curves=[CurveSpec("Si NPs", _peaks(SI, 0.5), phases=["Si"], composition=["Si"])],
            layout="single", sticks=[p for p, _ in SI], sample="Si NPs",
        ),
        CaseSpec(
            "syn_dense", "dense_peaks",
            caption="Figure 6. Powder XRD pattern of LiFePO4/C composite.",
            text="All reflections are indexed to olivine LiFePO4 (Pnma).",
            curves=[CurveSpec(None, _peaks(LFP + [(37.9, 0.15), (39.6, 0.2), (42.2, 0.12),
                                                  (52.5, 0.18), (55.6, 0.12), (61.6, 0.13)],
                                           0.18), phases=["LiFePO4"])],
            layout="single", composition=["LiFePO4"], space_group=["Pnma"],
            sample="LiFePO4/C",
        ),
        CaseSpec(
            "syn_lowres", "low_resolution",
            caption="Figure 7. XRD of the as-synthesized silicon film.",
            curves=[CurveSpec(None, _peaks(SI, 0.6))],
            layout="single", dpi=45, figsize=(4.0, 3.0),
        ),
        CaseSpec(
            "syn_multiphase_markers", "multi_phase",
            caption="Figure 8. XRD patterns of samples A and B. ● anatase (I41/amd), "
                    "▼ rutile (P42/mnm).",
            text="Sample B contains both anatase and rutile phases.",
            curves=[
                CurveSpec("Sample A", _peaks(ANATASE, 0.35), phases=["anatase"],
                          space_group=["I41/amd"]),
                CurveSpec("Sample B", _peaks([(25.3, 0.7), (27.4, 1.0), (36.1, 0.4),
                                              (48.0, 0.3), (54.3, 0.5)], 0.35),
                          phases=["anatase", "rutile"], space_group=["I41/amd", "P42/mnm"]),
            ],
            layout="stacked",
            markers={"anatase": [25.3, 48.0], "rutile": [27.4, 36.1, 54.3]},
        ),
        CaseSpec(
            "syn_compositions", "multi_composition",
            caption="Figure 9. XRD patterns of Li1+xMn2O4 spinels (x = 0, 0.05, 0.1).",
            text="Peaks shift to higher angle with increasing Li content (Fd-3m).",
            curves=[
                CurveSpec("LiMn2O4", _peaks([(18.6, 1.0), (36.1, 0.45), (43.9, 0.5),
                                             (63.8, 0.3)], 0.2), composition=["LiMn2O4"]),
                CurveSpec("Li1.05Mn1.95O4", _peaks([(18.7, 1.0), (36.2, 0.45), (44.0, 0.5),
                                                    (64.0, 0.3)], 0.2),
                          composition=["Li1.05Mn1.95O4"]),
                CurveSpec("Li1.1Mn1.9O4", _peaks([(18.8, 1.0), (36.3, 0.45), (44.1, 0.5),
                                                  (64.2, 0.3)], 0.2),
                          composition=["Li1.1Mn1.9O4"]),
            ],
            layout="stacked", space_group=["Fd-3m"],
        ),
        CaseSpec(
            "syn_wide_range", "axis_range",
            caption="Figure 10. Grazing-incidence XRD of the perovskite film.",
            curves=[CurveSpec("MAPbI3", _peaks([(14.1, 1.0), (20.0, 0.25), (24.5, 0.2),
                                                (28.4, 0.7), (31.9, 0.3), (40.6, 0.15),
                                                (43.2, 0.2)], 0.3),
                              composition=["MAPbI3"])],
            layout="single", x_range=(5.0, 50.0), sample="MAPbI3",
        ),
        CaseSpec(
            "nonxrd_micrograph", "non_xrd", is_xrd=False, non_xrd_kind="micrograph",
            caption="Figure 11. SEM image of the calcined particles.",
        ),
        CaseSpec(
            "nonxrd_bar", "non_xrd", is_xrd=False, non_xrd_kind="bar",
            caption="Figure 12. Specific capacity of the cathodes at different C-rates.",
        ),
        CaseSpec(
            "nonxrd_raman", "non_xrd", is_xrd=False, non_xrd_kind="raman",
            caption="Figure 13. Raman spectra of the TiO2 samples.",
        ),
    ]
    return cases


def ground_truth(case: CaseSpec) -> dict:
    """Ground truth in the pipeline's dataset vocabulary + scoring extras."""
    if not case.is_xrd:
        return {"case_id": case.case_id, "category": case.category, "is_xrd": False}
    curves = []
    for c in case.curves:
        curves.append({
            "label": c.label,
            "peaks_all": [p.pos for p in c.peaks],
            "peaks_significant": [p.pos for p in c.peaks if p.rel >= SIGNIFICANT_REL_INTENSITY],
            "phases": list(c.phases),
            "composition": list(c.composition),
            "space_group": list(c.space_group),
            "simulated": c.simulated,
        })
    return {
        "case_id": case.case_id,
        "category": case.category,
        "is_xrd": True,
        "sample": case.sample,
        "x_range": list(case.x_range),
        "curves": curves,
        "composition": list(case.composition),
        "space_group": list(case.space_group),
        "reference_sticks": list(case.sticks),
    }


def render(case: CaseSpec, path: Path, seed: int = 0) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=case.figsize, dpi=case.dpi)
    if not case.is_xrd:
        _render_non_xrd(case, ax, rng)
    else:
        x = np.linspace(case.x_range[0], case.x_range[1], 4000)
        offset = 0.0
        colors = ["k", "tab:red", "tab:blue", "tab:green", "tab:purple"]
        n = len(case.curves)
        for i, c in enumerate(case.curves):
            y = _pattern(x, c.peaks, rng, noise=0.004 if c.simulated else 0.01)
            if case.layout == "stacked":
                offset = (n - 1 - i) * 1.15
            ax.plot(x, y + offset, color=colors[i % len(colors)], lw=0.9,
                    label=c.label if case.layout == "overlay" else None)
            if case.layout == "stacked" and c.label:
                ax.text(case.x_range[1] - 0.02 * (case.x_range[1] - case.x_range[0]),
                        offset + 0.35, c.label, ha="right", fontsize=8,
                        color=colors[i % len(colors)])
        if case.sticks:
            base = -0.25
            for s in case.sticks:
                ax.vlines(s, base, base + 0.18, color="gray", lw=1.0)
            ax.text(case.x_range[0] + 1, base + 0.2, "Ref.", fontsize=7, color="gray")
        sym = {"anatase": "o", "rutile": "v"}
        for phase, positions in case.markers.items():
            top = (n - 1) * 1.15 + 1.2 if case.layout == "stacked" else 1.15
            ax.plot(positions, [top] * len(positions), sym.get(phase, "s"), ms=4,
                    color="k", label=phase)
        if case.layout == "overlay" or case.markers:
            ax.legend(fontsize=7, frameon=False)
        ax.set_xlim(*case.x_range)
        ax.set_xlabel("2θ (degree)")
        ax.set_ylabel("Intensity (a.u.)")
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=case.dpi, facecolor="white")
    plt.close(fig)


def _render_non_xrd(case: CaseSpec, ax, rng: np.random.Generator) -> None:
    if case.non_xrd_kind == "micrograph":
        img = rng.normal(0.5, 0.15, size=(200, 260))
        yy, xx = np.mgrid[0:200, 0:260]
        for _ in range(25):
            cy, cx, r = rng.uniform(0, 200), rng.uniform(0, 260), rng.uniform(6, 20)
            img += 0.4 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r ** 2))
        ax.imshow(img, cmap="gray")
        ax.set_axis_off()
        ax.text(200, 190, "1 µm", color="white", fontsize=8)
    elif case.non_xrd_kind == "bar":
        rates = ["0.1C", "0.5C", "1C", "2C", "5C"]
        ax.bar(rates, [190, 175, 160, 140, 110], color="tab:blue")
        ax.set_ylabel("Capacity (mAh g$^{-1}$)")
    else:  # raman
        x = np.linspace(100, 800, 2000)
        y = sum(a * np.exp(-((x - c) / w) ** 2) for c, a, w in
                [(144, 1.0, 6), (197, 0.1, 6), (399, 0.3, 10), (516, 0.25, 10), (639, 0.3, 12)])
        ax.plot(x, y + rng.normal(0, 0.01, x.shape), "k", lw=0.8)
        ax.set_xlabel("Raman shift (cm$^{-1}$)")
        ax.set_ylabel("Intensity (a.u.)")
        ax.set_yticks([])


def build_dataset(out_dir: Path, *, seed: int = 0) -> Path:
    """Render all cases; write ``manifest.json`` (paths relative to out_dir)."""
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    entries = []
    for i, case in enumerate(case_specs()):
        img = out_dir / "images" / f"{case.case_id}.png"
        render(case, img, seed=seed + i)
        entries.append({
            "case_id": case.case_id,
            "category": case.category,
            "image": str(img.relative_to(out_dir)),
            "caption": case.caption,
            "text": case.text,
            "figure_number": i + 1,
            "ground_truth": ground_truth(case),
            "spec": asdict(case),
        })
    manifest = {
        "dataset": "synthetic",
        "version": DATASET_VERSION,
        "ground_truth_kind": "exact_by_construction",
        "significant_rel_intensity": SIGNIFICANT_REL_INTENSITY,
        "seed": seed,
        "cases": entries,
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/datasets/synthetic"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    path = build_dataset(args.out, seed=args.seed)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
