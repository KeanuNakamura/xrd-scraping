#!/usr/bin/env python3
"""
Scrape PDF figures with GROBID, enrich with OpenAI vision analysis, optionally digitize.

Default (no ``--digitize``): for each PDF, extract all figure crops and captions
via GROBID, then run a two-tier OpenAI path (parallel within each paper):

1. cheap ``gpt-4.1-mini`` XRD classification (high recall) on every crop
2. full ``gpt-4.1`` scientific enrichment only for confirmed or uncertain XRD

Completed XRD entries store ``enrichment_meta`` fingerprints so re-runs can
resume/skip when image hash + model/prompt/schema versions still match
(``--overwrite`` / ``--enrich-overwrite`` force reprocessing).

Results are written under the ``analysis`` key in ``<stem>.figure_analysis.json``.
Paper-level synthesis is opt-in via ``--paper-analysis``.

With ``--digitize``: after scrape+analysis, reuse stored ``is_xrd`` when present;
otherwise classify+triage are consolidated into one vision call. Then digitize.
Single-curve and stacked shared-x figures use the existing paths; multi-subplot
figures are split into panel crops and digitized independently. Overlapping
multi-curve figures are skipped as unsupported.

Pass ``--all-figures`` with ``--digitize`` to keep and triage every crop (skip
the XRD filter). GROBID XRD prefiltering remains optional via
``--xrd-figures-only`` (disabled by default so coverage is not reduced).

Examples::

    # scrape + two-tier vision analysis only
    python scripts/scrape_and_digitize.py paper.pdf output_dir/

    # scrape + analysis + digitize
    python scripts/scrape_and_digitize.py paper.pdf output_dir/ --digitize

    # also run paper-level synthesis
    python scripts/scrape_and_digitize.py paper.pdf output_dir/ --paper-analysis

Benchmark mode (``--benchmark``): extract every cropped figure, classify each
with OpenAI as XRD or not, skip triage/digitization, and copy crops into
global ``output_dir/xrd/`` and ``output_dir/not_xrd/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "legacy"
SCRIPTS = ROOT / "scripts"
for path in (str(ROOT), str(LEGACY), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

from digitize_figure import digitize_one_figure, figure_id_from_stem  # noqa: E402
from figure_analysis import analyze_figure_image  # noqa: E402
from figure_analysis.config import (  # noqa: E402
    env_flag,
    resolve_analysis_model,
    resolve_triage_model,
)
from figure_analysis.image_util import resolve_classify_max_side  # noqa: E402
from figure_analysis.metrics import PipelineMetrics  # noqa: E402
from figure_triage import (  # noqa: E402
    XrdClassifyResult,
    classify_and_triage_figure_image,
    classify_xrd_figure_image,
    digitization_route,
    save_triage_result,
    triage_figure_image,
)

from figure_analysis.analysis_settings import AnalysisSettings  # noqa: E402
from figure_analysis.enrichment import (  # noqa: E402
    DEFAULT_ENRICH_WORKERS,
    enrich_paper,
)
from figure_analysis.enrichment import (  # noqa: E402,F401 - legacy name
    resolve_enrich_workers as _resolve_enrich_workers,
)
from figure_analysis.paper_layout import (  # noqa: E402,F401 - re-exported for callers/tests
    EXTRACTED_FIGURES_DIR,
    NON_XRD_FIGURES_DIR,
    XRD_FIGURES_DIR,
    _figure_number_from_stem,
    _stem_is_exact_figure,
    collect_figure_pngs,
    figure_analysis_json_path,
    filter_figure_analysis_to_existing_images,
    find_figure_image_for_number,
    load_figure_analysis_payload,
    move_crop_to_non_xrd_figures,
    paper_figures_dir,
    recover_orphan_figure_images,
    rename_figures_dir_to_xrd_figures,
    resolve_figure_image_path,
)
from pdf_parser import (  # noqa: E402,F401
    collect_pdf_paths,
    figure_entries_from_analysis_payload,
    parse_pdf,
    primary_figure_number_from_stem,
)
from xrd_digitization.clipdrop_remove_text import ClipdropError  # noqa: E402
from xrd_digitization.extract_annotations import extract_plot_annotations  # noqa: E402
from xrd_digitization.split_figure_panels import (  # noqa: E402
    load_figure_text_context,
    split_figure_into_panels,
)

LOGGER = logging.getLogger(__name__)

BENCHMARK_XRD_DIR = "xrd"
BENCHMARK_NOT_XRD_DIR = "not_xrd"
BENCHMARK_MANIFEST_NAME = "benchmark_manifest.json"



def paper_output_dir(output_root: Path, pdf_path: Path) -> Path:
    """``output_root/<pdf_stem>/`` for both single-PDF and directory inputs."""
    return output_root.resolve() / pdf_path.stem


def benchmark_dirs(output_root: Path) -> tuple[Path, Path]:
    """Global ``xrd/`` and ``not_xrd/`` folders under the output root."""
    root = output_root.resolve()
    return root / BENCHMARK_XRD_DIR, root / BENCHMARK_NOT_XRD_DIR


def reset_benchmark_dirs(output_root: Path) -> tuple[Path, Path]:
    """Remove and recreate the global benchmark figure folders."""
    xrd_dir, not_xrd_dir = benchmark_dirs(output_root)
    for path in (xrd_dir, not_xrd_dir):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
    return xrd_dir, not_xrd_dir


def benchmark_figure_basename(pdf_stem: str, image_path: Path) -> str:
    """Unique flat name across PDFs: ``<pdf_stem>__<figure_png_name>``."""
    return f"{pdf_stem}__{image_path.name}"


def copy_figure_to_benchmark_bucket(
    image_path: Path,
    *,
    pdf_stem: str,
    is_xrd: bool,
    xrd_dir: Path,
    not_xrd_dir: Path,
) -> Path:
    """Copy one cropped figure PNG into the global xrd or not_xrd folder."""
    dest_dir = xrd_dir if is_xrd else not_xrd_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / benchmark_figure_basename(pdf_stem, image_path)
    shutil.copy2(image_path, dest)
    return dest


def _vision_analysis_client(*, model: str | None = None):
    """Shared OpenAI vision client for figure metadata analysis (gpt-4.1 by default)."""
    from figure_analysis.config import Config
    from figure_analysis.openai_client import OpenAIVisionClient

    resolved = resolve_analysis_model(model)
    cfg = Config.from_env(model=resolved)
    cfg.model = resolved
    cfg.require_api_key()
    return OpenAIVisionClient(cfg)


def enrich_figure_analysis_json(
    paper_dir: Path,
    *,
    model: str | None = None,
    analysis_model: str | None = None,
    triage_model: str | None = None,
    client: Any | None = None,
    run_paper_analysis: bool | None = None,
    http_post: Any | None = None,
    overwrite: bool = False,
    workers: int | None = None,
    classify_max_side: int | None = None,
    metrics: PipelineMetrics | None = None,
    settings: AnalysisSettings | None = None,
) -> Path | None:
    """Two-tier vision enrichment (see :func:`figure_analysis.enrichment.enrich_paper`).

    Classify / analyze functions are looked up from this module at call time
    so callers (and tests) can patch ``classify_xrd_figure_image`` /
    ``analyze_figure_image`` here.
    """
    return enrich_paper(
        paper_dir,
        classify_fn=classify_xrd_figure_image,
        analyze_fn=analyze_figure_image,
        client_factory=lambda name: _vision_analysis_client(model=name),
        model=model,
        analysis_model=analysis_model,
        triage_model=triage_model,
        client=client,
        run_paper_analysis=run_paper_analysis,
        http_post=http_post,
        overwrite=overwrite,
        workers=workers,
        classify_max_side=classify_max_side,
        metrics=metrics,
        settings=settings,
    )



def lookup_stored_xrd_classification(
    paper_dir: Path,
    *,
    figure_id: str,
    image_path: Path | None = None,
) -> XrdClassifyResult | None:
    """Reuse enrichment-time ``is_xrd`` for digitize (no second classify API call).

    Prefers the boolean ``is_xrd`` field. Legacy ``xrd_classification`` blocks
    are still accepted so older figure_analysis.json files keep working.
    """
    payload = load_figure_analysis_payload(paper_dir)
    if payload is None:
        return None
    figures = figure_entries_from_analysis_payload(payload)
    stem = Path(figure_id).stem
    image_name = image_path.name if image_path is not None else None
    for entry in figures:
        if not isinstance(entry, dict):
            continue
        entry_id = str(entry.get("figure_id") or "")
        entry_path = str(entry.get("figure_path") or "")
        entry_stem = Path(entry_path).stem if entry_path else Path(entry_id).stem
        entry_name = Path(entry_path).name if entry_path else ""
        matched = (
            entry_id in {figure_id, stem}
            or entry_stem in {figure_id, stem}
            or (image_name is not None and entry_name == image_name)
        )
        if not matched:
            continue
        if "is_xrd" in entry:
            return XrdClassifyResult(
                is_xrd=bool(entry.get("is_xrd")),
                confidence="high",
                reason="reused from figure_analysis.is_xrd",
            )
        # Legacy enrichments that only stored the nested classification block.
        stored = XrdClassifyResult.from_dict(entry.get("xrd_classification"))
        if stored is not None:
            return stored
    return None


def rewrite_figure_paths_after_staging(paper_dir: Path) -> None:
    """
    After digitize staging moves ``xrd_figures/<id>.png`` →
    ``xrd_figures/<id>/<id>.png``, update matching ``figure_path`` values in
    figure_analysis.json using ``figure_id`` / path stem (not figure number alone).
    """
    paper_dir = paper_dir.resolve()
    json_path = figure_analysis_json_path(paper_dir)
    if json_path is None:
        return

    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return

    figures = figure_entries_from_analysis_payload(payload)
    if not figures:
        return

    figures_dir = paper_figures_dir(paper_dir)
    changed = False
    for entry in figures:
        figure_id = str(entry.get("figure_id") or "").strip()
        if not figure_id:
            raw_path = str(entry.get("figure_path") or "").strip()
            if raw_path:
                figure_id = Path(raw_path).stem
        if not figure_id:
            fig_num = entry.get("figure")
            try:
                figure_id = f"fig_{int(fig_num)}" if fig_num is not None else ""
            except (TypeError, ValueError):
                figure_id = ""
        if not figure_id:
            continue
        staged = figures_dir / figure_id / f"{figure_id}.png"
        if not staged.is_file():
            continue
        new_path = str(staged.resolve())
        if entry.get("figure_path") != new_path:
            entry["figure_path"] = new_path
            entry["figure_id"] = figure_id
            changed = True

    if not changed:
        return

    if isinstance(payload, dict):
        payload["figures"] = figures
        out_payload: Any = payload
    else:
        out_payload = {
            "title": None,
            "doi": None,
            "authors": [],
            "figures": figures,
        }

    json_path.write_text(
        json.dumps(out_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    LOGGER.info("Updated staged figure_path values in %s", json_path.name)

def stage_figure_directory(png_path: Path, figures_dir: Path) -> tuple[str, Path, Path]:
    """
    Move a flat extracted PNG into ``<figures_dir>/<figure_id>/<figure_id>.png``.

    Returns ``(figure_id, figure_dir, staged_png)``.
    """
    figure_id = figure_id_from_stem(png_path.stem)
    figure_dir = figures_dir / figure_id
    figure_dir.mkdir(parents=True, exist_ok=True)
    staged_png = figure_dir / f"{figure_id}.png"
    if png_path.resolve() != staged_png.resolve():
        if staged_png.exists():
            staged_png.unlink()
        shutil.move(str(png_path), str(staged_png))
    return figure_id, figure_dir, staged_png


def rearrange_digitize_outputs(
    figure_work_dir: Path,
    *,
    figure_id: str,
    figure_dir: Path,
    debug_subdir: str | None = None,
) -> dict[str, Any]:
    """
    Copy digitize_one_figure artifacts into ``<figure_dir>/``.

    Top-level keeps only the deliverables:
      - ``<figure_id>.csv`` (primary / first curve)
      - ``<figure_id>_digitized.png`` (reconstructed preview when available)

    Everything else (per-curve CSVs/PNGs, stacked sidecars, band crops, clean
    PNG, debug overlays) goes under ``<figure_dir>/debug/`` (or
    ``debug/<debug_subdir>/`` for panel jobs).
    The original ``<figure_id>.png`` and triage JSON are already staged in
    ``figure_dir`` by the caller.
    """
    figure_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = figure_dir / "debug"
    if debug_subdir:
        debug_dir = debug_dir / debug_subdir
    if debug_dir.exists():
        shutil.rmtree(debug_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)
    placed: dict[str, Any] = {"debug_dir": str(debug_dir)}

    def _copy_to_debug(src: Path, relative: Path) -> Path:
        dest = debug_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        return dest

    # Primary CSV: combined stacked CSV, else first curve CSV, else single-curve CSV.
    stacked_csv = figure_work_dir / f"{figure_id}_stacked.csv"
    curve_csvs = sorted(figure_work_dir.glob(f"{figure_id}_curve_*.csv"))
    primary_csv: Path | None
    if stacked_csv.is_file():
        primary_csv = stacked_csv
    elif curve_csvs:
        primary_csv = curve_csvs[0]
    else:
        primary_csv = figure_work_dir / f"{figure_id}.csv"
        if not primary_csv.is_file():
            csv_candidates = sorted(figure_work_dir.glob("*.csv"))
            primary_csv = csv_candidates[0] if csv_candidates else None

    stacked_json = figure_work_dir / f"{figure_id}_stacked.json"
    if not stacked_json.is_file():
        # Backward-compatible legacy name.
        stacked_json = figure_work_dir / f"{figure_id}.stacked.json"
    has_stacked_json = stacked_json.is_file()

    if primary_csv is not None and primary_csv.is_file():
        dest_csv = figure_dir / f"{figure_id}.csv"
        if primary_csv.resolve() != dest_csv.resolve():
            shutil.copy2(primary_csv, dest_csv)
        placed["csv"] = str(dest_csv)
    elif not has_stacked_json:
        raise FileNotFoundError(f"No CSV produced under {figure_work_dir}")

    # Prefer clean digitized_stacked.png, then reconstructed overlay, then PD plot.
    digitized_stacked = figure_work_dir / "digitized_stacked.png"
    reconstructed = figure_work_dir / "reconstructed_overlay.png"
    if not reconstructed.is_file():
        reconstructed = figure_work_dir / "debug" / "reconstructed_overlay.png"
    digitized = figure_work_dir / f"{figure_id}_digitized.png"
    if not digitized.is_file():
        dig_candidates = sorted(figure_work_dir.glob("*_digitized.png"))
        digitized = dig_candidates[0] if dig_candidates else digitized
    if digitized_stacked.is_file():
        primary_dig_src = digitized_stacked
    elif reconstructed.is_file():
        primary_dig_src = reconstructed
    else:
        primary_dig_src = digitized
    if primary_dig_src.is_file():
        dest_dig = figure_dir / f"{figure_id}_digitized.png"
        shutil.copy2(primary_dig_src, dest_dig)
        placed["digitized_png"] = str(dest_dig)

    # Promote cleaned PNG and axes sidecar to figure dir (esp. panel stems).
    clean_src = figure_work_dir / f"{figure_id}_clean.png"
    if clean_src.is_file():
        dest_clean = figure_dir / f"{figure_id}_clean.png"
        shutil.copy2(clean_src, dest_clean)
        placed["clean_png"] = str(dest_clean)
    axes_src = figure_work_dir / f"{figure_id}.axes.json"
    if axes_src.is_file():
        dest_axes = figure_dir / f"{figure_id}.axes.json"
        shutil.copy2(axes_src, dest_axes)
        placed["axes_json"] = str(dest_axes)
    cleaning_src = figure_work_dir / f"{figure_id}.cleaning.json"
    if cleaning_src.is_file():
        dest_cleaning = figure_dir / f"{figure_id}.cleaning.json"
        shutil.copy2(cleaning_src, dest_cleaning)
        placed["cleaning_json"] = str(dest_cleaning)

    # Skip originals already staged at top-level by the caller.
    skip_top_level = {
        f"{figure_id}.png",
        f"{figure_id}.triage.json",
        f"{figure_id}_clean.png",
        f"{figure_id}.axes.json",
        f"{figure_id}.cleaning.json",
        f"{figure_id}.csv",
        f"{figure_id}_digitized.png",
    }

    for src in sorted(figure_work_dir.rglob("*")):
        if not src.is_file():
            continue
        if src.name in skip_top_level and src.parent.resolve() == figure_work_dir.resolve():
            continue
        try:
            relative = src.relative_to(figure_work_dir)
        except ValueError:
            relative = Path(src.name)
        # Flatten work/debug/* into figure_dir/debug/*
        if relative.parts and relative.parts[0] == "debug":
            relative = Path(*relative.parts[1:]) if len(relative.parts) > 1 else Path(src.name)
        dest = _copy_to_debug(src, relative)
        name = src.name
        if name in {f"{figure_id}_stacked.json", f"{figure_id}.stacked.json"}:
            placed["stacked_json"] = str(dest)
        elif name == f"{figure_id}_stacked.csv":
            placed["stacked_csv"] = str(dest)
        elif name == f"{figure_id}_stacked.xy":
            placed["stacked_xy"] = str(dest)
        elif name == "digitized_stacked.png":
            placed["digitized_stacked_png"] = str(dest)
        elif name == "reconstructed_overlay.png":
            placed["reconstructed_overlay"] = str(dest)
        elif name == f"{figure_id}_clean.png":
            placed.setdefault("clean_png", str(dest))
        elif name.startswith(f"{figure_id}_curve_") and name.endswith(".csv"):
            placed.setdefault("curve_csvs", []).append(str(dest))
        elif name.startswith(f"{figure_id}_curve_") and name.endswith("_digitized.png"):
            placed.setdefault("curve_digitized_pngs", []).append(str(dest))

    return placed


def _triage_entry_dict(triage: Any, triage_path: Path, route: str) -> dict[str, Any]:
    return {
        "digitizable": triage.digitizable,
        "curve_count": triage.curve_count,
        "curve_layout": triage.curve_layout,
        "shared_x_axis": triage.shared_x_axis,
        "vertically_offset": triage.vertically_offset,
        "curves_cross": triage.curves_cross,
        "needs_clipdrop": triage.needs_clipdrop,
        "preprocessing_reasons": list(getattr(triage, "preprocessing_reasons", []) or []),
        "curve_labels": [
            {"text": label.text, "vertical_order": label.vertical_order}
            for label in triage.curve_labels
        ],
        "reason": triage.reason,
        "path": str(triage_path),
        "route": route,
    }


def _digitize_routed_figure(
    png_path: Path,
    *,
    figure_id: str,
    figure_dir: Path,
    triage: Any,
    route: str,
    overwrite: bool,
    debug_subdir: str | None = None,
) -> dict[str, Any]:
    # Triage needs_clipdrop is a soft hint; digitize_one_figure decides via
    # color/text interference whether ClipDrop actually runs.
    use_clipdrop_hint = bool(triage.needs_clipdrop)
    layout = "stacked" if route == "stacked" else "single"
    with tempfile.TemporaryDirectory(prefix=f"dig_{figure_id}_") as tmp:
        work_root = Path(tmp)
        figure_work_dir = digitize_one_figure(
            png_path,
            work_root,
            use_clipdrop=use_clipdrop_hint,
            overwrite=overwrite,
            layout=layout,
            curve_labels=triage.curve_labels,
            estimated_curve_count=triage.curve_count,
            debug=True,
            auto_cleaning=True,
            require_usable_axes=True,
            clipdrop_mode="full",
        )
        placed = rearrange_digitize_outputs(
            figure_work_dir,
            figure_id=figure_id,
            figure_dir=figure_dir,
            debug_subdir=debug_subdir,
        )
    cleaning_meta = None
    cleaning_path = figure_dir / f"{figure_id}.cleaning.json"
    if cleaning_path.is_file():
        try:
            cleaning_meta = json.loads(cleaning_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cleaning_meta = None
    return {
        "use_clipdrop": bool(cleaning_meta.get("needs_cleaning"))
        if isinstance(cleaning_meta, dict)
        else use_clipdrop_hint,
        "layout": layout,
        "outputs": placed,
        "cleaning": cleaning_meta,
    }


def process_multipanel_figure(
    staged_png: Path,
    *,
    figure_id: str,
    figure_dir: Path,
    paper_dir: Path,
    figure_triage: Any,
    model: str | None,
    overwrite: bool,
    http_post: Any | None = None,
) -> dict[str, Any]:
    """Split a multipanel figure and digitize each panel independently."""
    triage_model_name = resolve_triage_model(model)
    caption, body_text = load_figure_text_context(paper_dir, figure_id=figure_id)
    split = split_figure_into_panels(
        staged_png,
        figure_id=figure_id,
        figure_caption=caption,
        figure_body_text=body_text,
        output_dir=figure_dir,
        model=triage_model_name,
        http_post=http_post,
    )

    panel_entries: list[dict[str, Any]] = []
    for record in split.panels:
        label = record.panel.label or str(record.panel.index)
        panel_id = f"{figure_id}_{label}"
        panel_entry: dict[str, Any] = {
            "panel_label": label,
            "panel_id": panel_id,
            "panel_png": str(record.image_path),
            "bbox": list(record.panel.bbox),
            "plot_type": record.panel.plot_type,
            "digitizable_after_split": record.panel.digitizable_after_split,
            "figure_caption": record.figure_caption,
            "panel_body_context": record.panel_body_context,
            "status": "pending",
        }
        if not record.panel.digitizable_after_split:
            panel_entry["status"] = "skipped_not_digitizable"
            panel_entries.append(panel_entry)
            continue

        # Optional metadata — never blocks digitization.
        try:
            ann_path = figure_dir / f"{panel_id}.annotations.json"
            anns = extract_plot_annotations(record.image_path, output_path=ann_path)
            if anns:
                panel_entry["annotations_json"] = str(ann_path)
                panel_entry["annotation_count"] = len(anns)
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("Annotation extraction skipped for %s: %s", panel_id, exc)

        try:
            panel_triage = triage_figure_image(
                record.image_path,
                model=triage_model_name,
                http_post=http_post,
            )
        except Exception as exc:
            LOGGER.exception("Panel triage failed for %s", panel_id)
            panel_entry["status"] = "triage_failed"
            panel_entry["error"] = str(exc)
            panel_entries.append(panel_entry)
            continue

        triage_path = save_triage_result(
            panel_triage,
            figure_dir / f"{panel_id}.triage.json",
        )
        panel_route = digitization_route(panel_triage)
        # Multipanel crops should never re-enter multipanel routing.
        if panel_route == "multipanel":
            if panel_triage.curve_count >= 2 and panel_triage.shared_x_axis:
                panel_route = "stacked"
            elif panel_triage.curve_count == 1:
                panel_route = "single"
            else:
                panel_route = "unsupported"
        panel_entry["triage"] = _triage_entry_dict(panel_triage, triage_path, panel_route)

        if panel_route == "reject":
            panel_entry["status"] = "skipped_not_digitizable"
            panel_entries.append(panel_entry)
            continue
        if panel_route == "unsupported":
            panel_entry["status"] = f"skipped_unsupported_{panel_triage.curve_layout}"
            panel_entries.append(panel_entry)
            continue

        try:
            dig = _digitize_routed_figure(
                record.image_path,
                figure_id=panel_id,
                figure_dir=figure_dir,
                triage=panel_triage,
                route=panel_route,
                overwrite=overwrite,
                debug_subdir=label,
            )
        except (ClipdropError, FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
            LOGGER.error("Digitization failed for panel %s: %s", panel_id, exc)
            panel_entry["status"] = "digitize_failed"
            panel_entry["error"] = str(exc)
            panel_entries.append(panel_entry)
            continue
        except Exception as exc:
            LOGGER.exception("Digitization failed for panel %s", panel_id)
            panel_entry["status"] = "digitize_failed"
            panel_entry["error"] = str(exc)
            panel_entries.append(panel_entry)
            continue

        panel_entry["status"] = "digitized"
        panel_entry["use_clipdrop"] = dig["use_clipdrop"]
        panel_entry["layout"] = dig["layout"]
        panel_entry["outputs"] = dig["outputs"]
        if dig.get("cleaning"):
            panel_entry["cleaning"] = dig["cleaning"]
        panel_entries.append(panel_entry)
        LOGGER.info(
            "Digitized panel %s (route=%s) → %s",
            panel_id,
            panel_route,
            (dig["outputs"] or {}).get("csv") or (dig["outputs"] or {}).get("stacked_json"),
        )

    digitized_n = sum(1 for p in panel_entries if p.get("status") == "digitized")
    failed_n = sum(1 for p in panel_entries if str(p.get("status", "")).endswith("_failed"))
    if digitized_n == 0 and failed_n > 0:
        status = "digitize_failed"
    elif digitized_n == 0:
        status = "skipped_not_digitizable"
    elif failed_n > 0 or digitized_n < len(panel_entries):
        status = "digitized_partial"
    else:
        status = "digitized"

    return {
        "status": status,
        "preprocessing_reasons": list(
            getattr(figure_triage, "preprocessing_reasons", []) or ["multiple_panels"]
        ),
        "panels_json": str(split.panels_json_path) if split.panels_json_path else None,
        "panel_split_method": split.method,
        "panels": panel_entries,
        "figure_caption": caption,
    }


def process_figure(
    png_path: Path,
    *,
    figures_dir: Path,
    model: str | None,
    overwrite: bool,
    http_post: Any | None = None,
    paper_dir: Path | None = None,
    xrd_only: bool = True,
    triage_model: str | None = None,
    prior_xrd_classification: XrdClassifyResult | None = None,
    metrics: PipelineMetrics | None = None,
    classify_max_side: int | None = None,
) -> dict[str, Any]:
    """Reuse stored XRD classify when present; triage + digitize when eligible.

    ``model`` is treated as the triage/classify model (gpt-4.1-mini by default).
    When no stored classification exists, classify+triage are consolidated into
    one structured vision call. When ``xrd_only`` is True (default), non-XRD
    crops are moved to ``non_xrd_figures/`` and recorded as ``skipped_not_xrd``.
    Uncertain classifications are kept (high recall).
    """
    figure_id, figure_dir, staged_png = stage_figure_directory(png_path, figures_dir)
    entry: dict[str, Any] = {
        "figure_id": figure_id,
        "figure_dir": str(figure_dir),
        "source_png": str(staged_png),
        "status": "pending",
    }
    resolved_paper_dir = Path(paper_dir) if paper_dir is not None else figures_dir.parent
    triage_model_name = resolve_triage_model(triage_model or model)
    stats = metrics
    max_side = resolve_classify_max_side(classify_max_side)

    caption, _body_text = load_figure_text_context(
        resolved_paper_dir, figure_id=figure_id
    )
    xrd_cls = prior_xrd_classification
    triage = None
    combined_call = False
    if xrd_cls is None:
        xrd_cls = lookup_stored_xrd_classification(
            resolved_paper_dir,
            figure_id=figure_id,
            image_path=staged_png,
        )
    if xrd_cls is not None:
        entry["xrd_classification_reused"] = True
        LOGGER.info(
            "Reusing stored XRD classification for %s (is_xrd=%s confidence=%s)",
            figure_id,
            xrd_cls.is_xrd,
            xrd_cls.confidence,
        )
    else:
        try:
            # No stored classify → one combined vision call for classify+triage.
            xrd_cls, triage = classify_and_triage_figure_image(
                staged_png,
                caption=caption,
                model=triage_model_name,
                http_post=http_post,
                max_side=max_side,
                metrics=stats,
            )
            entry["xrd_classification_reused"] = False
            entry["classify_triage_combined"] = True
            combined_call = True
        except Exception as exc:
            LOGGER.exception("Combined classify+triage failed for %s", staged_png.name)
            entry["status"] = "xrd_classify_failed"
            entry["error"] = str(exc)
            return entry

    entry["xrd_classification"] = xrd_cls.to_dict()
    if caption:
        entry["figure_caption"] = caption

    # High recall: only skip when confidently non-XRD.
    if xrd_only and not xrd_cls.needs_full_analysis:
        LOGGER.info(
            "Skipping %s (not XRD): %s",
            figure_id,
            xrd_cls.reason or "OpenAI classified as non-XRD",
        )
        entry["status"] = "skipped_not_xrd"
        # Keep non-XRD crops under non_xrd_figures/ so only XRD remain in xrd_figures/.
        moved = move_crop_to_non_xrd_figures(resolved_paper_dir, staged_png)
        if moved is not None:
            entry["non_xrd_path"] = str(moved)
            entry["source_png"] = str(moved)
        return entry

    classify_path = figure_dir / f"{figure_id}.xrd_classify.json"
    classify_path.write_text(
        json.dumps(xrd_cls.to_dict(), indent=2), encoding="utf-8"
    )
    entry["xrd_classify_path"] = str(classify_path)

    if triage is None:
        try:
            triage = triage_figure_image(
                staged_png,
                model=triage_model_name,
                http_post=http_post,
                metrics=stats,
            )
        except Exception as exc:
            LOGGER.exception("Triage failed for %s", staged_png.name)
            entry["status"] = "triage_failed"
            entry["error"] = str(exc)
            return entry
    elif combined_call:
        LOGGER.info("Using combined-call triage for %s", figure_id)

    triage_path = save_triage_result(triage, figure_dir / f"{figure_id}.triage.json")
    route = digitization_route(triage)
    entry["triage"] = _triage_entry_dict(triage, triage_path, route)

    if route == "reject":
        LOGGER.info(
            "Skipping %s (not digitizable): %s",
            figure_id,
            triage.reason or triage.curve_layout,
        )
        entry["status"] = "skipped_not_digitizable"
        return entry

    if route == "unsupported":
        LOGGER.info(
            "Skipping %s (unsupported layout %s): %s",
            figure_id,
            triage.curve_layout,
            triage.reason or "",
        )
        entry["status"] = f"skipped_unsupported_{triage.curve_layout}"
        return entry

    if route == "multipanel":
        LOGGER.info(
            "Multipanel figure %s → split and digitize panels (%s)",
            figure_id,
            ", ".join(triage.preprocessing_reasons) or "multiple_panels",
        )
        entry["status"] = "requires_preprocessing"
        try:
            multi = process_multipanel_figure(
                staged_png,
                figure_id=figure_id,
                figure_dir=figure_dir,
                paper_dir=resolved_paper_dir,
                figure_triage=triage,
                model=triage_model_name,
                overwrite=overwrite,
                http_post=http_post,
            )
        except Exception as exc:
            LOGGER.exception("Multipanel processing failed for %s", figure_id)
            entry["status"] = "digitize_failed"
            entry["error"] = str(exc)
            return entry
        entry.update(multi)
        return entry

    try:
        dig = _digitize_routed_figure(
            staged_png,
            figure_id=figure_id,
            figure_dir=figure_dir,
            triage=triage,
            route=route,
            overwrite=overwrite,
        )
    except (ClipdropError, FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        LOGGER.error("Digitization failed for %s: %s", figure_id, exc)
        entry["status"] = "digitize_failed"
        entry["error"] = str(exc)
        return entry
    except Exception as exc:
        LOGGER.exception("Digitization failed for %s", figure_id)
        entry["status"] = "digitize_failed"
        entry["error"] = str(exc)
        return entry

    entry["status"] = "digitized"
    entry["use_clipdrop"] = dig["use_clipdrop"]
    entry["outputs"] = dig["outputs"]
    LOGGER.info(
        "Digitized %s (route=%s clipdrop=%s) → %s",
        figure_id,
        route,
        dig["use_clipdrop"],
        dig["outputs"].get("csv") or dig["outputs"].get("stacked_json"),
    )
    return entry


def process_pdf_benchmark(
    pdf_path: Path,
    output_root: Path,
    *,
    grobid_url: str,
    figure_dpi: int,
    overwrite: bool,
    xrd_dir: Path,
    not_xrd_dir: Path,
    model: str | None = None,
    http_post: Any | None = None,
) -> dict[str, Any]:
    """
    Scrape one PDF, extract all figure crops, classify with OpenAI, skip digitize.

    Copies each crop into the global ``xrd/`` or ``not_xrd/`` folder based on
    OpenAI vision classification (image + GROBID caption when available).
    """
    paper_dir = paper_output_dir(output_root, pdf_path)
    if paper_dir.exists() and overwrite:
        LOGGER.info("Removing existing output: %s", paper_dir)
        shutil.rmtree(paper_dir)
    paper_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Benchmark scrape %s → %s", pdf_path.name, paper_dir)
    document = parse_pdf(
        pdf_path=pdf_path,
        output_directory=paper_dir,
        grobid_url=grobid_url,
        extract_figures=True,
        figure_dpi=figure_dpi,
        xrd_figures_only=False,
    )

    pdf_stem = pdf_path.stem
    figure_entries: list[dict[str, Any]] = []
    for figure in document.figures:
        image_paths = [Path(p) for p in (figure.image_paths or []) if p]
        if not image_paths:
            figure_entries.append(
                {
                    "figure_id": figure.figure_id,
                    "label": figure.label,
                    "status": "not_extracted",
                    "caption": figure.caption,
                }
            )
            continue

        crop_entries: list[dict[str, Any]] = []
        copied_xrd_paths: list[str] = []
        copied_not_xrd_paths: list[str] = []
        classify_failed = False

        for image_path in image_paths:
            if not image_path.is_file():
                LOGGER.warning("Missing crop for %s: %s", figure.figure_id, image_path)
                crop_entries.append(
                    {
                        "source_path": str(image_path),
                        "status": "missing_file",
                    }
                )
                continue

            try:
                xrd_cls = classify_xrd_figure_image(
                    image_path,
                    caption=figure.caption or None,
                    model=model,
                    http_post=http_post,
                )
            except Exception as exc:
                LOGGER.exception(
                    "XRD classification failed for %s (%s)",
                    figure.figure_id,
                    image_path.name,
                )
                classify_failed = True
                crop_entries.append(
                    {
                        "source_path": str(image_path),
                        "status": "classify_failed",
                        "error": str(exc),
                    }
                )
                continue

            is_xrd = bool(xrd_cls.is_xrd)
            bucket = BENCHMARK_XRD_DIR if is_xrd else BENCHMARK_NOT_XRD_DIR
            dest = copy_figure_to_benchmark_bucket(
                image_path,
                pdf_stem=pdf_stem,
                is_xrd=is_xrd,
                xrd_dir=xrd_dir,
                not_xrd_dir=not_xrd_dir,
            )
            if is_xrd:
                copied_xrd_paths.append(str(dest))
            else:
                copied_not_xrd_paths.append(str(dest))
            LOGGER.info(
                "Benchmark %s → %s/%s (%s)",
                image_path.name,
                bucket,
                dest.name,
                xrd_cls.reason or ("xrd" if is_xrd else "not_xrd"),
            )
            crop_entries.append(
                {
                    "source_path": str(image_path),
                    "benchmark_path": str(dest),
                    "bucket": bucket,
                    "is_xrd": is_xrd,
                    "reason": xrd_cls.reason,
                    "status": "copied",
                }
            )

        any_copied = bool(copied_xrd_paths or copied_not_xrd_paths)
        if classify_failed and not any_copied:
            status = "classify_failed"
        elif any_copied:
            status = "copied"
        else:
            status = "copy_failed"

        figure_entries.append(
            {
                "figure_id": figure.figure_id,
                "label": figure.label,
                "is_xrd": any(c.get("is_xrd") for c in crop_entries if "is_xrd" in c),
                "status": status,
                "caption": figure.caption,
                "crops": crop_entries,
                "benchmark_paths_xrd": copied_xrd_paths,
                "benchmark_paths_not_xrd": copied_not_xrd_paths,
            }
        )

    copied_xrd = sum(len(e.get("benchmark_paths_xrd") or []) for e in figure_entries)
    copied_not_xrd = sum(
        len(e.get("benchmark_paths_not_xrd") or []) for e in figure_entries
    )
    manifest = {
        "mode": "benchmark",
        "classifier": "openai",
        "source_pdf": str(pdf_path.resolve()),
        "output_directory": str(paper_dir.resolve()),
        "figures_total": len(document.figures),
        "copied_xrd": copied_xrd,
        "copied_not_xrd": copied_not_xrd,
        "not_extracted": sum(
            1 for e in figure_entries if e.get("status") == "not_extracted"
        ),
        "classify_failed": sum(
            1 for e in figure_entries if e.get("status") == "classify_failed"
        ),
        "figures": figure_entries,
    }
    manifest_path = paper_dir / "benchmark_paper_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Wrote paper benchmark manifest: %s", manifest_path)
    return manifest


def process_pdf(
    pdf_path: Path,
    output_root: Path,
    *,
    grobid_url: str,
    figure_dpi: int,
    model: str | None,
    overwrite: bool,
    http_post: Any | None = None,
    xrd_only: bool = True,
    digitize: bool = False,
    analysis_model: str | None = None,
    triage_model: str | None = None,
    run_paper_analysis: bool = False,
    xrd_figures_only: bool = False,
    enrich_workers: int | None = None,
    classify_max_side: int | None = None,
    enrich_overwrite: bool | None = None,
) -> dict[str, Any]:
    """Scrape one PDF, enrich figure_analysis.json, optionally triage/digitize."""
    paper_dir = paper_output_dir(output_root, pdf_path)
    if paper_dir.exists() and overwrite:
        LOGGER.info("Removing existing output: %s", paper_dir)
        shutil.rmtree(paper_dir)
    paper_dir.mkdir(parents=True, exist_ok=True)

    analysis_model_name = resolve_analysis_model(analysis_model or model)
    triage_model_name = resolve_triage_model(triage_model)
    # Directory wipe implies full re-enrich; otherwise honor enrich_overwrite /
    # --overwrite for fingerprint resume skipping.
    force_enrich = bool(overwrite if enrich_overwrite is None else enrich_overwrite)

    LOGGER.info("Scraping %s → %s", pdf_path.name, paper_dir)
    # Default: extract every crop; two-tier vision gates XRD during enrichment.
    # Optional GROBID prefilter via xrd_figures_only (off by default for recall).
    with _GROBID_SLOTS:
        parse_pdf(
            pdf_path=pdf_path,
            output_directory=paper_dir,
            grobid_url=grobid_url,
            extract_figures=True,
            figure_dpi=figure_dpi,
            xrd_figures_only=xrd_figures_only,
        )

    extracted_dir = paper_dir / EXTRACTED_FIGURES_DIR
    pngs = collect_figure_pngs(extracted_dir)
    figures_total = len(pngs)

    enrich_metrics = PipelineMetrics()
    # Vision metadata enrichment while crops are still flat under figures/*.png.
    # Enrichment moves non-XRD → non_xrd_figures/ and renames figures/ → xrd_figures/.
    analysis_json = enrich_figure_analysis_json(
        paper_dir,
        analysis_model=analysis_model_name,
        triage_model=triage_model_name,
        run_paper_analysis=run_paper_analysis,
        http_post=http_post,
        overwrite=force_enrich,
        workers=enrich_workers,
        classify_max_side=classify_max_side,
        metrics=enrich_metrics,
    )

    if not digitize:
        manifest = {
            "source_pdf": str(pdf_path.resolve()),
            "output_directory": str(paper_dir.resolve()),
            "digitize": False,
            "figure_analysis_json": str(analysis_json) if analysis_json else None,
            "figures_total": figures_total,
            "analysis_model": analysis_model_name,
            "triage_model": triage_model_name,
            "paper_analysis": run_paper_analysis,
            "enrichment_metrics": enrich_metrics.to_dict(),
            "kept_xrd": None,
            "skipped_not_xrd": 0,
            "digitized": 0,
            "skipped": 0,
            "failed": 0,
            "figures": [],
        }
        manifest_path = paper_dir / "digitization_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        LOGGER.info(
            "Digitize skipped (pass --digitize to triage/digitize). Wrote %s",
            manifest_path,
        )
        return manifest

    figures_dir = paper_figures_dir(paper_dir)
    pngs = collect_figure_pngs(figures_dir)
    figure_entries: list[dict[str, Any]] = []
    digitize_metrics = PipelineMetrics(
        classify_model=triage_model_name,
        analysis_model=analysis_model_name,
    )

    for png_path in pngs:
        LOGGER.info("=== %s ===", png_path.name)
        figure_entries.append(
            process_figure(
                png_path,
                figures_dir=figures_dir,
                model=triage_model_name,
                triage_model=triage_model_name,
                overwrite=True,
                http_post=http_post,
                paper_dir=paper_dir,
                xrd_only=xrd_only,
                metrics=digitize_metrics,
                classify_max_side=classify_max_side,
            )
        )
    digitize_metrics.write_json(paper_dir / "digitize_metrics.json")
    digitize_metrics.log_summary(LOGGER)

    rewrite_figure_paths_after_staging(paper_dir)

    def _is_digitized(status: str) -> bool:
        return status in {"digitized", "digitized_partial"}

    manifest = {
        "source_pdf": str(pdf_path.resolve()),
        "output_directory": str(paper_dir.resolve()),
        "digitize": True,
        "figure_analysis_json": str(analysis_json) if analysis_json else None,
        "xrd_only": xrd_only,
        "figures_total": figures_total,
        "kept_xrd": sum(
            1 for e in figure_entries if e.get("status") != "skipped_not_xrd"
        ),
        "skipped_not_xrd": sum(
            1 for e in figure_entries if e.get("status") == "skipped_not_xrd"
        ),
        "digitized": sum(1 for e in figure_entries if _is_digitized(str(e.get("status")))),
        "skipped": sum(
            1
            for e in figure_entries
            if str(e.get("status", "")).startswith("skipped_")
        ),
        "failed": sum(
            1
            for e in figure_entries
            if str(e.get("status", "")).endswith("_failed")
        ),
        "figures": figure_entries,
    }
    manifest_path = paper_dir / "digitization_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Wrote manifest: %s", manifest_path)
    return manifest


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        LOGGER.warning("Ignoring invalid %s=%r", name, raw)
        return default


# GROBID's fulltext endpoint is fragile under concurrent requests (see
# k8s/run.sh). With --paper-workers > 1 only the LLM stages overlap; PDF
# parsing stays serialized unless XRD_GROBID_CONCURRENCY is raised.
_GROBID_SLOTS = threading.BoundedSemaphore(max(1, _env_int("XRD_GROBID_CONCURRENCY", 1)))


def resolve_paper_workers(value: int | None = None) -> int:
    """CLI value, else ``XRD_PAPER_WORKERS``, else 1 (sequential, as before)."""
    if value is None:
        value = _env_int("XRD_PAPER_WORKERS", 1)
    return max(1, int(value))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a PDF file or a directory containing PDFs (searched recursively)",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Output root directory (each PDF writes to <output_dir>/<pdf_stem>/)",
    )
    parser.add_argument(
        "--grobid-url",
        default="http://localhost:8070",
        help="Base URL of the GROBID server",
    )
    parser.add_argument(
        "--figure-dpi",
        type=int,
        default=300,
        help="DPI used when rendering cropped figure images",
    )
    parser.add_argument(
        "--model",
        "--analysis-model",
        dest="analysis_model",
        default=None,
        help=(
            "OpenAI model for full scientific enrichment "
            "(default: OPENAI_ANALYSIS_MODEL / OPENAI_MODEL / gpt-4.1). "
            "Does not override classify/triage."
        ),
    )
    parser.add_argument(
        "--triage-model",
        default=None,
        help=(
            "OpenAI model for XRD classification and layout/ClipDrop triage "
            "(default: OPENAI_TRIAGE_MODEL / gpt-4.1-mini)"
        ),
    )
    parser.add_argument(
        "--paper-analysis",
        action="store_true",
        help=(
            "Run optional paper-level XRD synthesis after figure enrichment "
            "(also enabled by XRD_RUN_PAPER_ANALYSIS=1)"
        ),
    )
    parser.add_argument(
        "--xrd-figures-only",
        action="store_true",
        help=(
            "Optional GROBID XRD prefilter before vision (disabled by default "
            "to maximize figure coverage)"
        ),
    )
    parser.add_argument(
        "--digitize",
        action="store_true",
        help=(
            "After scrape+analysis, run triage/digitize on cropped figures "
            "(reuses enrichment XRD classification; default: scrape+analysis only)"
        ),
    )
    parser.add_argument(
        "--all-figures",
        action="store_true",
        help=(
            "With --digitize: keep and triage every extracted crop instead of "
            "moving figures that OpenAI classifies as non-XRD into "
            f"{NON_XRD_FIGURES_DIR}/ (default: XRD-only digitize under "
            f"{XRD_FIGURES_DIR}/)"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace an existing <output_dir>/<pdf_stem>/ directory and force "
            "re-enrichment (ignores enrichment_meta resume fingerprints)"
        ),
    )
    parser.add_argument(
        "--enrich-overwrite",
        action="store_true",
        help=(
            "Force re-classify/re-analyze even when enrichment_meta matches "
            "(does not delete the paper directory)"
        ),
    )
    parser.add_argument(
        "--enrich-workers",
        type=int,
        default=None,
        help=(
            f"Parallel workers for figure enrichment within a paper "
            f"(default: XRD_ENRICH_WORKERS / {DEFAULT_ENRICH_WORKERS})"
        ),
    )
    parser.add_argument(
        "--classify-max-side",
        type=int,
        default=None,
        help=(
            "Downscale classify/combined vision inputs so max(h,w) <= this "
            "(default: XRD_CLASSIFY_MAX_SIDE / 1280; 0 disables). Full "
            "scientific enrichment still uses higher-resolution encoding."
        ),
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help=(
            "Extract all figure crops, classify each with OpenAI as XRD or not, "
            "skip triage/digitization, and copy into global "
            f"<output_dir>/{BENCHMARK_XRD_DIR}/ or "
            f"<output_dir>/{BENCHMARK_NOT_XRD_DIR}/"
        ),
    )
    parser.add_argument(
        "--analysis-profile",
        choices=["baseline", "optimized"],
        default=None,
        help=(
            "Detailed-analysis request profile (default: XRD_ANALYSIS_PROFILE / "
            "baseline). 'optimized' is EXPERIMENTAL until validated on GPU: "
            "compact output format, bounded generation, caption-based classify "
            "skip. Output JSON schema is unchanged. See GPU_VALIDATION.md."
        ),
    )
    parser.add_argument(
        "--paper-workers",
        type=int,
        default=None,
        help=(
            "PDFs processed concurrently (default: XRD_PAPER_WORKERS / 1). All "
            "papers share the LLM_MAX_CONCURRENCY limit, so raising this keeps "
            "a batching server (vLLM) busy across paper boundaries. Ignored "
            "(forced to 1) with --digitize or --benchmark."
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Debug logging",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(threadName)s | %(message)s",
    )
    if args.analysis_profile:
        # Environment is the single source for both classify and analysis
        # (AnalysisSettings.resolve and figure_triage read it).
        os.environ["XRD_ANALYSIS_PROFILE"] = args.analysis_profile
    settings = AnalysisSettings.resolve()
    LOGGER.info("Analysis profile: %s (%s)", settings.profile, settings.fingerprint())
    paper_workers = resolve_paper_workers(args.paper_workers)
    if paper_workers > 1 and (args.digitize or args.benchmark):
        LOGGER.warning("--paper-workers > 1 is not supported with --digitize/--benchmark; using 1")
        paper_workers = 1

    try:
        pdf_paths = collect_pdf_paths(args.input_path.resolve())
    except (FileNotFoundError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1

    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    xrd_dir: Path | None = None
    not_xrd_dir: Path | None = None
    if args.benchmark:
        if args.overwrite:
            xrd_dir, not_xrd_dir = reset_benchmark_dirs(output_root)
        else:
            xrd_dir, not_xrd_dir = benchmark_dirs(output_root)
            xrd_dir.mkdir(parents=True, exist_ok=True)
            not_xrd_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info(
            "Benchmark buckets: %s | %s",
            xrd_dir,
            not_xrd_dir,
        )

    summaries: list[dict[str, Any]] = []
    failures: list[tuple[Path, str]] = []
    all_figure_entries: list[dict[str, Any]] = []

    def run_one(index: int, pdf_path: Path) -> dict[str, Any]:
        LOGGER.info("Processing PDF %d/%d: %s", index, len(pdf_paths), pdf_path)
        if args.benchmark:
            assert xrd_dir is not None and not_xrd_dir is not None
            return process_pdf_benchmark(
                pdf_path,
                output_root,
                grobid_url=args.grobid_url,
                figure_dpi=args.figure_dpi,
                overwrite=args.overwrite,
                xrd_dir=xrd_dir,
                not_xrd_dir=not_xrd_dir,
                model=resolve_triage_model(args.triage_model),
            )
        else:
            return process_pdf(
                pdf_path,
                output_root,
                grobid_url=args.grobid_url,
                figure_dpi=args.figure_dpi,
                model=args.analysis_model,
                analysis_model=args.analysis_model,
                triage_model=args.triage_model,
                overwrite=args.overwrite,
                xrd_only=not args.all_figures,
                digitize=args.digitize,
                run_paper_analysis=bool(
                    args.paper_analysis
                    or env_flag("XRD_RUN_PAPER_ANALYSIS", False)
                ),
                xrd_figures_only=args.xrd_figures_only,
                enrich_workers=args.enrich_workers,
                classify_max_side=args.classify_max_side,
                enrich_overwrite=bool(args.enrich_overwrite or args.overwrite),
            )

    def report(pdf_path: Path, summary: dict[str, Any]) -> None:
        summaries.append(summary)
        if args.benchmark:
            for entry in summary.get("figures", []):
                row = dict(entry)
                row["source_pdf"] = str(pdf_path.resolve())
                row["pdf_stem"] = pdf_path.stem
                all_figure_entries.append(row)
            print(
                f"{pdf_path.name}: xrd={summary['copied_xrd']} "
                f"not_xrd={summary['copied_not_xrd']} "
                f"not_extracted={summary['not_extracted']} "
                f"→ {summary['output_directory']}"
            )
        else:
            if summary.get("digitize"):
                print(
                    f"{pdf_path.name}: kept_xrd={summary.get('kept_xrd', 0)} "
                    f"skipped_not_xrd={summary.get('skipped_not_xrd', 0)} "
                    f"digitized={summary['digitized']} "
                    f"skipped={summary['skipped']} failed={summary['failed']} "
                    f"→ {summary['output_directory']}"
                )
            else:
                print(
                    f"{pdf_path.name}: figures={summary.get('figures_total', 0)} "
                    f"digitize=skipped "
                    f"→ {summary['output_directory']}"
                )

    def record_failure(pdf_path: Path, exc: Exception) -> None:
        LOGGER.error("Failed on %s: %s", pdf_path, exc, exc_info=exc)
        failures.append((pdf_path, str(exc)))

    if paper_workers <= 1 or len(pdf_paths) <= 1:
        for index, pdf_path in enumerate(pdf_paths, start=1):
            try:
                summary = run_one(index, pdf_path)
            except Exception as exc:
                record_failure(pdf_path, exc)
                continue
            report(pdf_path, summary)
    else:
        LOGGER.info("Processing %d PDFs with %d paper workers", len(pdf_paths), paper_workers)
        with ThreadPoolExecutor(max_workers=paper_workers, thread_name_prefix="paper") as pool:
            futures = {
                pool.submit(run_one, index, pdf_path): pdf_path
                for index, pdf_path in enumerate(pdf_paths, start=1)
            }
            for future in as_completed(futures):
                pdf_path = futures[future]
                try:
                    summary = future.result()
                except Exception as exc:
                    record_failure(pdf_path, exc)
                    continue
                report(pdf_path, summary)

    if args.benchmark and xrd_dir is not None and not_xrd_dir is not None:
        batch_manifest = {
            "mode": "benchmark",
            "classifier": "openai",
            "output_root": str(output_root),
            "xrd_dir": str(xrd_dir),
            "not_xrd_dir": str(not_xrd_dir),
            "pdfs_total": len(pdf_paths),
            "pdfs_succeeded": len(summaries),
            "pdfs_failed": len(failures),
            "figures_copied_xrd": sum(s.get("copied_xrd", 0) for s in summaries),
            "figures_copied_not_xrd": sum(
                s.get("copied_not_xrd", 0) for s in summaries
            ),
            "figures": all_figure_entries,
            "failures": [
                {"source_pdf": str(path), "error": err} for path, err in failures
            ],
        }
        manifest_path = output_root / BENCHMARK_MANIFEST_NAME
        manifest_path.write_text(
            json.dumps(batch_manifest, indent=2),
            encoding="utf-8",
        )
        LOGGER.info("Wrote benchmark manifest: %s", manifest_path)
        print(
            f"Benchmark: xrd={batch_manifest['figures_copied_xrd']} "
            f"not_xrd={batch_manifest['figures_copied_not_xrd']} "
            f"→ {xrd_dir} | {not_xrd_dir}"
        )

    if len(pdf_paths) > 1:
        LOGGER.info(
            "Batch done: %d succeeded, %d failed (of %d PDFs)",
            len(summaries),
            len(failures),
            len(pdf_paths),
        )
        for path, err in failures:
            LOGGER.error("  failed %s: %s", path.name, err)

    if failures and not summaries:
        return 1
    if failures:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
