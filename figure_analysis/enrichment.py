"""Per-paper figure enrichment: classify gate → detailed XRD analysis.

This is the orchestration that turns ``<stem>.figure_analysis.json`` (crops +
captions + context from GROBID) into enriched entries with an ``analysis``
block. It used to live inside ``scripts/scrape_and_digitize.py``; the CLI now
calls :func:`enrich_paper` and injects the classify / analyze functions so
tests (and benchmarks) can substitute them.

Flow per figure (bounded thread pool, shared process-wide LLM semaphore):

1. resolve the crop on disk (missing → stub entry, never silently dropped);
2. resume-skip when ``enrichment_meta`` fingerprints still match;
3. cheap classify gate (high recall). With
   ``skip_classify_on_xrd_caption`` the gate is skipped when the caption
   clearly says XRD -- the detailed call returns ``is_xrd`` itself, so the
   classify request would only add latency;
4. detailed analysis (mode from :class:`AnalysisSettings`);
5. checkpoint after every figure (atomic write; pending figures keep their
   captions so an interrupted run resumes with full context).
"""

from __future__ import annotations

import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from figure_analysis.analysis_settings import AnalysisSettings
from figure_analysis.caption_hints import caption_xrd_hint
from figure_analysis.config import env_flag, resolve_analysis_model, resolve_triage_model
from figure_analysis.enrich_resume import (
    ENRICHMENT_META_KEY,
    build_enrichment_meta,
    can_resume_enrichment,
    image_file_sha256,
)
from figure_analysis.image_util import resolve_classify_max_side
from figure_analysis.metrics import PipelineMetrics
from figure_analysis.paper_layout import (
    figure_analysis_json_path,
    figure_entries_from_analysis_payload,
    filter_figure_analysis_to_existing_images,
    move_crop_to_non_xrd_figures,
    recover_orphan_figure_images,
    rename_figures_dir_to_xrd_figures,
    resolve_figure_image_path,
    write_json_atomic,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_ENRICH_WORKERS = 4


@dataclass
class GateDecision:
    """Minimal classify result used when the classify call is skipped."""

    is_xrd: bool = True
    confidence: str = "high"
    reason: str = ""

    @property
    def needs_full_analysis(self) -> bool:
        return bool(self.is_xrd) or self.confidence == "low"


def resolve_enrich_workers(workers: int | None = None) -> int:
    """Figure-level parallelism within one paper.

    Explicit value > ``XRD_ENRICH_WORKERS`` > backend default (qwen:
    ``LLM_MAX_CONCURRENCY``, which defaults to 1, so serial as before;
    otherwise 4). All workers still share the process-wide
    ``LLM_MAX_CONCURRENCY`` semaphore, which is the real inference budget.
    """
    import os

    if workers is not None:
        return max(1, int(workers))
    raw = os.environ.get("XRD_ENRICH_WORKERS")
    if raw and raw.strip().isdigit():
        return max(1, int(raw.strip()))
    try:
        from figure_analysis.llm_backend import resolve_backend, resolve_max_concurrency

        if resolve_backend() == "qwen":
            # Keep enough workers to fill the configured server concurrency.
            return max(1, resolve_max_concurrency("qwen"))
    except Exception:
        pass
    return DEFAULT_ENRICH_WORKERS


def _strip_private(item: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in item.items() if not str(k).startswith("_")}


def _assemble_payload(
    base_payload: dict[str, Any],
    figures_total: int,
    figures: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "title": base_payload.get("title"),
        "doi": base_payload.get("doi"),
        "authors": base_payload.get("authors") or [],
        "figures_total": figures_total,
        "xrd_figures": sum(1 for e in figures if e.get("is_xrd")),
        "figures": figures,
    }


def checkpoint_figures(
    inputs: list[dict[str, Any]],
    slot_results: list[Optional[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Entries to persist mid-run: finished results + untouched pending inputs.

    Pending inputs are kept (with caption/text) so a resumed run analyses
    them with the same context; gated non-XRD results are dropped as in the
    final output.
    """
    kept: list[dict[str, Any]] = []
    for original, result in zip(inputs, slot_results):
        if result is None:
            kept.append(_strip_private(original))
        elif not result.get("_omit"):
            kept.append(_strip_private(result))
    return kept


def enrich_paper(
    paper_dir: Path,
    *,
    classify_fn: Callable[..., Any],
    analyze_fn: Callable[..., Any],
    client_factory: Callable[[str], Any],
    analyze_paper_fn: Callable[..., Any] | None = None,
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
    """Two-tier vision enrichment of one paper directory (see module docstring)."""
    from figure_analysis.analyzer import analysis_to_dataset_dict

    paper_dir = paper_dir.resolve()
    json_path = figure_analysis_json_path(paper_dir)
    if json_path is None:
        LOGGER.warning("No figure_analysis.json under %s; skipping enrichment", paper_dir)
        return None

    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.error("Failed to read %s: %s", json_path, exc)
        return None

    if not isinstance(payload, (list, dict)):
        LOGGER.error("Unexpected figure_analysis.json shape in %s", json_path)
        return None
    figures = figure_entries_from_analysis_payload(payload)
    base_payload = payload if isinstance(payload, dict) else {}

    figures = filter_figure_analysis_to_existing_images(paper_dir, figures)
    figures = recover_orphan_figure_images(paper_dir, figures)
    figures_total = len(figures)

    settings = settings or AnalysisSettings.resolve()
    analysis_model_name = resolve_analysis_model(analysis_model or model)
    triage_model_name = resolve_triage_model(triage_model)
    worker_count = resolve_enrich_workers(workers)
    max_side = resolve_classify_max_side(classify_max_side)
    do_paper = (
        bool(run_paper_analysis)
        if run_paper_analysis is not None
        else env_flag("XRD_RUN_PAPER_ANALYSIS", False)
    )
    # Baseline keeps the historical fingerprint so existing runs resume.
    analysis_prompt_version = settings.analysis_prompt_version

    vision_client = client
    client_lock = threading.Lock()
    checkpoint_lock = threading.Lock()
    paper_cache_prefix = re.sub(r"[^\w.-]+", "_", paper_dir.name).strip("_") or "paper"

    stats = metrics or PipelineMetrics()
    stats.classify_model = triage_model_name
    stats.analysis_model = analysis_model_name
    stats.workers = worker_count
    stats.overwrite = overwrite
    stats.downscale_classify_max_side = max_side
    stats.analysis_profile = settings.profile

    gated_paths: list[Path] = []
    gated_lock = threading.Lock()
    slot_results: list[dict[str, Any] | None] = [None] * figures_total

    def _ensure_client():
        nonlocal vision_client
        if vision_client is not None:
            return vision_client
        with client_lock:
            if vision_client is None:
                vision_client = client_factory(analysis_model_name)
            return vision_client

    def _meta(image_hash: str) -> dict[str, str]:
        return build_enrichment_meta(
            image_hash=image_hash,
            classify_model=triage_model_name,
            analysis_model=analysis_model_name,
            analysis_prompt_version=analysis_prompt_version,
        )

    def _omit(entry: dict[str, Any]) -> dict[str, Any]:
        return {"_omit": True, "figure_id": entry.get("figure_id")}

    def _process_one(index: int, raw_entry: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        entry = dict(raw_entry)
        entry.pop("xrd_classification", None)
        entry.pop("classification_error", None)
        image_path = resolve_figure_image_path(paper_dir, entry.get("figure_path", ""))
        if image_path is None:
            stats.bump("missing")
            entry["is_xrd"] = False
            entry["analysis"] = None
            entry["association_status"] = entry.get("association_status") or "missing_image"
            entry["association_note"] = (
                entry.get("association_note")
                or "figure_path did not resolve to an on-disk crop during enrichment."
            )
            LOGGER.warning(
                "Missing image for figure entry %s (%s); kept unresolved stub",
                entry.get("figure_id") or entry.get("figure"),
                entry.get("figure_path"),
            )
            return index, entry

        entry["figure_path"] = str(image_path)
        if not entry.get("figure_id"):
            entry["figure_id"] = image_path.stem

        caption = str(entry.get("caption") or "") or None
        hint = caption_xrd_hint(caption)
        stats.bump(
            {"likely_xrd": "caption_hint_likely_xrd",
             "likely_non_xrd": "caption_hint_likely_non_xrd"}.get(hint, "caption_hint_unknown")
        )

        if can_resume_enrichment(
            entry,
            image_path=image_path,
            classify_model=triage_model_name,
            analysis_model=analysis_model_name,
            overwrite=overwrite,
            analysis_prompt_version=analysis_prompt_version,
        ):
            stats.bump("skipped_resume")
            LOGGER.info(
                "Resume skip for %s (enrichment_meta match)",
                entry.get("figure_id") or image_path.name,
            )
            return index, entry

        try:
            figure_number = int(entry["figure"]) if entry.get("figure") is not None else None
        except (TypeError, ValueError):
            figure_number = None

        if settings.skip_classify_on_xrd_caption and hint == "likely_xrd":
            # The detailed call has its own is_xrd gate; a separate classify
            # request would only add a model round trip.
            stats.bump("skipped_classify_caption")
            xrd_cls: Any = GateDecision(is_xrd=True, reason="caption_hint:likely_xrd")
        else:
            try:
                xrd_cls = classify_fn(
                    image_path,
                    caption=caption,
                    model=triage_model_name,
                    http_post=http_post,
                    max_side=max_side,
                    metrics=stats,
                )
            except Exception as exc:
                LOGGER.exception("XRD classification failed for %s; enriching anyway", image_path)
                xrd_cls = GateDecision(is_xrd=True, confidence="low",
                                       reason=f"classify_failed:{exc}")

        if not xrd_cls.needs_full_analysis:
            stats.bump("gated_not_xrd")
            with gated_lock:
                gated_paths.append(image_path)
            LOGGER.info(
                "Figure %s (%s) gated as non-XRD (classify; caption_hint=%s)",
                entry.get("figure_id") or entry.get("figure"),
                image_path.name,
                hint,
            )
            return index, _omit(entry)

        local_client = _ensure_client()
        analyze_kwargs: dict[str, Any] = dict(
            client=local_client,
            cache_key=f"figure_analysis/{paper_cache_prefix}/{image_path.stem}",
            caption=caption,
            text=str(entry.get("text") or "") or None,
            figure_number=figure_number,
            metrics=stats,
        )
        if settings.profile != "baseline" or settings.mode != "baseline":
            analyze_kwargs["settings"] = settings
        try:
            result = analyze_fn(image_path, **analyze_kwargs)
        except FileNotFoundError as exc:
            stats.bump("missing")
            entry["is_xrd"] = False
            entry["analysis"] = None
            entry["association_status"] = "missing_image"
            entry["association_note"] = str(exc)
            LOGGER.warning("Image disappeared during enrichment: %s", image_path)
            return index, entry
        except Exception as exc:
            LOGGER.exception("Vision analysis failed for %s", image_path)
            entry["is_xrd"] = False
            entry["analysis"] = None
            entry["analysis_error"] = str(exc)
            entry["association_status"] = "analysis_failed"
            entry["association_note"] = "Vision analysis failed; crop preserved for retry."
            stats.bump("failed")
            if image_path.is_file():
                return index, entry
            return index, _omit(entry)

        if not result.is_xrd:
            stats.bump("analyzed_not_xrd")
            with gated_lock:
                gated_paths.append(image_path)
            LOGGER.info(
                "Figure %s (%s) classified as non-XRD after full analysis",
                entry.get("figure_id") or entry.get("figure"),
                image_path.name,
            )
            return index, _omit(entry)

        entry["is_xrd"] = True
        entry["analysis"] = analysis_to_dataset_dict(result)
        entry.pop("analysis_error", None)
        try:
            image_hash = image_file_sha256(image_path)
        except OSError:
            image_hash = ""
        entry[ENRICHMENT_META_KEY] = _meta(image_hash)
        if entry.get("association_status") == "unresolved":
            entry["association_status"] = "recovered"
        stats.bump("analyzed_xrd")
        LOGGER.info(
            "Analyzed XRD figure %s (%s)",
            entry.get("figure_id") or entry.get("figure"),
            image_path.name,
        )
        return index, entry

    def _checkpoint() -> None:
        with checkpoint_lock:
            figures_now = checkpoint_figures(figures, slot_results)
            out = _assemble_payload(base_payload, figures_total, figures_now)
            out["enrichment_incomplete"] = True
            write_json_atomic(json_path, out)

    LOGGER.info(
        "Enriching %s figures with %d workers (profile=%s mode=%s overwrite=%s max_side=%s)",
        figures_total, worker_count, settings.profile, settings.mode, overwrite, max_side,
    )

    if figures_total and worker_count == 1:
        for idx, fig in enumerate(figures):
            i, result = _process_one(idx, fig)
            slot_results[i] = result
            _checkpoint()
    elif figures_total:
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = {pool.submit(_process_one, idx, fig): idx for idx, fig in enumerate(figures)}
            for fut in as_completed(futures):
                i, result = fut.result()
                slot_results[i] = result
                _checkpoint()

    # Deterministic output order matching the input figure list.
    kept_figures = [
        _strip_private(item) for item in slot_results if item is not None and not item.get("_omit")
    ]

    # Move gated non-XRD crops after API work (interrupt-safe).
    for gated in gated_paths:
        move_crop_to_non_xrd_figures(paper_dir, gated)

    out_payload = _assemble_payload(base_payload, figures_total, kept_figures)

    if do_paper:
        try:
            if analyze_paper_fn is None:
                from figure_analysis import analyzer as _analyzer

                paper_fn = _analyzer.analyze_paper
            else:
                paper_fn = analyze_paper_fn
            paper_result = paper_fn(
                out_payload,
                client=_ensure_client(),
                cache_key=f"figure_analysis/{paper_cache_prefix}/paper",
                metrics=stats,
            )
            out_payload["paper_analysis"] = paper_result.model_dump(mode="json")
            LOGGER.info("Added paper_analysis to %s", json_path.name)
        except Exception:
            LOGGER.exception(
                "Paper-level analysis failed for %s; preserving figure analyses",
                paper_dir.name,
            )

    write_json_atomic(json_path, out_payload)
    rename_figures_dir_to_xrd_figures(paper_dir)
    stats.write_json(paper_dir / "enrichment_metrics.json")
    stats.log_summary(LOGGER)
    LOGGER.info(
        "Enriched %s (figures_total=%d xrd_figures=%d resume_skip=%d "
        "gated_not_xrd=%d skipped_classify=%d analyzed_xrd=%d analyzed_not_xrd=%d "
        "missing=%d failed=%d paper_analysis=%s workers=%d)",
        json_path.name, figures_total, out_payload["xrd_figures"], stats.skipped_resume,
        stats.gated_not_xrd, stats.skipped_classify_caption, stats.analyzed_xrd,
        stats.analyzed_not_xrd, stats.missing, stats.failed, do_paper, worker_count,
    )
    return json_path
