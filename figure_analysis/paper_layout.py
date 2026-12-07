"""On-disk layout of one processed paper (``<output_root>/<pdf_stem>/``).

``parse_pdf`` writes flat crops into ``figures/`` plus
``<stem>.figure_analysis.json``; enrichment moves non-XRD crops into
``non_xrd_figures/`` and renames ``figures/`` -> ``xrd_figures/``. These
helpers resolve, filter and move crops and keep ``figure_path`` values in
sync. They are pure filesystem logic (no network, no model calls).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

# parse_pdf extracts flat crops into ``figures/``; enrichment renames that
# folder to ``xrd_figures/`` and moves non-XRD crops into ``non_xrd_figures/``.
EXTRACTED_FIGURES_DIR = "figures"
XRD_FIGURES_DIR = "xrd_figures"
NON_XRD_FIGURES_DIR = "non_xrd_figures"


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON via a temp file + rename so readers never see a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique temp name: concurrent writers never share a partial file.
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def figure_entries_from_analysis_payload(payload: Any) -> list[dict[str, Any]]:
    """
    Extract figure entries from figure_analysis.json payload.

    Supports legacy list format and the wrapped document format::

        {"title": ..., "doi": ..., "authors": [...], "figures": [...]}
    """
    if isinstance(payload, list):
        return [entry for entry in payload if isinstance(entry, dict)]
    if isinstance(payload, dict):
        figures = payload.get("figures")
        if isinstance(figures, list):
            return [entry for entry in figures if isinstance(entry, dict)]
    return []


def primary_figure_number_from_stem(stem: str) -> int | None:
    """
    Extract the primary figure number from an extraction stem/id.

    Handles ``fig_1``, ``figure_3``, ``fig_1_2``, ``fig_7_2``, ``ed_fig_3``,
    and ``supp_fig_2`` by taking the first numeric component after an optional
    kind prefix — never the trailing extraction/collision suffix alone.
    """
    raw = str(stem or "").strip()
    if not raw:
        return None
    # Allow accidental filenames with extension.
    if "." in raw and not raw.startswith("."):
        raw = Path(raw).stem
    match = re.match(
        r"^(?:(?:ed|supp)[_-]?)?fig(?:ure)?[_-]?(\d+)(?:[_-].*)?$",
        raw,
        flags=re.IGNORECASE,
    )
    if match:
        return int(match.group(1))
    match = re.match(r"^(\d+)(?:[_-].*)?$", raw)
    if match:
        return int(match.group(1))
    return None


def paper_figures_dir(paper_dir: Path) -> Path:
    """Prefer ``xrd_figures/`` (post-enrichment), else ``figures/`` (fresh extract)."""
    xrd_dir = paper_dir / XRD_FIGURES_DIR
    if xrd_dir.is_dir():
        return xrd_dir
    return paper_dir / EXTRACTED_FIGURES_DIR


def move_crop_to_non_xrd_figures(paper_dir: Path, image_path: Path) -> Path | None:
    """
    Move a non-XRD crop into ``non_xrd_figures/<name>.png``.

    Also removes an empty staged parent directory when the crop lived under
    ``figures/<id>/<id>.png`` (or ``xrd_figures/...``).
    """
    if not image_path.is_file():
        return None
    dest_dir = paper_dir / NON_XRD_FIGURES_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / image_path.name
    try:
        if image_path.resolve() != dest.resolve():
            if dest.exists():
                dest.unlink()
            shutil.move(str(image_path), str(dest))
        parent = image_path.parent
        figures_roots = {
            (paper_dir / EXTRACTED_FIGURES_DIR).resolve(),
            (paper_dir / XRD_FIGURES_DIR).resolve(),
        }
        if (
            parent.resolve() not in figures_roots
            and parent.is_dir()
            and not any(parent.iterdir())
        ):
            parent.rmdir()
        return dest
    except OSError as exc:
        LOGGER.warning("Failed to move non-XRD crop %s: %s", image_path, exc)
        return None


def rename_figures_dir_to_xrd_figures(paper_dir: Path) -> Path | None:
    """
    Rename ``figures/`` → ``xrd_figures/`` and rewrite ``figure_path`` values.

    No-op when ``figures/`` is already gone (e.g. enrichment re-run).
    """
    paper_dir = paper_dir.resolve()
    extracted = paper_dir / EXTRACTED_FIGURES_DIR
    xrd_dir = paper_dir / XRD_FIGURES_DIR
    if not extracted.is_dir():
        return xrd_dir if xrd_dir.is_dir() else None
    if xrd_dir.exists():
        LOGGER.warning(
            "Both %s/ and %s/ exist under %s; leaving %s/ in place",
            EXTRACTED_FIGURES_DIR,
            XRD_FIGURES_DIR,
            paper_dir.name,
            EXTRACTED_FIGURES_DIR,
        )
        return extracted
    extracted.rename(xrd_dir)
    LOGGER.info("Renamed %s/ → %s/ under %s", EXTRACTED_FIGURES_DIR, XRD_FIGURES_DIR, paper_dir.name)

    json_path = figure_analysis_json_path(paper_dir)
    if json_path is None:
        return xrd_dir
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return xrd_dir

    figures = figure_entries_from_analysis_payload(payload)
    if not figures:
        return xrd_dir

    old_prefix = str((paper_dir / EXTRACTED_FIGURES_DIR).resolve())
    new_prefix = str(xrd_dir.resolve())
    changed = False
    for entry in figures:
        raw = str(entry.get("figure_path") or "")
        if not raw:
            continue
        try:
            resolved = str(Path(raw).resolve())
        except OSError:
            resolved = raw
        if resolved.startswith(old_prefix):
            entry["figure_path"] = new_prefix + resolved[len(old_prefix) :]
            changed = True
        elif f"/{EXTRACTED_FIGURES_DIR}/" in raw.replace("\\", "/"):
            entry["figure_path"] = raw.replace(
                f"/{EXTRACTED_FIGURES_DIR}/", f"/{XRD_FIGURES_DIR}/"
            ).replace(
                f"\\{EXTRACTED_FIGURES_DIR}\\", f"\\{XRD_FIGURES_DIR}\\"
            )
            changed = True

    if not changed:
        return xrd_dir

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
    write_json_atomic(json_path, out_payload)
    return xrd_dir


def collect_figure_pngs(figures_dir: Path) -> list[Path]:
    """Sorted source PNGs directly under a flat figures directory."""
    if not figures_dir.is_dir():
        return []
    return sorted(
        p
        for p in figures_dir.glob("*.png")
        if p.is_file() and not p.stem.lower().endswith(("_clean", "_digitized"))
    )


def figure_analysis_json_path(paper_dir: Path) -> Path | None:
    """Prefer ``<paper_dir.name>.figure_analysis.json``, else first match."""
    preferred = paper_dir / f"{paper_dir.name}.figure_analysis.json"
    if preferred.is_file():
        return preferred
    candidates = sorted(paper_dir.glob("*.figure_analysis.json"))
    return candidates[0] if candidates else None


def resolve_figure_image_path(paper_dir: Path, figure_path: str | Path) -> Path | None:
    """Resolve a figure_analysis.json ``figure_path`` to an existing image file."""
    raw = str(figure_path or "").strip()
    if not raw:
        return None
    path = Path(raw)
    candidates: list[Path] = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.append(paper_dir / path)
        candidates.append(Path(path))
    # GROBID may store a basename or figures/<name>.png (or xrd_figures/).
    candidates.append(paper_dir / EXTRACTED_FIGURES_DIR / path.name)
    candidates.append(paper_dir / XRD_FIGURES_DIR / path.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _figure_number_from_stem(stem: str) -> int | None:
    """Primary figure number from stems like ``fig_1`` / ``fig_1_2`` / ``figure_3``."""
    return primary_figure_number_from_stem(stem)


def _stem_is_exact_figure(stem: str, figure_number: int) -> bool:
    """True when stem is exactly ``fig_N`` / ``ed_fig_N`` / ``supp_fig_N``."""
    return bool(
        re.match(
            rf"^(?:(?:ed|supp)[_-]?)?fig(?:ure)?_?{figure_number}$",
            stem.strip(),
            flags=re.IGNORECASE,
        )
    )


def find_figure_image_for_number(paper_dir: Path, figure_number: int) -> Path | None:
    """
    Locate a crop for ``figure_number``.

    Prefers exact ``fig_N.png`` over suffixed extracts like ``fig_N_2.png``.
    Returns None when multiple suffixed candidates match and none is exact,
    to avoid wrong caption/image associations.
    """
    figures_dir = paper_figures_dir(paper_dir)
    if not figures_dir.is_dir():
        return None

    # Prefer flat extract, then staged digitize layout.
    candidates = [
        figures_dir / f"fig_{figure_number}.png",
        figures_dir / f"figure_{figure_number}.png",
        figures_dir / f"fig_{figure_number}" / f"fig_{figure_number}.png",
        figures_dir / f"figure_{figure_number}" / f"figure_{figure_number}.png",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    exact: list[Path] = []
    partial: list[Path] = []
    for png in collect_figure_pngs(figures_dir):
        if _figure_number_from_stem(png.stem) != figure_number:
            continue
        if _stem_is_exact_figure(png.stem, figure_number):
            exact.append(png)
        else:
            partial.append(png)
    for child in sorted(figures_dir.iterdir()):
        if not child.is_dir():
            continue
        staged = child / f"{child.name}.png"
        if not staged.is_file():
            continue
        if _figure_number_from_stem(child.name) != figure_number:
            continue
        if _stem_is_exact_figure(child.name, figure_number):
            exact.append(staged)
        else:
            partial.append(staged)

    if exact:
        return exact[0].resolve()
    if len(partial) == 1:
        return partial[0].resolve()
    return None


def filter_figure_analysis_to_existing_images(
    paper_dir: Path,
    payload: list[Any],
) -> list[dict[str, Any]]:
    """
    Keep figure_analysis entries that have a real crop under ``figures/`` or
    ``xrd_figures/``.

    Association order:
      1. explicit ``figure_path`` / ``figure_id`` metadata
      2. unambiguous figure-number fallback (exact ``fig_N`` preferred)

    Text-only references with no image are dropped here; orphan crops on disk
    are recovered separately by ``recover_orphan_figure_images``.
    """
    kept: list[dict[str, Any]] = []
    dropped: list[int | str] = []
    claimed_paths: set[Path] = set()
    figures_dir = paper_figures_dir(paper_dir)

    for entry in payload:
        if not isinstance(entry, dict):
            continue

        figure_number: int | None
        try:
            figure_number = (
                int(entry["figure"]) if entry.get("figure") is not None else None
            )
        except (TypeError, ValueError):
            figure_number = None

        image_path = resolve_figure_image_path(paper_dir, entry.get("figure_path", ""))

        if image_path is None:
            figure_id = str(entry.get("figure_id") or "").strip()
            if figure_id:
                by_id = figures_dir / f"{figure_id}.png"
                if by_id.is_file():
                    image_path = by_id.resolve()
                else:
                    staged = figures_dir / figure_id / f"{figure_id}.png"
                    if staged.is_file():
                        image_path = staged.resolve()

        if image_path is None and figure_number is not None:
            # Only use number fallback when this path is not already claimed.
            candidate = find_figure_image_for_number(paper_dir, figure_number)
            if candidate is not None and candidate not in claimed_paths:
                image_path = candidate

        if image_path is None:
            dropped.append(entry.get("figure_id") or entry.get("figure") or "?")
            continue

        entry = dict(entry)
        entry["figure_path"] = str(image_path)
        if not entry.get("figure_id"):
            entry["figure_id"] = image_path.stem
        claimed_paths.add(image_path.resolve())
        kept.append(entry)

    if dropped:
        LOGGER.info(
            "Dropped %d figure_analysis entries with no image in figures/: %s",
            len(dropped),
            ", ".join(str(x) for x in dropped),
        )
    return kept


def recover_orphan_figure_images(
    paper_dir: Path,
    figures: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Attach on-disk crops that are missing from the figures JSON as unresolved entries.

    Ensures successfully extracted PNGs are never silently omitted from enrichment.
    """
    paper_dir = paper_dir.resolve()
    figures_dir = paper_figures_dir(paper_dir)
    if not figures_dir.is_dir():
        return figures

    claimed: set[Path] = set()
    for entry in figures:
        resolved = resolve_figure_image_path(paper_dir, entry.get("figure_path", ""))
        if resolved is not None:
            claimed.add(resolved.resolve())

    recovered: list[dict[str, Any]] = []
    for png in collect_figure_pngs(figures_dir):
        resolved = png.resolve()
        if resolved in claimed:
            continue
        figure_number = primary_figure_number_from_stem(png.stem)
        recovered.append(
            {
                "figure": figure_number,
                "figure_id": png.stem,
                "figure_path": str(resolved),
                "caption": "",
                "text": "",
                "association_status": "unresolved",
                "association_note": (
                    "Extracted image had no matching figure_analysis metadata; "
                    "recovered for XRD classification/analysis."
                ),
            }
        )
        claimed.add(resolved)
        LOGGER.info("Recovered orphan figure image %s", png.name)

    if recovered:
        LOGGER.info(
            "Recovered %d orphan figure image(s) under %s",
            len(recovered),
            figures_dir,
        )
    return list(figures) + recovered


def load_figure_analysis_payload(paper_dir: Path) -> dict[str, Any] | None:
    """Load ``*.figure_analysis.json`` as a dict, or None if missing/invalid."""
    json_path = figure_analysis_json_path(paper_dir)
    if json_path is None:
        return None
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None
