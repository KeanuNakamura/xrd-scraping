"""scrape_and_digitize CLI: --analysis-profile and --paper-workers."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "legacy"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import scrape_and_digitize as sad  # noqa: E402


def _summary(pdf_path: Path, output_root: Path, **_: object) -> dict:
    return {"output_directory": str(output_root / pdf_path.stem), "figures_total": 1,
            "digitize": False}


class ResolvePaperWorkersTests(unittest.TestCase):
    def test_default_is_sequential(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("XRD_PAPER_WORKERS", None)
            self.assertEqual(sad.resolve_paper_workers(None), 1)

    def test_env_and_cli(self):
        with mock.patch.dict(os.environ, {"XRD_PAPER_WORKERS": "3"}):
            self.assertEqual(sad.resolve_paper_workers(None), 3)
            self.assertEqual(sad.resolve_paper_workers(5), 5)
        with mock.patch.dict(os.environ, {"XRD_PAPER_WORKERS": "junk"}):
            self.assertEqual(sad.resolve_paper_workers(None), 1)
        self.assertEqual(sad.resolve_paper_workers(0), 1)


class MainConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.inp = self.root / "pdfs"
        self.inp.mkdir()
        for name in ("a", "b", "c", "d"):
            (self.inp / f"{name}.pdf").write_bytes(b"%PDF-1.4\n")
        self.out = self.root / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def test_parallel_papers_overlap_and_all_reported(self):
        active, peak, lock = [0], [0], threading.Lock()

        def slow(pdf_path, output_root, **kw):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.05)
            with lock:
                active[0] -= 1
            return _summary(pdf_path, output_root)

        with mock.patch.object(sad, "process_pdf", side_effect=slow) as proc:
            rc = sad.main([str(self.inp), str(self.out), "--paper-workers", "4"])
        self.assertEqual(rc, 0)
        self.assertEqual(proc.call_count, 4)
        self.assertGreater(peak[0], 1)

    def test_failure_in_one_paper_does_not_stop_others(self):
        def maybe_fail(pdf_path, output_root, **kw):
            if pdf_path.stem == "b":
                raise RuntimeError("boom")
            return _summary(pdf_path, output_root)

        with mock.patch.object(sad, "process_pdf", side_effect=maybe_fail) as proc:
            rc = sad.main([str(self.inp), str(self.out), "--paper-workers", "2"])
        self.assertEqual(rc, 2)
        self.assertEqual(proc.call_count, 4)

    def test_digitize_forces_sequential(self):
        active, peak, lock = [0], [0], threading.Lock()

        def slow(pdf_path, output_root, **kw):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.02)
            with lock:
                active[0] -= 1
            return {"output_directory": "x", "digitize": True, "digitized": 0,
                    "skipped": 0, "failed": 0}

        with mock.patch.object(sad, "process_pdf", side_effect=slow):
            sad.main([str(self.inp), str(self.out), "--paper-workers", "4", "--digitize"])
        self.assertEqual(peak[0], 1)

    def test_grobid_parsing_serialized_while_llm_overlaps(self):
        lock = threading.Lock()
        state = {"grobid": 0, "grobid_peak": 0, "llm": 0, "llm_peak": 0}

        def track(key):
            with lock:
                state[key] += 1
                state[key + "_peak"] = max(state[key + "_peak"], state[key])
            time.sleep(0.04)
            with lock:
                state[key] -= 1

        def fake_parse(**kw):
            track("grobid")

        two_llm = threading.Barrier(2)

        def fake_enrich(paper_dir, **kw):
            with lock:
                state["llm"] += 1
                state["llm_peak"] = max(state["llm_peak"], state["llm"])
            try:
                # Deterministic overlap: the first two papers' LLM stages
                # must be in flight together (GROBID is not holding them).
                two_llm.wait(timeout=5)
            except threading.BrokenBarrierError:
                pass
            with lock:
                state["llm"] -= 1
            return None

        with mock.patch.object(sad, "parse_pdf", side_effect=fake_parse), \
                mock.patch.object(sad, "enrich_figure_analysis_json", side_effect=fake_enrich):
            rc = sad.main([str(self.inp), str(self.out), "--paper-workers", "4"])
        self.assertEqual(rc, 0)
        self.assertEqual(state["grobid_peak"], 1)
        self.assertGreater(state["llm_peak"], 1)

    def test_analysis_profile_flag_sets_environment(self):
        seen = {}

        def capture(pdf_path, output_root, **kw):
            seen["profile"] = os.environ.get("XRD_ANALYSIS_PROFILE")
            return _summary(pdf_path, output_root)

        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.object(sad, "process_pdf", side_effect=capture):
            os.environ.pop("XRD_ANALYSIS_PROFILE", None)
            sad.main([str(self.inp / "a.pdf"), str(self.out), "--analysis-profile", "optimized"])
            self.assertEqual(seen["profile"], "optimized")
        self.assertNotEqual(os.environ.get("XRD_ANALYSIS_PROFILE"), "optimized")


if __name__ == "__main__":
    unittest.main()
