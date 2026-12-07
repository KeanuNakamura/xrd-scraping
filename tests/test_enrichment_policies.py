"""figure_analysis.enrichment: gate policy, checkpoints, resume fingerprints."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "legacy"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from figure_analysis.analysis_settings import AnalysisSettings  # noqa: E402
from figure_analysis.enrichment import checkpoint_figures, enrich_paper  # noqa: E402
from figure_analysis.schemas import FigureAnalysisResult, XrdCurve  # noqa: E402
from figure_triage import XrdClassifyResult  # noqa: E402


def _png(path: Path, shade: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (60, 40), (255, 255, 255))
    img.putpixel((10, 10), (shade, shade, shade))
    img.save(path)
    return path


def _paper(tmp: str, figures: list[tuple[str, str]]) -> Path:
    paper = Path(tmp) / "paper"
    entries = []
    for i, (fid, caption) in enumerate(figures, start=1):
        png = _png(paper / "figures" / f"{fid}.png", shade=i)
        entries.append({"figure": i, "figure_id": fid, "figure_path": str(png),
                        "caption": caption, "text": f"context {i}"})
    (paper / "paper.figure_analysis.json").write_text(
        json.dumps({"title": "t", "authors": [], "figures": entries}), encoding="utf-8"
    )
    return paper


class _Recorder:
    def __init__(self) -> None:
        self.classify: list[str] = []
        self.analyze: list[dict] = []
        self.lock = threading.Lock()

    def classify_fn(self, image_path, **kwargs):
        with self.lock:
            self.classify.append(Path(image_path).stem)
        return XrdClassifyResult(is_xrd="sem" not in Path(image_path).stem, confidence="high")

    def analyze_fn(self, image_path, **kwargs):
        with self.lock:
            self.analyze.append({"stem": Path(image_path).stem, **kwargs})
        return FigureAnalysisResult(is_xrd=True, curves=[XrdCurve(peak_positions=[25.3])])


class EnrichmentPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = {k: os.environ.pop(k, None) for k in (
            "XRD_ANALYSIS_PROFILE", "XRD_ENRICH_WORKERS", "LLM_BACKEND", "QWEN_BASE_URL")}

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            if v is not None:
                os.environ[k] = v

    def _run(self, paper: Path, rec: _Recorder, settings: AnalysisSettings, **kw):
        return enrich_paper(
            paper, classify_fn=rec.classify_fn, analyze_fn=rec.analyze_fn,
            client_factory=lambda name: object(), settings=settings, workers=1, **kw,
        )

    def test_baseline_classifies_every_crop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paper = _paper(tmp, [("fig_1", "XRD patterns of TiO2"), ("fig_sem", "SEM image")])
            rec = _Recorder()
            self._run(paper, rec, AnalysisSettings.resolve("baseline"), overwrite=True)
            self.assertEqual(sorted(rec.classify), ["fig_1", "fig_sem"])
            self.assertEqual([a["stem"] for a in rec.analyze], ["fig_1"])
            # Baseline does not pass a settings kwarg (old analyze signatures keep working).
            self.assertNotIn("settings", rec.analyze[0])

    def test_optimized_skips_classify_for_xrd_captions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paper = _paper(tmp, [
                ("fig_1", "XRD patterns of TiO2"),
                ("fig_sem", "SEM image of particles"),
                ("fig_3", "Results"),
            ])
            rec = _Recorder()
            settings = AnalysisSettings.resolve("optimized")
            self._run(paper, rec, settings, overwrite=True)
            self.assertEqual(sorted(rec.classify), ["fig_3", "fig_sem"])
            self.assertEqual(sorted(a["stem"] for a in rec.analyze), ["fig_1", "fig_3"])
            self.assertIs(rec.analyze[0]["settings"], settings)
            metrics = json.loads((paper / "enrichment_metrics.json").read_text())
            self.assertEqual(metrics["skipped_classify_caption"], 1)
            self.assertEqual(metrics["analysis_profile"], "optimized")

    def test_resume_fingerprint_is_mode_aware(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paper = _paper(tmp, [("fig_1", "XRD of TiO2")])
            rec = _Recorder()
            self._run(paper, rec, AnalysisSettings.resolve("optimized"), overwrite=True)
            self.assertEqual(len(rec.analyze), 1)
            # Same mode → resume skip.
            self._run(paper, rec, AnalysisSettings.resolve("optimized"))
            self.assertEqual(len(rec.analyze), 1)
            # Switching to baseline must not reuse compact-mode results.
            self._run(paper, rec, AnalysisSettings.resolve("baseline"))
            self.assertEqual(len(rec.analyze), 2)

    def test_failed_analysis_is_kept_for_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paper = _paper(tmp, [("fig_1", "XRD of TiO2")])
            rec = _Recorder()

            def boom(image_path, **kwargs):
                raise RuntimeError("server down")

            enrich_paper(paper, classify_fn=rec.classify_fn, analyze_fn=boom,
                         client_factory=lambda n: object(), workers=1, overwrite=True,
                         settings=AnalysisSettings.resolve("baseline"))
            data = json.loads((paper / "paper.figure_analysis.json").read_text())
            entry = data["figures"][0]
            self.assertEqual(entry["association_status"], "analysis_failed")
            self.assertEqual(entry["caption"], "XRD of TiO2")
            self.assertTrue((paper / "xrd_figures" / "fig_1.png").is_file())


class CheckpointTests(unittest.TestCase):
    def test_pending_inputs_keep_their_context(self) -> None:
        inputs = [
            {"figure_id": "a", "caption": "A", "_x": 1},
            {"figure_id": "b", "caption": "B"},
            {"figure_id": "c", "caption": "C"},
        ]
        slots = [{"figure_id": "a", "is_xrd": True, "_tmp": 1}, None, {"_omit": True}]
        kept = checkpoint_figures(inputs, slots)
        self.assertEqual(kept, [{"figure_id": "a", "is_xrd": True},
                                {"figure_id": "b", "caption": "B"}])

    def test_interrupted_run_resumes_with_captions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paper = _paper(tmp, [("fig_1", "XRD of A"), ("fig_2", "XRD of B")])
            rec = _Recorder()
            calls = {"n": 0}

            def crash_on_second(image_path, **kwargs):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise KeyboardInterrupt  # simulated kill mid-run
                return rec.analyze_fn(image_path, **kwargs)

            with self.assertRaises(KeyboardInterrupt):
                enrich_paper(paper, classify_fn=rec.classify_fn, analyze_fn=crash_on_second,
                             client_factory=lambda n: object(), workers=1, overwrite=True,
                             settings=AnalysisSettings.resolve("baseline"))
            data = json.loads((paper / "paper.figure_analysis.json").read_text())
            self.assertTrue(data["enrichment_incomplete"])
            by_id = {f["figure_id"]: f for f in data["figures"]}
            self.assertIn("analysis", by_id["fig_1"])
            self.assertEqual(by_id["fig_2"]["caption"], "XRD of B")  # not lost

            enrich_paper(paper, classify_fn=rec.classify_fn, analyze_fn=rec.analyze_fn,
                         client_factory=lambda n: object(), workers=1,
                         settings=AnalysisSettings.resolve("baseline"))
            resumed = [a for a in rec.analyze if a["stem"] == "fig_2"]
            self.assertEqual(resumed[-1]["caption"], "XRD of B")
            self.assertEqual(len([a for a in rec.analyze if a["stem"] == "fig_1"]), 1)
            final = json.loads((paper / "paper.figure_analysis.json").read_text())
            self.assertNotIn("enrichment_incomplete", final)
            self.assertEqual(final["xrd_figures"], 2)


if __name__ == "__main__":
    unittest.main()


class CompactClassifyTests(unittest.TestCase):
    def setUp(self) -> None:
        from figure_analysis.llm_backend import reset_concurrency_semaphore_for_tests

        self._saved = {k: os.environ.pop(k, None) for k in (
            "LLM_BACKEND", "QWEN_BASE_URL", "QWEN_API_KEY", "XRD_ANALYSIS_PROFILE")}
        os.environ.update({"LLM_BACKEND": "qwen", "QWEN_BASE_URL": "http://127.0.0.1:9/v1"})
        reset_concurrency_semaphore_for_tests()

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _call(self, **kw):
        import numpy as np
        from figure_triage import call_openai_xrd_classify

        captured: dict = {}

        class _Resp:
            status_code = 200
            headers: dict = {}

            def raise_for_status(self):
                return None

            def json(self):
                return {"choices": [{"message": {"content": '{"is_xrd":true,"confidence":"low"}'},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 300, "completion_tokens": 12}}

        def fake_post(url, headers=None, json=None, timeout=None):
            captured["json"] = json
            return _Resp()

        from figure_analysis.metrics import PipelineMetrics

        metrics = PipelineMetrics()
        result = call_openai_xrd_classify(np.zeros((20, 20, 3), dtype=np.uint8),
                                          http_post=fake_post, use_cache=False,
                                          metrics=metrics, **kw)
        return result, captured["json"], metrics

    def test_compact_classify_bounds_generation(self) -> None:
        result, body, metrics = self._call(compact=True)
        self.assertTrue(result.is_xrd)
        self.assertEqual(result.confidence, "low")
        self.assertEqual(body["max_tokens"], 32)
        self.assertNotIn('"reason"', body["messages"][1]["content"][0]["text"])
        self.assertEqual(metrics.tokens["classify"], {"prompt": 300, "completion": 12})

    def test_default_classify_unchanged(self) -> None:
        _, body, _ = self._call()
        self.assertNotIn("max_tokens", body)
        self.assertIn('"reason"', body["messages"][1]["content"][0]["text"])

    def test_profile_enables_compact_classify(self) -> None:
        os.environ["XRD_ANALYSIS_PROFILE"] = "optimized"
        _, body, _ = self._call()
        self.assertEqual(body["max_tokens"], 32)
