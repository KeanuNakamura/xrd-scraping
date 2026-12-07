"""benchmarks.make_real_manifest: results tree → manifest (+ human annotations)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "legacy"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmarks import make_real_manifest as mrm  # noqa: E402
from benchmarks import score  # noqa: E402
from benchmarks.run_benchmark import load_manifest  # noqa: E402


class RealManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        paper = self.root / "results" / "paperA"
        for sub, name in (("xrd_figures", "fig_1.png"), ("non_xrd_figures", "fig_2.png")):
            (paper / sub).mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (40, 30), "white").save(paper / sub / name)
        doc = {"title": "A", "figures": [
            {"figure": 1, "figure_path": "xrd_figures/fig_1.png", "caption": "XRD of X",
             "text": "ctx", "analysis": {"is_xrd": True, "curves": []}},
            {"figure": 2, "figure_path": "figures/fig_2.png", "caption": "SEM",
             "text": "", "analysis": {"is_xrd": False}},
            {"figure": 3, "figure_path": "xrd_figures/missing.png", "caption": "?"},
        ]}
        (paper / "paperA.figure_analysis.json").write_text(json.dumps(doc))

    def tearDown(self):
        self.tmp.cleanup()

    def test_collects_resolvable_figures_and_annotations_score(self):
        out = self.root / "ds" / "manifest.json"
        tmpl = self.root / "ds" / "annotations.json"
        self.assertEqual(mrm.main([str(self.root / "results"), "--out", str(out),
                                   "--copy-images", "--write-annotation-template",
                                   str(tmpl)]), 0)
        manifest = json.loads(out.read_text())
        ids = [c["case_id"] for c in manifest["cases"]]
        self.assertEqual(ids, ["paperA__fig_1", "paperA__fig_2"])
        self.assertEqual(manifest["ground_truth_kind"], "none")
        self.assertTrue((out.parent / "images" / "paperA__fig_1.png").is_file())

        ann = json.loads(tmpl.read_text())
        ann["annotations"]["paperA__fig_1"].update({
            "is_xrd": True, "curves": [{"label": "X", "peaks_significant": [30.0, 40.0]}]})
        tmpl.write_text(json.dumps(ann))
        mrm.main([str(self.root / "results"), "--out", str(out), "--copy-images",
                  "--annotations", str(tmpl)])
        manifest, cases = load_manifest(out)
        self.assertEqual(manifest["annotated_cases"], 1)
        self.assertEqual(manifest["ground_truth_kind"], "human_annotation")
        gt = next(c for c in cases if c["case_id"] == "paperA__fig_1")["ground_truth"]
        self.assertTrue(Path(cases[0]["image_path"]).is_file())
        pred = {"is_xrd": True, "curves": [{"label": "X", "peak_positions": [30.1, 39.8]}]}
        s = score.score_against_truth(pred, gt)
        self.assertTrue(s["is_xrd_correct"])
        self.assertEqual(s["curve_count_true"], 1)

    def test_xrd_only_filter(self):
        out = self.root / "m.json"
        mrm.main([str(self.root / "results"), "--out", str(out), "--xrd-only"])
        self.assertEqual([c["case_id"] for c in json.loads(out.read_text())["cases"]],
                         ["paperA__fig_1"])


class CompareResultsTests(unittest.TestCase):
    def _tree(self, root: Path, figs: list[dict], metrics: dict) -> Path:
        paper = root / "paperA"
        paper.mkdir(parents=True)
        (paper / "paperA.figure_analysis.json").write_text(json.dumps({"figures": figs}))
        (paper / "digitization_manifest.json").write_text(
            json.dumps({"enrichment_metrics": metrics}))
        return root

    def test_agreement_and_metrics(self):
        from benchmarks import compare_results

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            xrd = {"sample": "X", "curves": [{"condition": "A", "peak_positions": [30.0, 40.0]}],
                   "composition": [], "space_group": []}
            ref = self._tree(t / "ref", [
                {"figure": 1, "figure_path": "xrd_figures/f1.png", "is_xrd": True, "analysis": xrd},
                {"figure": 2, "figure_path": "non_xrd_figures/f2.png", "is_xrd": False,
                 "analysis": None},
            ], {"wall_seconds": 100, "analyze_api_calls": 1, "classify_api_calls": 2,
                "tokens": {"analyze": {"completion_tokens": 900}}})
            cand_xrd = json.loads(json.dumps(xrd))
            cand_xrd["curves"][0]["peak_positions"] = [30.1]
            cand = self._tree(t / "cand", [
                {"figure": 1, "figure_path": "xrd_figures/f1.png", "is_xrd": True,
                 "analysis": cand_xrd},
                {"figure": 2, "figure_path": "non_xrd_figures/f2.png", "is_xrd": True,
                 "analysis": xrd},
            ], {"wall_seconds": 40, "analyze_api_calls": 2, "classify_api_calls": 0,
                "tokens": {"analyze": {"completion_tokens": 300}}})
            out = compare_results.compare(ref, cand)["summary"]
        self.assertEqual(out["figures_compared"], 2)
        self.assertEqual(out["is_xrd_agreement"], 0.5)
        self.assertEqual(out["xrd_both"], 1)
        self.assertAlmostEqual(out["peak_f1_mean"], 2 / 3, places=3)
        self.assertEqual(out["reference_enrichment_metrics"]["wall_seconds"], 100)
        self.assertEqual(
            out["candidate_enrichment_metrics"]["tokens"]["analyze"]["completion_tokens"], 300)


if __name__ == "__main__":
    unittest.main()
