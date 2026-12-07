"""benchmarks.score: peak matching, curve association, agreement semantics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import score  # noqa: E402


def _truth(curves, is_xrd=True, **extra):
    return {"case_id": "c", "category": "t", "is_xrd": is_xrd, "curves": curves,
            "composition": extra.get("composition", []),
            "space_group": extra.get("space_group", []), "reference_sticks": []}


def _tc(label, sig, all_=None, **kw):
    return {"label": label, "peaks_significant": sig, "peaks_all": all_ or sig,
            "phases": kw.get("phases", []), "composition": kw.get("composition", []),
            "space_group": kw.get("space_group", []), "simulated": False}


class PeakMatchingTests(unittest.TestCase):
    def test_one_to_one_within_tolerance(self):
        pairs = score.match_peaks([30.0, 30.2, 45.0], [30.1, 44.0], tol=0.5)
        self.assertEqual(len(pairs), 1)  # 30.1 used once; 45.0 is 1.0° off

    def test_minor_true_peak_is_not_false_positive(self):
        # 50.0 is a real but minor peak (in peaks_all, not significant).
        c = score.peak_counts([30.0, 50.0], [30.0], [30.0, 50.0], 0.5)
        self.assertEqual((c["tp"], c["fp"], c["fn"]), (1, 0, 0))

    def test_missed_and_spurious(self):
        c = score.peak_counts([30.0, 70.0], [30.0, 40.0], [30.0, 40.0], 0.5)
        self.assertEqual((c["tp"], c["fp"], c["fn"]), (1, 1, 1))


class ScoreAgainstTruthTests(unittest.TestCase):
    def test_curves_associated_by_label_not_order(self):
        truth = _truth([_tc("A", [20.0, 30.0]), _tc("B", [40.0, 50.0])])
        pred = {"is_xrd": True, "curves": [
            {"condition": "B", "peak_positions": [40.0, 50.0]},
            {"condition": "A", "peak_positions": [20.0, 30.0]}]}
        s = score.score_against_truth(pred, truth)
        self.assertTrue(s["curve_count_correct"])
        p = s[f"peaks@{score.PRIMARY_TOLERANCE}"]
        self.assertEqual((p["tp"], p["fp"], p["fn"]), (4, 0, 0))

    def test_non_xrd_hallucination_flagged(self):
        s = score.score_against_truth({"is_xrd": True, "curves": []}, _truth([], is_xrd=False))
        self.assertFalse(s["is_xrd_correct"])
        self.assertTrue(s["hallucinated_xrd"])


class AgreementTests(unittest.TestCase):
    def test_gate_rejection_agrees_with_non_xrd_analysis(self):
        self.assertTrue(score.agreement(None, {"is_xrd": False})["is_xrd_agree"])
        self.assertTrue(score.agreement(None, None)["is_xrd_agree"])

    def test_is_xrd_disagreement_detected(self):
        a = score.agreement({"is_xrd": False}, {"is_xrd": True, "curves": []})
        self.assertFalse(a["is_xrd_agree"])
        b = score.agreement(None, {"is_xrd": True, "curves": [{"peak_positions": [30.0]}]})
        self.assertFalse(b["is_xrd_agree"])

    def test_identical_xrd_full_agreement(self):
        ref = {"is_xrd": True, "curves": [{"condition": "A", "peak_positions": [30.0, 40.0]}]}
        a = score.agreement(dict(ref), ref)
        self.assertTrue(a["is_xrd_agree"])
        self.assertEqual(a["peak_agreement"]["f1"], 1.0)


class TrialSelfAgreementTests(unittest.TestCase):
    def test_noise_floor_rows(self):
        from benchmarks.run_benchmark import trial_self_agreement

        a = {"curves": [{"condition": "A", "peak_positions": [30.0, 40.0]}]}
        b = {"curves": [{"condition": "A", "peak_positions": [30.0]}]}
        rows = [
            {"config": "x", "concurrency": 1, "trial": 0, "cache": "cold", "ok": True,
             "case_id": "c1", "analysis": a},
            {"config": "x", "concurrency": 1, "trial": 0, "cache": "cold", "ok": True,
             "case_id": "c2", "analysis": None},
            {"config": "x", "concurrency": 1, "trial": 1, "cache": "cold", "ok": True,
             "case_id": "c1", "analysis": b},
            {"config": "x", "concurrency": 1, "trial": 1, "cache": "cold", "ok": True,
             "case_id": "c2", "analysis": None},
            {"config": "x", "concurrency": 1, "trial": 1, "cache": "warm", "ok": True,
             "case_id": "c1", "analysis": a},
        ]
        out = trial_self_agreement(rows)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["figures"], 2)
        self.assertEqual(out[0]["is_xrd_agree"], 2)
        self.assertAlmostEqual(out[0]["peak_f1_mean"], 2 / 3, places=3)


if __name__ == "__main__":
    unittest.main()
