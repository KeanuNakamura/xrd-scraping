"""End-to-end: mock vLLM server + real client + benchmark runner (simulated).

Exercises HTTP transport, classify gate, both analysis modes, streaming,
truncation escalation and scoring. Timing is simulated (time_scale tiny).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "legacy"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmarks import mock_server, run_benchmark  # noqa: E402
from benchmarks.synthetic import build_dataset  # noqa: E402


class BenchmarkHarnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.manifest = build_dataset(root / "ds")
        perf = mock_server.PerfModel(time_scale=0.0002, tick_s=0.001)
        cls.server, cls.engine = mock_server.serve(cls.manifest, port=0, perf=perf)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.tmp.cleanup()

    def _env(self):
        return patch.dict(os.environ, {
            "LLM_BACKEND": "qwen", "QWEN_BASE_URL": f"http://127.0.0.1:{self.port}/v1",
            "QWEN_MODEL": "mock", "QWEN_API_KEY": "EMPTY", "LLM_MAX_RETRIES": "2",
        })

    def test_baseline_vs_optimized_simulated(self) -> None:
        out = Path(self.tmp.name) / "out"
        with self._env():
            rc = run_benchmark.main([
                "--manifest", str(self.manifest), "--configs", "baseline,optimized",
                "--concurrency", "2", "--simulated", "--out", str(out), "--warm",
            ])
        self.assertEqual(rc, 0)
        runs = json.loads((out / "runs.json").read_text())
        by = {(r["config"], r["cache"]): r for r in runs["runs"]}
        base, opt = by[("baseline", "cold")], by[("optimized", "cold")]
        self.assertEqual(base["failed_figures"], 0)
        self.assertEqual(opt["failed_figures"], 0)
        # Compact output must be strictly smaller for the same oracle answers.
        self.assertLess(opt["analyze_completion_tokens"]["sum"],
                        base["analyze_completion_tokens"]["sum"])
        # Optimized skips classify for XRD captions → fewer requests.
        self.assertLess(opt["requests"]["classify"], base["requests"]["classify"])
        # Lossless expansion: same accuracy as baseline on the same oracle.
        self.assertEqual(opt["accuracy"]["peaks@0.5"]["tp"], base["accuracy"]["peaks@0.5"]["tp"])
        self.assertEqual(opt["accuracy"]["is_xrd_accuracy"], 1.0)
        # Warm pass is served from the content-addressed cache.
        self.assertEqual(by[("optimized", "warm")]["requests"]["analyze"], 0)
        self.assertIn("SIMULATED", (out / "summary.md").read_text())
        self.assertEqual(runs["agreement_vs_baseline"]["optimized"]["peak_f1_mean"], 1.0)

    def test_truncation_escalation_and_streaming(self) -> None:
        exp = run_benchmark.Experiment("tight", "optimized",
                                       {"max_tokens": 40, "max_tokens_ceiling": 80})
        with self._env():
            ctx = run_benchmark.RunContext(exp, 1, 0, "cold",
                                           Path(self.tmp.name) / "c_tight", 0.0002)
            res = run_benchmark.run_one(
                ctx, [c for c in run_benchmark.load_manifest(self.manifest)[1]
                      if c["case_id"] in {"syn_stacked_ncm", "syn_single_tio2"}],
                stream=True, trace_path=Path(self.tmp.name) / "trace.jsonl")
        rows = {r["case_id"]: r for r in res["rows"]}
        # 4-curve stacked figure cannot fit in 80 tokens → loud failure, no partial data.
        self.assertFalse(rows["syn_stacked_ncm"]["ok"])
        self.assertIn("truncated", rows["syn_stacked_ncm"]["error"])
        truncated = [c for c in res["calls"] if c["finish_reason"] == "length"]
        self.assertGreaterEqual(len(truncated), 2)
        self.assertTrue(all(c["ttft_s"] is not None for c in res["calls"]
                            if c["stage"] == "analyze" and c["ok"]))


if __name__ == "__main__":
    unittest.main()
