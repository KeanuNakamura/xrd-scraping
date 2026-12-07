"""Simulated OpenAI-compatible vLLM server (NO model; timing is a model).

Purpose: exercise the real client/orchestration code paths (HTTP, retries,
concurrency, caching, truncation, streaming, resume) and estimate how token
reductions and batching *would* translate into latency under an explicit,
documented performance model. Numbers produced with this server are
SIMULATED and must never be reported as measured inference performance.

Responses come from a ground-truth "oracle" (synthetic manifest) with
optional peak jitter, formatted the way a schema-following model would emit
them: baseline → pretty-printed JSON with every field (``indent=2``),
compact → minified c1 JSON. Requests are matched to cases via the caption
contained in the prompt.

Performance model (defaults calibrated to the reported DGX Spark run:
~4.3 tok/s single-stream decode for a dense 27B model):

* prefill: ``prefill_tps`` tokens/s shared across concurrently prefilling
  requests (compute bound);
* decode: per-sequence rate ``decode_tps / (1 + batch_alpha*(B-1))`` with B
  active decoding sequences (memory-bandwidth bound: batching is nearly free
  until compute saturates). ``batch_alpha`` is an ASSUMPTION to be replaced
  by the measured value from ``benchmarks/run_benchmark.py`` concurrency
  sweeps on real hardware;
* ``max_num_seqs`` concurrent sequences, the rest queue;
* ``time_scale`` multiplies every simulated second (0.01 → 100x faster);
  reported usage/timing fields are in simulated seconds.

Run::

    python -m benchmarks.mock_server --manifest benchmarks/datasets/synthetic/manifest.json \
        --port 8011 --time-scale 0.01
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import threading
import time
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from benchmarks.tokens import get_counter, qwen_image_tokens


@dataclass
class PerfModel:
    prefill_tps: float = 2500.0
    decode_tps: float = 4.3
    batch_alpha: float = 0.08
    max_num_seqs: int = 16
    time_scale: float = 0.01
    tick_s: float = 0.004  # real seconds per scheduler tick


@dataclass
class OracleModel:
    peak_jitter_deg: float = 0.15
    seed: int = 0
    classify_reason: str = "Plot of intensity versus 2θ with sharp diffraction peaks."


class Engine:
    """Tracks active sequences to apply the batching model."""

    def __init__(self, perf: PerfModel) -> None:
        self.perf = perf
        self.lock = threading.Lock()
        self.prefilling = 0
        self.decoding = 0
        self.slots = threading.Semaphore(perf.max_num_seqs)
        self.log: list[dict[str, Any]] = []

    def run(self, prompt_tokens: int, completion_tokens: int, on_token=None) -> dict[str, float]:
        p = self.perf
        t_arrive = time.time()
        self.slots.acquire()
        t_start = time.time()
        try:
            with self.lock:
                self.prefilling += 1
            remaining = float(prompt_tokens)
            while remaining > 0:
                time.sleep(p.tick_s)
                with self.lock:
                    share = p.prefill_tps / max(1, self.prefilling)
                remaining -= share * (p.tick_s / p.time_scale)
            with self.lock:
                self.prefilling -= 1
                self.decoding += 1
            t_first = time.time()
            produced = 0.0
            emitted = 0
            while produced < completion_tokens:
                time.sleep(p.tick_s)
                with self.lock:
                    b = self.decoding
                rate = p.decode_tps / (1.0 + p.batch_alpha * (b - 1))
                produced += rate * (p.tick_s / p.time_scale)
                if on_token is not None:
                    upto = min(completion_tokens, int(produced))
                    if upto > emitted:
                        on_token(emitted, upto)
                        emitted = upto
            with self.lock:
                self.decoding -= 1
            t_end = time.time()
        finally:
            self.slots.release()
        scale = p.time_scale
        timing = {
            "queue_s": (t_start - t_arrive) / scale,
            "prefill_s": (t_first - t_start) / scale,
            "decode_s": (t_end - t_first) / scale,
            "total_s": (t_end - t_arrive) / scale,
        }
        with self.lock:
            self.log.append({"prompt_tokens": prompt_tokens,
                             "completion_tokens": completion_tokens, **timing})
        return timing


class Oracle:
    def __init__(self, manifest: dict, model: OracleModel) -> None:
        self.cases = manifest.get("cases", [])
        self.model = model

    def find(self, text: str) -> Optional[dict]:
        for case in self.cases:
            if case["caption"] and case["caption"] in text:
                return case
        return None

    def classify(self, case: Optional[dict], compact: bool) -> dict:
        is_xrd = bool(case and case["ground_truth"]["is_xrd"])
        out: dict[str, Any] = {"is_xrd": is_xrd, "confidence": "high"}
        if not compact:
            out["reason"] = self.model.classify_reason if is_xrd else (
                "Not an X-ray diffraction pattern; different characterization modality.")
        return out

    def analysis_payload(self, case: Optional[dict]):
        from figure_analysis.schemas import FigureAnalysisPayload, XrdCurve

        if not case or not case["ground_truth"]["is_xrd"]:
            return FigureAnalysisPayload(is_xrd=False)
        gt = case["ground_truth"]
        rng = random.Random(f"{self.model.seed}:{case['case_id']}")
        curves = []
        for c in gt["curves"]:
            peaks = [round(p + rng.gauss(0, self.model.peak_jitter_deg), 1)
                     for p in c["peaks_significant"]]
            curves.append(XrdCurve(
                condition=c["label"], peak_positions=sorted(peaks), phases=c["phases"],
                peak_width="narrow", composition=c["composition"], space_group=c["space_group"],
            ))
        trends = ["Relative peak intensities change between curves."] if len(curves) > 1 else []
        return FigureAnalysisPayload(
            is_xrd=True, sample=gt.get("sample"), curves=curves, trends=trends,
            composition=gt.get("composition") or [], space_group=gt.get("space_group") or [],
            x_min=gt["x_range"][0], x_max=gt["x_range"][1],
        )

    def analysis_text(self, case: Optional[dict], compact: bool) -> str:
        from figure_analysis.compact import compress_payload

        payload = self.analysis_payload(case)
        if compact:
            return json.dumps(compress_payload(payload), separators=(",", ":"), ensure_ascii=False)
        return json.dumps(payload.model_dump(mode="json"), indent=2, ensure_ascii=False)


def _image_dims(data_url: str) -> tuple[int, int]:
    from PIL import Image

    raw = base64.b64decode(data_url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as im:
        return im.size


def make_handler(engine: Engine, oracle: Oracle):
    counter = get_counter()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # quiet
            return

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/").endswith("/models"):
                self._send_json(200, {"data": [{"id": "mock/oracle", "object": "model"}]})
            elif self.path.rstrip("/").endswith("/mock/config"):
                self._send_json(200, {"perf": asdict(engine.perf), "oracle": asdict(oracle.model),
                                      "tokenizer": counter.name, "simulated": True})
            elif self.path.rstrip("/").endswith("/mock/log"):
                with engine.lock:
                    self._send_json(200, {"requests": list(engine.log)})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self._send_json(404, {"error": "only /v1/chat/completions"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length) or b"{}")
            system, user_text, img_tokens = "", "", 0
            for msg in req.get("messages", []):
                content = msg.get("content")
                if isinstance(content, str):
                    if msg.get("role") == "system":
                        system += content
                    else:
                        user_text += content
                    continue
                for part in content or []:
                    if part.get("type") == "text":
                        user_text += part.get("text", "")
                    elif part.get("type") == "image_url":
                        w, h = _image_dims(part["image_url"]["url"])
                        img_tokens += qwen_image_tokens(w, h)
            is_classify = "classify scientific figure images" in system
            case = oracle.find(user_text)
            if is_classify:
                compact = '"is_xrd":true|false' in user_text
                text = json.dumps(oracle.classify(case, compact),
                                  separators=(",", ":") if compact else (", ", ": "))
            else:
                compact = "compact format" in system
                text = oracle.analysis_text(case, compact)
            prompt_tokens = counter(system) + counter(user_text) + img_tokens + 12
            completion_tokens = counter(text)
            finish = "stop"
            max_tokens = req.get("max_tokens")
            if max_tokens and completion_tokens > int(max_tokens):
                # Keep roughly the first max_tokens tokens (char-proportional).
                keep = int(len(text) * int(max_tokens) / completion_tokens)
                text, completion_tokens, finish = text[:keep], int(max_tokens), "length"

            if req.get("stream"):
                self._stream(req, text, prompt_tokens, completion_tokens, finish)
                return
            timing = engine.run(prompt_tokens, completion_tokens)
            self._send_json(200, {
                "id": "mock", "object": "chat.completion", "model": req.get("model"),
                "choices": [{"index": 0, "finish_reason": finish,
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                          "total_tokens": prompt_tokens + completion_tokens},
                "mock_timing": timing,
            })

        def _stream(self, req, text, prompt_tokens, completion_tokens, finish):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            lock = threading.Lock()

            def write(obj) -> None:
                data = f"data: {json.dumps(obj)}\n\n".encode()
                with lock:
                    self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

            def chunk(content=None, finish_reason=None):
                return {"id": "mock", "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": content} if content else {},
                                     "finish_reason": finish_reason}]}

            n = max(1, completion_tokens)

            def on_token(start: int, end: int) -> None:
                a, b = int(len(text) * start / n), int(len(text) * end / n)
                if b > a:
                    write(chunk(text[a:b]))

            engine.run(prompt_tokens, completion_tokens, on_token=on_token)
            write(chunk(finish_reason=finish))
            write({"id": "mock", "object": "chat.completion.chunk", "choices": [],
                   "usage": {"prompt_tokens": prompt_tokens,
                             "completion_tokens": completion_tokens}})
            final = b"data: [DONE]\n\n"
            self.wfile.write(f"{len(final):X}\r\n".encode() + final + b"\r\n0\r\n\r\n")
            self.wfile.flush()

    return Handler


def serve(manifest_path: Path, *, host: str = "127.0.0.1", port: int = 8011,
          perf: PerfModel | None = None, oracle_model: OracleModel | None = None):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    engine = Engine(perf or PerfModel())
    oracle = Oracle(manifest, oracle_model or OracleModel())
    server = ThreadingHTTPServer((host, port), make_handler(engine, oracle))
    server.daemon_threads = True
    return server, engine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path,
                        default=Path("benchmarks/datasets/synthetic/manifest.json"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    for name, default in asdict(PerfModel()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)
    parser.add_argument("--peak-jitter-deg", type=float, default=OracleModel.peak_jitter_deg)
    args = parser.parse_args(argv)
    perf = PerfModel(**{k: getattr(args, k) for k in asdict(PerfModel())})
    server, _ = serve(args.manifest, host=args.host, port=args.port, perf=perf,
                      oracle_model=OracleModel(peak_jitter_deg=args.peak_jitter_deg))
    print(f"SIMULATED vLLM on http://{args.host}:{args.port}/v1 (perf={asdict(perf)})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
