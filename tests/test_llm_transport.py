"""Shared transport helpers, settings resolution and the structured client."""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from figure_analysis import llm_transport as lt  # noqa: E402
from figure_analysis.analysis_settings import AnalysisSettings  # noqa: E402
from figure_analysis.config import Config  # noqa: E402
from figure_analysis.llm_backend import reset_concurrency_semaphore_for_tests  # noqa: E402
from figure_analysis.openai_client import (  # noqa: E402
    OpenAIClientError,
    OpenAIVisionClient,
    RequestOptions,
)

_LLM_ENV = [
    "LLM_BACKEND", "QWEN_BASE_URL", "QWEN_MODEL", "QWEN_API_KEY", "OPENAI_API_KEY",
    "OPENAI_BASE_URL", "LLM_MAX_RETRIES", "LLM_MAX_CONCURRENCY", "XRD_ANALYSIS_PROFILE",
    "XRD_ANALYSIS_MODE", "XRD_ANALYSIS_MAX_TOKENS", "XRD_RESPONSE_FORMAT", "XRD_LLM_TRACE",
]


class _Tiny(BaseModel):
    is_xrd: bool = False
    reason: str = ""


def _png(path: Path, size=(40, 30), color=(255, 255, 255)) -> Path:
    Image.new("RGB", size, color=color).save(path)
    return path


class TransportHelperTests(unittest.TestCase):
    def test_parse_json_variants(self) -> None:
        self.assertEqual(lt.parse_json_object('{"a":1}'), {"a": 1})
        self.assertEqual(lt.parse_json_object('```json\n{"a":1}\n```'), {"a": 1})
        self.assertEqual(lt.parse_json_object('<think>hmm {}</think>\n{"a":2}'), {"a": 2})
        self.assertEqual(lt.parse_json_object('Sure! {"a":3} done'), {"a": 3})
        with self.assertRaises(ValueError):
            lt.parse_json_object("[1,2]")
        with self.assertRaises(ValueError):
            lt.parse_json_object("no json here")

    def test_prepare_image_matches_legacy_encoder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(0)
            arr = rng.integers(0, 255, size=(300, 500, 3), dtype=np.uint8)
            path = Path(tmp) / "a.png"
            Image.fromarray(arr).save(path)
            # Legacy algorithm: RGB → LANCZOS downscale to max_side → PNG.
            with Image.open(path) as im:
                legacy_arr = np.asarray(im.convert("RGB"))
            scale = 256 / 500
            legacy = Image.fromarray(legacy_arr).resize(
                (int(500 * scale), int(300 * scale)), Image.Resampling.LANCZOS
            )
            buf = io.BytesIO()
            legacy.save(buf, format="PNG")
            prepared = lt.prepare_image(path, max_side=256)
            self.assertEqual(prepared.png_bytes, buf.getvalue())
            self.assertEqual(base64.b64decode(prepared.b64), buf.getvalue())
            self.assertEqual((prepared.width, prepared.height), (256, 153))

    def test_prepare_image_is_memoised_per_file_version(self) -> None:
        lt.IMAGE_CACHE.clear()
        with tempfile.TemporaryDirectory() as tmp:
            path = _png(Path(tmp) / "b.png")
            first = lt.prepare_image(path)
            second = lt.prepare_image(path)
            self.assertIs(first, second)
            self.assertEqual(lt.IMAGE_CACHE.hits, 1)
            # A different option set is a different entry.
            self.assertIsNot(lt.prepare_image(path, max_side=10), first)

    def test_trim_uniform_border(self) -> None:
        arr = np.full((100, 200, 3), 255, dtype=np.uint8)
        arr[40:60, 50:150] = 0
        trimmed = lt.trim_uniform_border(arr, pad=2)
        self.assertEqual(trimmed.shape[:2], (24, 104))
        blank = np.full((10, 10, 3), 255, dtype=np.uint8)
        self.assertIs(lt.trim_uniform_border(blank), blank)
        # Faint (but non-white) content is preserved.
        arr2 = np.full((100, 100, 3), 255, dtype=np.uint8)
        arr2[10, 10] = (230, 230, 230)
        arr2[90, 90] = 0
        self.assertEqual(lt.trim_uniform_border(arr2, pad=0).shape[:2], (81, 81))

    def test_error_classification(self) -> None:
        self.assertTrue(lt.is_transient_error(TimeoutError()))
        self.assertTrue(lt.is_transient_error(SimpleNamespace(status_code=503)))  # type: ignore
        timeout_cls = type("APITimeoutError", (Exception,), {})
        self.assertTrue(lt.is_transient_error(timeout_cls()))
        bad = Exception("bad request")
        bad.status_code = 400  # type: ignore[attr-defined]
        self.assertFalse(lt.is_transient_error(bad))
        self.assertTrue(lt.is_rate_limit_error(Exception("Rate limit reached")))
        self.assertEqual(lt.retry_wait_seconds(1), 2.0)
        self.assertEqual(lt.retry_wait_seconds(10), 30.0)
        self.assertEqual(lt.retry_wait_seconds(0, retry_after=120), 60.0)

    def test_usage_tokens(self) -> None:
        self.assertEqual(lt.usage_tokens({"prompt_tokens": 5, "completion_tokens": 7}), (5, 7))
        self.assertEqual(
            lt.usage_tokens(SimpleNamespace(input_tokens=3, output_tokens=4)), (3, 4)
        )
        self.assertEqual(lt.usage_tokens(None), (None, None))

    def test_trace_jsonl_and_totals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            trace = lt.CallTrace(path)
            trace.context = {"run": "x"}
            trace.add(lt.CallRecord(stage="analyze", prompt_tokens=10, completion_tokens=100,
                                    latency_s=10.0, ttft_s=1.0))
            trace.add(lt.CallRecord(stage="analyze", ok=False, finish_reason="length"))
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["tags"], {"run": "x"})
            self.assertAlmostEqual(rows[0]["decode_tokens_per_s"], 11.0)
            totals = trace.totals()["analyze"]
            self.assertEqual(totals["requests"], 2)
            self.assertEqual(totals["failed"], 1)
            self.assertEqual(totals["truncated"], 1)
            self.assertEqual(totals["completion_tokens"], 100)

    def test_stable_hash_sensitivity(self) -> None:
        self.assertEqual(lt.stable_hash("a", {"b": 1}), lt.stable_hash("a", {"b": 1}))
        self.assertNotEqual(lt.stable_hash("a", {"b": 1}), lt.stable_hash("a", {"b": 2}))


class SettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = {k: os.environ.pop(k, None) for k in _LLM_ENV}

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_default_is_baseline(self) -> None:
        s = AnalysisSettings.resolve()
        self.assertEqual((s.profile, s.mode, s.max_tokens), ("baseline", "baseline", None))
        self.assertFalse(s.skip_classify_on_xrd_caption)

    def test_env_overrides_profile(self) -> None:
        os.environ["XRD_ANALYSIS_PROFILE"] = "optimized"
        os.environ["XRD_ANALYSIS_MAX_TOKENS"] = "777"
        os.environ["XRD_RESPONSE_FORMAT"] = "json_schema"
        s = AnalysisSettings.resolve()
        self.assertEqual(s.mode, "compact")
        self.assertEqual(s.max_tokens, 777)
        self.assertEqual(s.response_format, "json_schema")
        # Explicit overrides beat the environment.
        self.assertEqual(AnalysisSettings.resolve(max_tokens=99).max_tokens, 99)

    def test_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            AnalysisSettings.resolve("turbo")
        os.environ["XRD_ANALYSIS_MODE"] = "weird"
        with self.assertRaises(ValueError):
            AnalysisSettings.resolve()

    def test_prompt_version_differs_by_mode(self) -> None:
        self.assertNotEqual(
            AnalysisSettings.resolve("baseline").analysis_prompt_version,
            AnalysisSettings.resolve("optimized").analysis_prompt_version,
        )


def _chat_response(content: str, finish: str = "stop", usage=(100, 20)):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]),
    )


class StructuredClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = {k: os.environ.pop(k, None) for k in _LLM_ENV}
        os.environ.update({
            "LLM_BACKEND": "qwen", "QWEN_BASE_URL": "http://127.0.0.1:9/v1",
            "QWEN_MODEL": "Qwen/Test", "LLM_MAX_RETRIES": "3",
        })
        reset_concurrency_semaphore_for_tests()
        self.tmp = tempfile.TemporaryDirectory()
        self.png = _png(Path(self.tmp.name) / "f.png")
        self.trace = lt.CallTrace()
        lt.set_trace(self.trace)
        self.sleep = patch("figure_analysis.openai_client.time.sleep").start()

    def tearDown(self) -> None:
        patch.stopall()
        lt.set_trace(None)
        self.tmp.cleanup()
        reset_concurrency_semaphore_for_tests()
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _client(self, use_cache: bool = False) -> tuple[OpenAIVisionClient, MagicMock]:
        cfg = Config.from_env(use_cache=use_cache, cache_dir=Path(self.tmp.name) / "cache")
        client = OpenAIVisionClient(cfg)
        sdk = MagicMock()
        patch.object(client, "_get_client", return_value=sdk).start()
        return client, sdk

    def _call(self, client, *, prompt="p json", options=None, images=None):
        return client.analyze_structured(
            prompt=prompt, schema_model=_Tiny, images=images or [self.png],
            cache_key="t/fig", cache_name="x.json", system="sys", options=options,
        )

    def test_baseline_request_shape_unchanged(self) -> None:
        client, sdk = self._client()
        sdk.chat.completions.create.return_value = _chat_response('{"is_xrd": true}')
        self._call(client)
        kwargs = sdk.chat.completions.create.call_args.kwargs
        self.assertNotIn("max_tokens", kwargs)
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertIn("The JSON must match this schema", kwargs["messages"][0]["content"])
        self.assertEqual(client.prompt_tokens, 100)
        self.assertEqual(client.completion_tokens, 20)
        rec = self.trace.records[-1]
        self.assertEqual((rec.stage, rec.finish_reason, rec.ok), ("analyze", "stop", True))

    def test_compact_options_drop_schema_and_bound_tokens(self) -> None:
        client, sdk = self._client()
        sdk.chat.completions.create.return_value = _chat_response('{"is_xrd": false}')
        opts = RequestOptions(max_tokens=64, embed_schema_in_prompt=False,
                              response_format="json_schema", json_schema={"type": "object"})
        self._call(client, options=opts)
        kwargs = sdk.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["max_tokens"], 64)
        self.assertEqual(kwargs["messages"][0]["content"], "sys")
        self.assertEqual(kwargs["response_format"]["type"], "json_schema")
        self.assertEqual(kwargs["response_format"]["json_schema"]["schema"], {"type": "object"})

    def test_truncation_escalates_once_then_succeeds(self) -> None:
        client, sdk = self._client()
        sdk.chat.completions.create.side_effect = [
            _chat_response('{"is_xrd": tr', finish="length"),
            _chat_response('{"is_xrd": true}'),
        ]
        out = self._call(client, options=RequestOptions(max_tokens=100, max_tokens_ceiling=400))
        self.assertTrue(out.is_xrd)
        calls = sdk.chat.completions.create.call_args_list
        self.assertEqual([c.kwargs["max_tokens"] for c in calls], [100, 200])
        self.assertEqual(client.truncations, 1)

    def test_truncation_without_headroom_fails_loudly(self) -> None:
        client, sdk = self._client()
        sdk.chat.completions.create.return_value = _chat_response('{"is', finish="length")
        with self.assertRaises(OpenAIClientError):
            self._call(client, options=RequestOptions(max_tokens=100, max_tokens_ceiling=150))
        self.assertEqual(sdk.chat.completions.create.call_count, 2)  # 100 then 150
        with self.assertRaises(OpenAIClientError):
            self._call(client, options=RequestOptions(max_tokens=100))

    def test_transient_error_retries_same_request(self) -> None:
        client, sdk = self._client()
        timeout_cls = type("APITimeoutError", (Exception,), {})
        sdk.chat.completions.create.side_effect = [
            timeout_cls("timed out"), _chat_response('{"is_xrd": true}'),
        ]
        self.assertTrue(self._call(client).is_xrd)
        calls = sdk.chat.completions.create.call_args_list
        # Second call is a retry with the same response_format, not a fallback.
        self.assertEqual(calls[1].kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(self.sleep.call_count, 1)

    def test_bad_request_falls_back_without_response_format(self) -> None:
        client, sdk = self._client()
        bad = Exception("response_format unsupported")
        bad.status_code = 400  # type: ignore[attr-defined]
        sdk.chat.completions.create.side_effect = [bad, _chat_response('{"is_xrd": true}')]
        self.assertTrue(self._call(client).is_xrd)
        self.assertNotIn(
            "response_format", sdk.chat.completions.create.call_args_list[1].kwargs
        )

    def test_retries_are_bounded(self) -> None:
        client, sdk = self._client()
        sdk.chat.completions.create.return_value = _chat_response("not json")
        with self.assertRaises(OpenAIClientError):
            self._call(client)
        self.assertEqual(sdk.chat.completions.create.call_count, 3)

    def test_content_addressed_cache(self) -> None:
        client, sdk = self._client(use_cache=True)
        sdk.chat.completions.create.return_value = _chat_response('{"is_xrd": true}')
        self._call(client)
        self._call(client)
        self.assertEqual(sdk.chat.completions.create.call_count, 1)
        self.assertEqual(client.cache_hits, 1)
        self._call(client, prompt="different prompt json")
        self.assertEqual(sdk.chat.completions.create.call_count, 2)
        # Same cache_key/name but a different image → miss (no stale reuse).
        other = _png(Path(self.tmp.name) / "g.png", color=(0, 0, 0))
        self._call(client, images=[other])
        self.assertEqual(sdk.chat.completions.create.call_count, 3)
        self._call(client, options=RequestOptions(max_tokens=50))
        self.assertEqual(sdk.chat.completions.create.call_count, 4)

    def test_invalid_payload_is_not_cached(self) -> None:
        client, sdk = self._client(use_cache=True)
        sdk.chat.completions.create.side_effect = [
            _chat_response('{"is_xrd": "maybe?"}'),
            _chat_response('{"is_xrd": true}'),
        ]
        self.assertTrue(self._call(client).is_xrd)
        self.assertEqual(client.repairs, 1)
        cached = list((Path(self.tmp.name) / "cache").rglob("*x.json"))
        self.assertEqual(len(cached), 1)
        self.assertTrue(json.loads(cached[0].read_text())["is_xrd"])

    def test_streaming_records_ttft(self) -> None:
        client, sdk = self._client()

        def chunk(text=None, finish=None, usage=None):
            choices = [] if text is None and finish is None else [
                SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=finish)
            ]
            return SimpleNamespace(choices=choices, usage=usage)

        sdk.chat.completions.create.return_value = iter([
            chunk('{"is_xrd":'), chunk(" true}", finish="stop"),
            chunk(usage=SimpleNamespace(prompt_tokens=9, completion_tokens=4)),
        ])
        self.assertTrue(self._call(client, options=RequestOptions(stream=True)).is_xrd)
        kwargs = sdk.chat.completions.create.call_args.kwargs
        self.assertTrue(kwargs["stream"])
        rec = self.trace.records[-1]
        self.assertIsNotNone(rec.ttft_s)
        self.assertEqual(rec.completion_tokens, 4)

    def test_responses_incomplete_is_truncation(self) -> None:
        os.environ["LLM_BACKEND"] = "openai"
        os.environ["OPENAI_API_KEY"] = "sk-test"
        client, sdk = self._client()
        self.assertFalse(client._uses_chat_completions())
        sdk.responses.create.return_value = SimpleNamespace(
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            usage=SimpleNamespace(input_tokens=5, output_tokens=10),
            output_text='{"is_',
        )
        with self.assertRaises(OpenAIClientError):
            self._call(client, options=RequestOptions(max_tokens=10))
        self.assertEqual(sdk.responses.create.call_args.kwargs["max_output_tokens"], 10)


if __name__ == "__main__":
    unittest.main()
