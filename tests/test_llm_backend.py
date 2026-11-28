"""Unit tests for configurable OpenAI / Qwen LLM backend (mocked HTTP)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pydantic import BaseModel

from figure_analysis.config import Config, resolve_analysis_model, resolve_triage_model
from figure_analysis.llm_backend import (
    DEFAULT_QWEN_MODEL,
    reset_concurrency_semaphore_for_tests,
    resolve_backend,
    resolve_chat_connection,
    resolve_endpoint,
)
from figure_analysis.openai_client import OpenAIClientError, OpenAIVisionClient
from figure_analysis.schemas import FigureAnalysisPayload, PaperAnalysis


class _TinySchema(BaseModel):
    is_xrd: bool = False
    reason: str = ""


def _clear_llm_env() -> None:
    for key in (
        "LLM_BACKEND",
        "QWEN_BASE_URL",
        "QWEN_MODEL",
        "QWEN_API_KEY",
        "QWEN_TRIAGE_MODEL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "OPENAI_ANALYSIS_MODEL",
        "OPENAI_TRIAGE_MODEL",
        "LLM_TIMEOUT",
        "LLM_MAX_RETRIES",
        "LLM_MAX_CONCURRENCY",
        "XRD_AGENT_API_KEY",
        "XRD_AGENT_BASE_URL",
        "XRD_AGENT_MODEL",
    ):
        os.environ.pop(key, None)


class BackendConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        _clear_llm_env()
        reset_concurrency_semaphore_for_tests()

    def tearDown(self) -> None:
        _clear_llm_env()
        reset_concurrency_semaphore_for_tests()

    def test_default_backend_is_openai(self) -> None:
        self.assertEqual(resolve_backend(), "openai")
        ep = resolve_endpoint()
        self.assertEqual(ep.api_style, "responses")
        self.assertEqual(ep.analysis_model, "gpt-4.1")
        self.assertEqual(ep.triage_model, "gpt-4.1-mini")

    def test_qwen_when_base_url_set(self) -> None:
        os.environ["QWEN_BASE_URL"] = "http://127.0.0.1:8000/v1"
        self.assertEqual(resolve_backend(), "qwen")
        ep = resolve_endpoint()
        self.assertEqual(ep.backend, "qwen")
        self.assertEqual(ep.api_style, "chat_completions")
        self.assertEqual(ep.base_url, "http://127.0.0.1:8000/v1")
        self.assertEqual(ep.api_key, "EMPTY")
        self.assertEqual(ep.analysis_model, DEFAULT_QWEN_MODEL)
        self.assertEqual(ep.triage_model, DEFAULT_QWEN_MODEL)
        self.assertEqual(ep.max_concurrency, 1)

    def test_explicit_openai_overrides_qwen_url(self) -> None:
        os.environ["LLM_BACKEND"] = "openai"
        os.environ["QWEN_BASE_URL"] = "http://127.0.0.1:8000/v1"
        os.environ["OPENAI_API_KEY"] = "sk-test"
        self.assertEqual(resolve_backend(), "openai")
        ep = resolve_endpoint()
        self.assertEqual(ep.backend, "openai")
        self.assertEqual(ep.api_key, "sk-test")

    def test_invalid_backend_raises(self) -> None:
        with self.assertRaises(ValueError):
            resolve_backend("claude")

    def test_resolve_models_prefer_qwen_env(self) -> None:
        os.environ["LLM_BACKEND"] = "qwen"
        os.environ["QWEN_BASE_URL"] = "http://127.0.0.1:8000/v1"
        os.environ["QWEN_MODEL"] = "Qwen/Qwen3.5-27B"
        self.assertEqual(resolve_analysis_model(None), "Qwen/Qwen3.5-27B")
        self.assertEqual(resolve_triage_model(None), "Qwen/Qwen3.5-27B")
        self.assertEqual(resolve_analysis_model("custom-model"), "custom-model")

    def test_config_from_env_qwen(self) -> None:
        os.environ["LLM_BACKEND"] = "qwen"
        os.environ["QWEN_BASE_URL"] = "http://127.0.0.1:8000/v1"
        cfg = Config.from_env()
        self.assertEqual(cfg.backend, "qwen")
        self.assertEqual(cfg.base_url, "http://127.0.0.1:8000/v1")
        self.assertEqual(cfg.api_style, "chat_completions")
        cfg.require_api_key()
        self.assertEqual(cfg.openai_api_key, "EMPTY")

    def test_config_openai_requires_key(self) -> None:
        os.environ["LLM_BACKEND"] = "openai"
        cfg = Config.from_env()
        with self.assertRaises(RuntimeError):
            cfg.require_api_key()

    def test_chat_connection_helper(self) -> None:
        os.environ["LLM_BACKEND"] = "qwen"
        os.environ["QWEN_BASE_URL"] = "http://10.0.0.2:8000/v1"
        os.environ["QWEN_API_KEY"] = "EMPTY"
        key, url, model = resolve_chat_connection(purpose="triage")
        self.assertEqual(key, "EMPTY")
        self.assertEqual(url, "http://10.0.0.2:8000/v1")
        self.assertEqual(model, DEFAULT_QWEN_MODEL)


class ChatCompletionsClientTests(unittest.TestCase):
    def setUp(self) -> None:
        _clear_llm_env()
        reset_concurrency_semaphore_for_tests()
        os.environ["LLM_BACKEND"] = "qwen"
        os.environ["QWEN_BASE_URL"] = "http://127.0.0.1:8000/v1"
        os.environ["QWEN_MODEL"] = "Qwen/Qwen3.5-27B"
        os.environ["QWEN_API_KEY"] = "EMPTY"

    def tearDown(self) -> None:
        _clear_llm_env()
        reset_concurrency_semaphore_for_tests()

    def test_analyze_structured_parses_chat_json(self) -> None:
        cfg = Config.from_env(use_cache=False, request_timeout_s=30.0)
        client = OpenAIVisionClient(cfg)

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps({"is_xrd": True, "reason": "2-theta peaks"})
                )
            )
        ]
        mock_response.usage = MagicMock(prompt_tokens=10, completion_tokens=5)

        mock_openai = MagicMock()
        mock_openai.chat.completions.create.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "fig.png"
            from PIL import Image as PILImage

            PILImage.new("RGB", (32, 32), color=(255, 255, 255)).save(png)

            with patch.object(client, "_get_client", return_value=mock_openai):
                result = client.analyze_structured(
                    prompt="Classify XRD. Respond with JSON.",
                    schema_model=_TinySchema,
                    images=[png],
                    cache_key="test/fig",
                    cache_name="unit.json",
                    system="Return JSON only.",
                )

        self.assertTrue(result.is_xrd)
        self.assertIn("2-theta", result.reason)
        kwargs = mock_openai.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "Qwen/Qwen3.5-27B")
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertIn("image_url", kwargs["messages"][1]["content"][1]["type"])
        self.assertEqual(
            kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"],
            False,
        )

    def test_malformed_json_raises(self) -> None:
        cfg = Config.from_env(use_cache=False)
        client = OpenAIVisionClient(cfg)
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="not-json"))]
        mock_openai = MagicMock()
        mock_openai.chat.completions.create.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_openai):
            with self.assertRaises(OpenAIClientError):
                client._call_chat_completions(
                    prompt="x",
                    schema_model=_TinySchema,
                    images=[],
                    system="sys",
                )

    def test_markdown_fenced_json_is_parsed(self) -> None:
        cfg = Config.from_env(use_cache=False)
        client = OpenAIVisionClient(cfg)
        fenced = "```json\n{\"is_xrd\": false, \"reason\": \"SEM\"}\n```"
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content=fenced))]
        mock_openai = MagicMock()
        mock_openai.chat.completions.create.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_openai):
            payload = client._call_chat_completions(
                prompt="x json",
                schema_model=_TinySchema,
                images=[],
                system="sys",
            )
        self.assertFalse(payload["is_xrd"])

    def test_cache_namespaced_by_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            cfg = Config.from_env(use_cache=True, cache_dir=cache_dir)
            client = OpenAIVisionClient(cfg)
            path = client._cache_path("figure_analysis/demo")
            self.assertIn("qwen", str(path))
            self.assertIn("Qwen", str(path))

    def test_figure_and_paper_schemas_still_validate(self) -> None:
        fig = FigureAnalysisPayload.model_validate(
            {"is_xrd": True, "sample": "TiO2", "curves": [], "trends": []}
        )
        paper = PaperAnalysis.model_validate(
            {
                "summary": "Study of TiO2 XRD.",
                "experimental_variables": ["temperature"],
                "key_findings": [{"finding": "Anatase present", "figure_ids": ["fig_1"]}],
                "scientific_interpretation": [],
            }
        )
        self.assertTrue(fig.is_xrd)
        self.assertIn("TiO2", paper.summary)


class ClassifyEndpointWiringTests(unittest.TestCase):
    def setUp(self) -> None:
        _clear_llm_env()
        reset_concurrency_semaphore_for_tests()
        os.environ["LLM_BACKEND"] = "qwen"
        os.environ["QWEN_BASE_URL"] = "http://127.0.0.1:8000/v1"
        os.environ["QWEN_API_KEY"] = "EMPTY"

    def tearDown(self) -> None:
        _clear_llm_env()
        reset_concurrency_semaphore_for_tests()

    def test_classify_posts_to_resolved_base_url(self) -> None:
        from legacy.figure_triage import call_openai_xrd_classify

        captured: dict = {}

        class _Resp:
            status_code = 200
            headers = {}

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "is_xrd": True,
                                        "confidence": "high",
                                        "reason": "diffraction peaks",
                                    }
                                )
                            }
                        }
                    ]
                }

        def fake_post(url, headers=None, json=None, timeout=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            captured["timeout"] = timeout
            return _Resp()

        image = np.zeros((40, 40, 3), dtype=np.uint8)
        result = call_openai_xrd_classify(
            image,
            http_post=fake_post,
            use_cache=False,
        )
        self.assertTrue(result.is_xrd)
        self.assertEqual(captured["url"], "http://127.0.0.1:8000/v1/chat/completions")
        self.assertIn("Bearer EMPTY", captured["headers"]["Authorization"])
        self.assertEqual(captured["json"]["model"], DEFAULT_QWEN_MODEL)
        self.assertEqual(
            captured["json"]["chat_template_kwargs"]["enable_thinking"], False
        )
        # Multimodal: text + image_url parts
        content = captured["json"]["messages"][1]["content"]
        self.assertEqual(content[0]["type"], "text")
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(
            content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        )


@unittest.skipUnless(
    os.environ.get("XRD_LIVE_QWEN_TEST") == "1",
    "Set XRD_LIVE_QWEN_TEST=1 with a reachable Qwen server to run",
)
class LiveQwenIntegrationTests(unittest.TestCase):
    """Optional live checks against a local OpenAI-compatible Qwen server."""

    def test_models_and_text_and_vision(self) -> None:
        import requests
        from openai import OpenAI

        base = os.environ.get("QWEN_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
        key = os.environ.get("QWEN_API_KEY", "EMPTY")
        models = requests.get(f"{base}/models", timeout=30)
        models.raise_for_status()
        payload = models.json()
        self.assertTrue(payload.get("data"), "expected at least one model")

        client = OpenAI(base_url=base, api_key=key, timeout=120)
        model = os.environ.get("QWEN_MODEL") or payload["data"][0]["id"]
        text = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with the single word: pong"}],
            max_tokens=16,
            temperature=0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        self.assertTrue(text.choices[0].message.content)

        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "tiny.png"
            from PIL import Image

            Image.new("RGB", (64, 64), color=(200, 200, 200)).save(png)
            b64 = OpenAIVisionClient.encode_image(png, max_side=64)
            vision = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": 'Is this an XRD plot? Reply JSON: {"is_xrd": false}',
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"},
                            },
                        ],
                    }
                ],
                max_tokens=64,
                temperature=0,
                response_format={"type": "json_object"},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            body = vision.choices[0].message.content or ""
            self.assertIn("{", body)


if __name__ == "__main__":
    unittest.main()
