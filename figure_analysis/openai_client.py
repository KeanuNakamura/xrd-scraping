"""Robust vision client with caching and structured JSON outputs.

Supports:
- OpenAI Responses API with strict JSON schema (legacy default)
- OpenAI-compatible Chat Completions (local Qwen / vLLM and compatible proxies)

Pipeline stages call ``analyze_structured``; response parsing and Pydantic
validation stay identical regardless of backend.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

import numpy as np
from PIL import Image
from pydantic import BaseModel, ValidationError
from tenacity import (
    retry,
    retry_if_exception,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from figure_analysis.config import Config
from figure_analysis.llm_backend import inference_concurrency_semaphore

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class OpenAIClientError(RuntimeError):
    pass


def _is_rate_limit_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    if "rate limit" in text or "429" in text:
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    return status == 429


def _strip_json_fence(text: str) -> str:
    text = text.strip()
    fence = re.match(
        r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE
    )
    if fence:
        return fence.group(1).strip()
    return text


def _parse_json_text(text: str) -> dict[str, Any]:
    cleaned = _strip_json_fence(text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise
        data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise OpenAIClientError("Structured response JSON must be an object")
    return data


class OpenAIVisionClient:
    """Thin wrapper around OpenAI-compatible vision APIs for structured JSON."""

    def __init__(self, config: Config):
        self.config = config
        self.api_calls = 0
        self.cache_hits = 0
        self._client = None
        self._stats_lock = threading.Lock()
        self._client_lock = threading.Lock()

    def _get_client(self):
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self.config.require_api_key()
                    from openai import OpenAI

                    kwargs: dict[str, Any] = {
                        "api_key": self.config.openai_api_key,
                        "timeout": self.config.request_timeout_s,
                    }
                    base_url = getattr(self.config, "base_url", None)
                    if base_url:
                        kwargs["base_url"] = base_url
                    self._client = OpenAI(**kwargs)
                    logger.info(
                        "LLM client ready backend=%s model=%s base_url=%s api_style=%s",
                        getattr(self.config, "backend", "openai"),
                        self.config.model,
                        base_url or "default",
                        getattr(self.config, "api_style", "responses"),
                    )
        return self._client

    def _cache_path(self, key: str) -> Path:
        # Namespace by backend + model so OpenAI and Qwen caches never collide.
        backend = str(getattr(self.config, "backend", "openai") or "openai")
        safe_model = re.sub(r"[^\w.-]+", "_", str(self.config.model)).strip("_") or "model"
        d = self.config.cache_dir / backend / safe_model / key
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _read_cache(self, key: str, name: str) -> Optional[dict]:
        if not self.config.use_cache:
            return None
        path = self._cache_path(key) / name
        if path.exists():
            with self._stats_lock:
                self.cache_hits += 1
            logger.info("Cache hit: %s/%s", key, name)
            return json.loads(path.read_text())
        return None

    def _write_cache(self, key: str, name: str, data: dict) -> None:
        if not self.config.use_cache:
            return
        path = self._cache_path(key) / name
        path.write_text(json.dumps(data, indent=2))

    @staticmethod
    def encode_image(image: np.ndarray | Path | str, max_side: int = 2048) -> str:
        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                im = im.convert("RGB")
                arr = np.asarray(im)
        else:
            arr = image
        h, w = arr.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        if scale < 1.0:
            nh, nw = int(h * scale), int(w * scale)
            im = Image.fromarray(arr).resize((nw, nh), Image.Resampling.LANCZOS)
        else:
            im = Image.fromarray(arr)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def analyze_structured(
        self,
        *,
        prompt: str,
        schema_model: Type[T],
        images: list[np.ndarray | Path | str],
        cache_key: str,
        cache_name: str,
        system: str | None = None,
    ) -> T:
        cached = self._read_cache(cache_key, cache_name)
        if cached is not None:
            try:
                return schema_model.model_validate(cached)
            except ValidationError:
                logger.warning("Cached payload failed validation; refetching")

        raw = self._call_responses(
            prompt=prompt,
            schema_model=schema_model,
            images=images,
            system=system,
        )
        self._write_cache(cache_key, cache_name, raw)
        try:
            return schema_model.model_validate(raw)
        except ValidationError as exc:
            logger.warning("Structured validation failed: %s; attempting repair", exc)
            repair = self._call_responses(
                prompt=(
                    "Return corrected JSON matching the required schema. "
                    f"Validation errors: {exc}\n\nPrevious JSON:\n{json.dumps(raw)}"
                ),
                schema_model=schema_model,
                images=images[:1],
                system=system,
            )
            self._write_cache(cache_key, cache_name, repair)
            return schema_model.model_validate(repair)

    def _call_responses(
        self,
        *,
        prompt: str,
        schema_model: Type[BaseModel],
        images: list[np.ndarray | Path | str],
        system: str | None,
    ) -> dict[str, Any]:
        return self._call_with_retries(
            prompt=prompt,
            schema_model=schema_model,
            images=images,
            system=system,
        )

    def _uses_chat_completions(self) -> bool:
        style = getattr(self.config, "api_style", "responses")
        backend = getattr(self.config, "backend", "openai")
        return style == "chat_completions" or backend == "qwen"

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=(
            retry_if_exception_type((OpenAIClientError, TimeoutError, ConnectionError))
            | retry_if_exception(_is_rate_limit_error)
        ),
    )
    def _call_with_retries(
        self,
        *,
        prompt: str,
        schema_model: Type[BaseModel],
        images: list[np.ndarray | Path | str],
        system: str | None,
    ) -> dict[str, Any]:
        sem = inference_concurrency_semaphore()
        acquired = sem.acquire(timeout=float(self.config.request_timeout_s) + 30.0)
        if not acquired:
            raise OpenAIClientError(
                "Timed out waiting for an LLM concurrency slot "
                f"(LLM_MAX_CONCURRENCY={getattr(self.config, 'max_concurrency', '?')})"
            )
        try:
            if self._uses_chat_completions():
                return self._call_chat_completions(
                    prompt=prompt,
                    schema_model=schema_model,
                    images=images,
                    system=system,
                )
            return self._call_openai_responses(
                prompt=prompt,
                schema_model=schema_model,
                images=images,
                system=system,
            )
        finally:
            sem.release()

    def _call_openai_responses(
        self,
        *,
        prompt: str,
        schema_model: Type[BaseModel],
        images: list[np.ndarray | Path | str],
        system: str | None,
    ) -> dict[str, Any]:
        client = self._get_client()
        # Ensure prompts mention JSON for json_object fallback compatibility.
        user_text = prompt
        if "json" not in user_text.lower():
            user_text = user_text.rstrip() + "\n\nRespond with JSON only."

        content: list[dict[str, Any]] = [{"type": "input_text", "text": user_text}]
        for img in images:
            b64 = self.encode_image(img)
            content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{b64}",
                }
            )

        schema = to_openai_strict_schema(schema_model.model_json_schema())
        body_input: list[dict[str, Any]] = []
        if system:
            sys_text = system
            if "json" not in sys_text.lower():
                sys_text = sys_text.rstrip() + " Always respond with valid JSON."
            body_input.append(
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": sys_text}],
                }
            )
        body_input.append({"role": "user", "content": content})

        with self._stats_lock:
            self.api_calls += 1
            call_no = self.api_calls
        t0 = time.time()
        temperature = float(getattr(self.config, "temperature", 0.0))
        try:
            response = client.responses.create(
                model=self.config.model,
                input=body_input,
                temperature=temperature,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": schema_model.__name__,
                        "schema": schema,
                        "strict": True,
                    }
                },
            )
        except Exception as exc:
            if _is_rate_limit_error(exc):
                raise OpenAIClientError(str(exc)) from exc
            logger.error("OpenAI strict schema request failed: %s", exc)
            # Fallback: json_object mode (requires 'json' in input — already ensured)
            try:
                response = client.responses.create(
                    model=self.config.model,
                    input=body_input,
                    temperature=temperature,
                    text={"format": {"type": "json_object"}},
                )
            except Exception as exc2:
                raise OpenAIClientError(str(exc2)) from exc2

        elapsed = time.time() - t0
        logger.info(
            "LLM Responses call #%d completed in %.1fs (model=%s)",
            call_no,
            elapsed,
            self.config.model,
        )
        text = _extract_output_text(response)
        try:
            return _parse_json_text(text)
        except (json.JSONDecodeError, OpenAIClientError) as exc:
            raise OpenAIClientError(f"Non-JSON response: {text[:500]}") from exc

    def _call_chat_completions(
        self,
        *,
        prompt: str,
        schema_model: Type[BaseModel],
        images: list[np.ndarray | Path | str],
        system: str | None,
    ) -> dict[str, Any]:
        """Chat Completions path used by Qwen/vLLM and OpenAI-compatible proxies.

        Preserves the same prompts and Pydantic schemas. Structured output is
        requested via response_format=json_object; the schema is embedded in the
        system prompt so local servers without OpenAI strict mode still comply.
        """
        client = self._get_client()
        schema = schema_model.model_json_schema()
        schema_text = json.dumps(to_openai_strict_schema(schema), indent=2)

        sys_parts: list[str] = []
        if system:
            sys_parts.append(system.rstrip())
        sys_parts.append(
            "Respond with a single JSON object only — no markdown fences, "
            "no commentary. The JSON must match this schema:\n"
            f"{schema_text}"
        )
        system_text = "\n\n".join(sys_parts)

        user_text = prompt
        if "json" not in user_text.lower():
            user_text = user_text.rstrip() + "\n\nRespond with JSON only."

        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for img in images:
            b64 = self.encode_image(img)
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_content},
        ]

        with self._stats_lock:
            self.api_calls += 1
            call_no = self.api_calls
        t0 = time.time()
        temperature = float(getattr(self.config, "temperature", 0.0))

        create_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        # Qwen3.5 may emit chain-of-thought unless thinking is disabled.
        if getattr(self.config, "backend", None) == "qwen":
            create_kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False}
            }

        try:
            response = client.chat.completions.create(**create_kwargs)
        except Exception as exc:
            if _is_rate_limit_error(exc):
                raise OpenAIClientError(str(exc)) from exc
            # Some servers reject response_format; retry without it.
            logger.warning(
                "Chat Completions with response_format failed (%s); retrying plain JSON prompt",
                exc,
            )
            create_kwargs.pop("response_format", None)
            try:
                response = client.chat.completions.create(**create_kwargs)
            except Exception as exc2:
                raise OpenAIClientError(str(exc2)) from exc2

        elapsed = time.time() - t0
        usage = getattr(response, "usage", None)
        usage_note = ""
        if usage is not None:
            usage_note = (
                f" tokens_in={getattr(usage, 'prompt_tokens', '?')}"
                f" tokens_out={getattr(usage, 'completion_tokens', '?')}"
            )
        logger.info(
            "LLM Chat Completions call #%d completed in %.1fs (model=%s)%s",
            call_no,
            elapsed,
            self.config.model,
            usage_note,
        )

        try:
            text = response.choices[0].message.content or ""
        except (AttributeError, IndexError, TypeError) as exc:
            raise OpenAIClientError(f"Unexpected chat response shape: {response!r}") from exc
        if not str(text).strip():
            raise OpenAIClientError("Empty response from chat completions endpoint")
        try:
            return _parse_json_text(str(text))
        except (json.JSONDecodeError, OpenAIClientError) as exc:
            raise OpenAIClientError(f"Non-JSON response: {str(text)[:500]}") from exc


def _extract_output_text(response: Any) -> str:
    if hasattr(response, "output_text") and response.output_text:
        return response.output_text
    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        for part in getattr(item, "content", []) or []:
            if getattr(part, "type", None) in ("output_text", "text"):
                chunks.append(getattr(part, "text", ""))
    if not chunks and isinstance(response, dict):
        return json.dumps(response)
    if not chunks:
        raise OpenAIClientError("Empty response from OpenAI")
    return "".join(chunks)


def to_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert a Pydantic JSON schema into OpenAI strict structured-output form.

    OpenAI requires for every object:
    - additionalProperties: false
    - required: array listing EVERY key in properties
    """
    root = copy.deepcopy(schema)
    # Drop Pydantic root metadata that confuses some validators
    root.pop("title", None)
    root.pop("$schema", None)
    root.pop("description", None)

    defs_key = "$defs" if "$defs" in root else ("definitions" if "definitions" in root else None)
    if defs_key:
        root[defs_key] = {
            name: _strictify_object(defn) for name, defn in root[defs_key].items()
        }

    return _strictify_object(root)


def _strictify_object(node: Any) -> Any:
    if isinstance(node, list):
        return [_strictify_object(x) for x in node]

    if not isinstance(node, dict):
        return node

    node = dict(node)

    # Recurse into nested schema containers first
    for key in ("properties", "$defs", "definitions"):
        if key in node and isinstance(node[key], dict):
            node[key] = {k: _strictify_object(v) for k, v in node[key].items()}

    for key in ("items", "contains", "not"):
        if key in node:
            node[key] = _strictify_object(node[key])

    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        if key in node and isinstance(node[key], list):
            node[key] = [_strictify_object(x) for x in node[key]]

    # Free-form objects (dict[str, Any]) are illegal in strict mode.
    if node.get("type") == "object" and node.get("additionalProperties") not in (None, False):
        # Collapse to empty closed object; callers should avoid free-form dicts.
        node["properties"] = node.get("properties") or {}
        node["additionalProperties"] = False

    if "properties" in node and isinstance(node["properties"], dict):
        node["type"] = "object"
        node["additionalProperties"] = False
        node["required"] = list(node["properties"].keys())
        node["properties"] = {
            k: _strictify_object(v) for k, v in node["properties"].items()
        }

    # Enum / const defs without properties
    if node.get("type") == "object" and "properties" not in node and "$ref" not in node:
        node["properties"] = {}
        node["additionalProperties"] = False
        node["required"] = []

    for bad in ("title", "default", "examples", "description"):
        node.pop(bad, None)

    return node
