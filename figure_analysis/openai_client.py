"""Vision client with content-addressed caching and structured JSON outputs.

Supports:
- OpenAI Responses API with strict JSON schema (default for api.openai.com)
- OpenAI-compatible Chat Completions (local Qwen / vLLM and compatible proxies)

Pipeline stages call :meth:`OpenAIVisionClient.analyze_structured`. With no
``options`` the request is byte-for-byte the historical (v7 baseline) request;
:class:`RequestOptions` enables the experimental knobs (bounded generation,
alternative structured-output strategies, image trimming, streaming for TTFT).
"""

from __future__ import annotations

import copy
import json
import logging
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Type, TypeVar

import numpy as np
from pydantic import BaseModel, ValidationError

from figure_analysis.config import Config
from figure_analysis.llm_backend import inference_concurrency_semaphore
from figure_analysis.llm_transport import (
    CallRecord,
    PreparedImage,
    TruncatedOutputError,
    get_trace,
    is_rate_limit_error,
    is_transient_error,
    parse_json_object,
    prepare_image,
    retry_wait_seconds,
    stable_hash,
    strip_json_fence,
    usage_tokens,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Bump when the on-disk cache entry format / key derivation changes.
CACHE_KEY_VERSION = "ca1"


class OpenAIClientError(RuntimeError):
    pass


# Backwards-compatible aliases (tests and older scripts import these names).
_is_rate_limit_error = is_rate_limit_error
_strip_json_fence = strip_json_fence


def _parse_json_text(text: str) -> dict[str, Any]:
    try:
        return parse_json_object(text)
    except ValueError as exc:  # includes JSONDecodeError
        if isinstance(exc, json.JSONDecodeError):
            raise
        raise OpenAIClientError(str(exc)) from exc


@dataclass(frozen=True)
class RequestOptions:
    """Per-request knobs. Defaults reproduce the baseline request exactly."""

    stage: str = "analyze"
    max_tokens: Optional[int] = None
    max_tokens_ceiling: Optional[int] = None
    # auto: Responses → strict schema (json_object fallback); Chat → json_object
    response_format: str = "auto"
    json_schema: Optional[dict[str, Any]] = None
    embed_schema_in_prompt: bool = True
    image_max_side: Optional[int] = 2048
    trim_whitespace: bool = False
    stream: bool = False

    def fingerprint(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("stage", None)
        data.pop("stream", None)
        if data.get("json_schema") is not None:
            data["json_schema"] = stable_hash(data["json_schema"])[:16]
        return data


DEFAULT_OPTIONS = RequestOptions()


def _status_code(exc: BaseException) -> Optional[int]:
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    return status if isinstance(status, int) else None


class OpenAIVisionClient:
    """Thin wrapper around OpenAI-compatible vision APIs for structured JSON."""

    def __init__(self, config: Config):
        self.config = config
        self.api_calls = 0
        self.cache_hits = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.truncations = 0
        self.repairs = 0
        self._client = None
        self._stats_lock = threading.Lock()
        self._client_lock = threading.Lock()

    # ------------------------------------------------------------------ setup

    def _get_client(self):
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self.config.require_api_key()
                    from openai import OpenAI

                    kwargs: dict[str, Any] = {
                        "api_key": self.config.openai_api_key,
                        "timeout": self.config.request_timeout_s,
                        # Retries are handled below so they are counted, use one
                        # policy, and do not multiply with the SDK's own retries.
                        "max_retries": 0,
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

    # ------------------------------------------------------------------ cache

    def _cache_path(self, key: str) -> Path:
        # Namespace by backend + model so OpenAI and Qwen caches never collide.
        backend = str(getattr(self.config, "backend", "openai") or "openai")
        safe_model = re.sub(r"[^\w.-]+", "_", str(self.config.model)).strip("_") or "model"
        d = self.config.cache_dir / backend / safe_model / key
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _cache_file(self, key: str, name: str, content_hash: str | None) -> Path:
        prefix = f"{content_hash[:20]}_" if content_hash else ""
        return self._cache_path(key) / f"{prefix}{name}"

    def _read_cache(self, key: str, name: str, content_hash: str | None = None) -> Optional[dict]:
        if not self.config.use_cache:
            return None
        path = self._cache_file(key, name, content_hash)
        if path.exists():
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                logger.warning("Unreadable cache entry %s; ignoring", path)
                return None
            with self._stats_lock:
                self.cache_hits += 1
            logger.info("Cache hit: %s/%s", key, path.name)
            return data
        return None

    def _write_cache(self, key: str, name: str, data: dict, content_hash: str | None = None) -> None:
        if not self.config.use_cache:
            return
        path = self._cache_file(key, name, content_hash)
        tmp = path.with_suffix(path.suffix + f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(path)

    def content_hash(
        self,
        *,
        prompt: str,
        system: str | None,
        schema_model: Type[BaseModel],
        images: list[PreparedImage],
        options: RequestOptions,
    ) -> str:
        """Cache key covering everything that can change the model output."""
        return stable_hash(
            CACHE_KEY_VERSION,
            getattr(self.config, "backend", "openai"),
            self.config.model,
            float(getattr(self.config, "temperature", 0.0)),
            system or "",
            prompt,
            schema_model.__name__,
            schema_model.model_json_schema(),
            [img.sha256 for img in images],
            options.fingerprint(),
        )

    # ------------------------------------------------------------------ images

    @staticmethod
    def encode_image(image: np.ndarray | Path | str, max_side: int = 2048) -> str:
        """Base64 PNG (kept for backwards compatibility)."""
        return prepare_image(image, max_side=max_side).b64

    # ------------------------------------------------------------------ public

    def analyze_structured(
        self,
        *,
        prompt: str,
        schema_model: Type[T],
        images: list[np.ndarray | Path | str],
        cache_key: str,
        cache_name: str,
        system: str | None = None,
        options: RequestOptions | None = None,
        parse: Callable[[dict[str, Any]], T] | None = None,
    ) -> T:
        """Run one structured request (cached) and return a validated model.

        ``parse`` converts the raw JSON dict into ``schema_model`` (defaults
        to ``schema_model.model_validate``); compact mode passes its
        deterministic expander here.
        """
        opts = options or DEFAULT_OPTIONS
        parse_fn = parse or schema_model.model_validate
        prepared = [
            prepare_image(img, max_side=opts.image_max_side, trim_whitespace=opts.trim_whitespace)
            for img in images
        ]
        chash = self.content_hash(
            prompt=prompt, system=system, schema_model=schema_model,
            images=prepared, options=opts,
        )

        cached = self._read_cache(cache_key, cache_name, chash)
        if cached is not None:
            try:
                return parse_fn(cached)
            except (ValidationError, TypeError, ValueError):
                logger.warning("Cached payload failed validation; refetching")

        raw = self._call_with_budget(
            prompt=prompt, schema_model=schema_model, images=prepared,
            system=system, options=opts,
        )
        try:
            result = parse_fn(raw)
        except (ValidationError, TypeError, ValueError) as exc:
            logger.warning("Structured validation failed: %s; attempting repair", exc)
            with self._stats_lock:
                self.repairs += 1
            raw = self._call_with_budget(
                prompt=(
                    "Return corrected JSON matching the required schema. "
                    f"Validation errors: {exc}\n\nPrevious JSON:\n{json.dumps(raw)}"
                ),
                schema_model=schema_model,
                images=prepared[:1],
                system=system,
                options=opts,
            )
            result = parse_fn(raw)
        self._write_cache(cache_key, cache_name, raw, chash)
        return result

    # ------------------------------------------------------------------ calls

    def _call_with_budget(
        self,
        *,
        prompt: str,
        schema_model: Type[BaseModel],
        images: list[PreparedImage],
        system: str | None,
        options: RequestOptions,
    ) -> dict[str, Any]:
        """Call; on truncation escalate ``max_tokens`` once (never accept partial JSON)."""
        try:
            return self._call_with_retries(
                prompt=prompt, schema_model=schema_model, images=images,
                system=system, options=options,
            )
        except TruncatedOutputError as exc:
            with self._stats_lock:
                self.truncations += 1
            current = options.max_tokens
            ceiling = options.max_tokens_ceiling
            if current is None or ceiling is None or ceiling <= current:
                raise OpenAIClientError(
                    f"Model output truncated at max_tokens={current}; refusing partial JSON"
                ) from exc
            bigger = min(ceiling, current * 2)
            logger.warning(
                "Output truncated at max_tokens=%s; retrying once with %s", current, bigger
            )
            escalated = RequestOptions(**{**asdict(options), "max_tokens": bigger})
            try:
                return self._call_with_retries(
                    prompt=prompt, schema_model=schema_model, images=images,
                    system=system, options=escalated,
                )
            except TruncatedOutputError as exc2:
                with self._stats_lock:
                    self.truncations += 1
                raise OpenAIClientError(
                    f"Model output truncated at max_tokens={bigger}; refusing partial JSON"
                ) from exc2

    def _call_responses(self, **kwargs) -> dict[str, Any]:  # pragma: no cover - compat
        kwargs.setdefault("options", DEFAULT_OPTIONS)
        imgs = kwargs.get("images") or []
        kwargs["images"] = [i if isinstance(i, PreparedImage) else prepare_image(i) for i in imgs]
        return self._call_with_retries(**kwargs)

    def _uses_chat_completions(self) -> bool:
        style = getattr(self.config, "api_style", "responses")
        backend = getattr(self.config, "backend", "openai")
        return style == "chat_completions" or backend == "qwen"

    def _call_with_retries(
        self,
        *,
        prompt: str,
        schema_model: Type[BaseModel],
        images: list[PreparedImage],
        system: str | None,
        options: RequestOptions = DEFAULT_OPTIONS,
    ) -> dict[str, Any]:
        attempts = max(1, int(getattr(self.config, "max_api_retries", 3) or 3))
        last_exc: BaseException | None = None
        for attempt in range(1, attempts + 1):
            try:
                return self._call_once(
                    prompt=prompt, schema_model=schema_model, images=images,
                    system=system, options=options, attempt=attempt,
                )
            except TruncatedOutputError:
                raise
            except Exception as exc:  # noqa: BLE001 - classified below
                retryable = isinstance(exc, OpenAIClientError) or is_transient_error(exc) \
                    or is_rate_limit_error(exc)
                last_exc = exc
                if not retryable or attempt >= attempts:
                    raise
                wait_s = retry_wait_seconds(attempt)
                logger.warning(
                    "LLM request failed (attempt %d/%d, %s); retry in %.1fs",
                    attempt, attempts, type(exc).__name__, wait_s,
                )
                time.sleep(wait_s)
        assert last_exc is not None
        raise last_exc

    def _call_once(
        self,
        *,
        prompt: str,
        schema_model: Type[BaseModel],
        images: list[PreparedImage],
        system: str | None,
        options: RequestOptions,
        attempt: int = 1,
    ) -> dict[str, Any]:
        sem = inference_concurrency_semaphore()
        t_wait = time.time()
        acquired = sem.acquire(timeout=float(self.config.request_timeout_s) + 30.0)
        if not acquired:
            raise OpenAIClientError(
                "Timed out waiting for an LLM concurrency slot "
                f"(LLM_MAX_CONCURRENCY={getattr(self.config, 'max_concurrency', '?')})"
            )
        record = CallRecord(
            stage=options.stage,
            backend=str(getattr(self.config, "backend", "openai")),
            model=str(self.config.model),
            api_style="chat_completions" if self._uses_chat_completions() else "responses",
            queue_wait_s=round(time.time() - t_wait, 4),
            max_tokens=options.max_tokens,
            response_format=options.response_format,
            attempt=attempt,
            image_count=len(images),
            image_bytes=sum(len(i.png_bytes) for i in images),
            image_pixels=sum(i.width * i.height for i in images),
        )
        try:
            if self._uses_chat_completions():
                return self._call_chat_completions(
                    prompt=prompt, schema_model=schema_model, images=images,
                    system=system, options=options, record=record,
                )
            return self._call_openai_responses(
                prompt=prompt, schema_model=schema_model, images=images,
                system=system, options=options, record=record,
            )
        except Exception as exc:
            record.ok = False
            record.error = f"{type(exc).__name__}: {str(exc)[:200]}"
            raise
        finally:
            sem.release()
            with self._stats_lock:
                self.prompt_tokens += record.prompt_tokens or 0
                self.completion_tokens += record.completion_tokens or 0
            get_trace().add(record)

    # ------------------------------------------------------------------ Responses

    def _call_openai_responses(
        self,
        *,
        prompt: str,
        schema_model: Type[BaseModel],
        images: list[PreparedImage],
        system: str | None,
        options: RequestOptions = DEFAULT_OPTIONS,
        record: CallRecord | None = None,
    ) -> dict[str, Any]:
        record = record or CallRecord()
        client = self._get_client()
        # Ensure prompts mention JSON for json_object fallback compatibility.
        user_text = prompt
        if "json" not in user_text.lower():
            user_text = user_text.rstrip() + "\n\nRespond with JSON only."

        content: list[dict[str, Any]] = [{"type": "input_text", "text": user_text}]
        for img in _as_prepared(images):
            content.append({"type": "input_image", "image_url": img.data_url})

        body_input: list[dict[str, Any]] = []
        if system:
            sys_text = system
            if "json" not in sys_text.lower():
                sys_text = sys_text.rstrip() + " Always respond with valid JSON."
            body_input.append(
                {"role": "system", "content": [{"type": "input_text", "text": sys_text}]}
            )
        body_input.append({"role": "user", "content": content})

        fmt = options.response_format
        if fmt == "auto":
            text_format: dict[str, Any] | None = {
                "type": "json_schema",
                "name": schema_model.__name__,
                "schema": to_openai_strict_schema(schema_model.model_json_schema()),
                "strict": True,
            }
        elif fmt == "json_schema":
            text_format = {
                "type": "json_schema",
                "name": schema_model.__name__,
                "schema": options.json_schema
                or to_openai_strict_schema(schema_model.model_json_schema()),
                "strict": options.json_schema is None,
            }
        elif fmt == "json_object":
            text_format = {"type": "json_object"}
        else:
            text_format = None

        create_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "input": body_input,
            "temperature": float(getattr(self.config, "temperature", 0.0)),
        }
        if text_format is not None:
            create_kwargs["text"] = {"format": text_format}
        if options.max_tokens:
            create_kwargs["max_output_tokens"] = int(options.max_tokens)

        with self._stats_lock:
            self.api_calls += 1
            call_no = self.api_calls
        t0 = time.time()
        try:
            response = client.responses.create(**create_kwargs)
        except Exception as exc:
            if is_rate_limit_error(exc) or is_transient_error(exc):
                raise OpenAIClientError(str(exc)) from exc
            if text_format is None or text_format.get("type") == "json_object":
                raise OpenAIClientError(str(exc)) from exc
            logger.error("OpenAI structured request failed: %s; json_object fallback", exc)
            create_kwargs["text"] = {"format": {"type": "json_object"}}
            try:
                response = client.responses.create(**create_kwargs)
            except Exception as exc2:
                raise OpenAIClientError(str(exc2)) from exc2

        record.latency_s = round(time.time() - t0, 4)
        record.prompt_tokens, record.completion_tokens = usage_tokens(
            getattr(response, "usage", None)
        )
        status = getattr(response, "status", None)
        details = getattr(response, "incomplete_details", None)
        reason = getattr(details, "reason", None) if details is not None else None
        if isinstance(status, str) and status == "incomplete" and reason == "max_output_tokens":
            record.finish_reason = "length"
            raise TruncatedOutputError(
                "Responses output hit max_output_tokens", max_tokens=options.max_tokens
            )
        record.finish_reason = status if isinstance(status, str) else None
        logger.info(
            "LLM Responses call #%d completed in %.1fs (model=%s tokens_in=%s tokens_out=%s)",
            call_no, record.latency_s, self.config.model,
            record.prompt_tokens, record.completion_tokens,
        )
        text = _extract_output_text(response)
        record.output_chars = len(text)
        try:
            return _parse_json_text(text)
        except (json.JSONDecodeError, OpenAIClientError) as exc:
            raise OpenAIClientError(f"Non-JSON response: {text[:500]}") from exc

    # ------------------------------------------------------------------ Chat

    def _call_chat_completions(
        self,
        *,
        prompt: str,
        schema_model: Type[BaseModel],
        images: list[PreparedImage],
        system: str | None,
        options: RequestOptions = DEFAULT_OPTIONS,
        record: CallRecord | None = None,
    ) -> dict[str, Any]:
        """Chat Completions path used by Qwen/vLLM and OpenAI-compatible proxies.

        Baseline: ``response_format=json_object`` with the full schema embedded
        in the system prompt. ``options`` can switch to guided decoding
        (``json_schema``), drop the embedded schema, and bound generation.
        """
        record = record or CallRecord()
        client = self._get_client()

        sys_parts: list[str] = []
        if system:
            sys_parts.append(system.rstrip())
        if options.embed_schema_in_prompt:
            schema_text = json.dumps(
                to_openai_strict_schema(schema_model.model_json_schema()), indent=2
            )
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
        for img in _as_prepared(images):
            user_content.append({"type": "image_url", "image_url": {"url": img.data_url}})

        messages: list[dict[str, Any]] = []
        if system_text:
            messages.append({"role": "system", "content": system_text})
        messages.append({"role": "user", "content": user_content})

        create_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": float(getattr(self.config, "temperature", 0.0)),
        }
        fmt = options.response_format
        if fmt in ("auto", "json_object"):
            create_kwargs["response_format"] = {"type": "json_object"}
        elif fmt == "json_schema":
            create_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_model.__name__,
                    "schema": options.json_schema
                    or to_openai_strict_schema(schema_model.model_json_schema()),
                    "strict": False,
                },
            }
        if options.max_tokens:
            create_kwargs["max_tokens"] = int(options.max_tokens)
        # Qwen3.x may emit chain-of-thought unless thinking is disabled.
        if getattr(self.config, "backend", None) == "qwen":
            create_kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False}
            }

        with self._stats_lock:
            self.api_calls += 1
            call_no = self.api_calls
        t0 = time.time()
        try:
            text, finish, usage, ttft = self._chat_create(client, create_kwargs, options, t0)
        except Exception as exc:
            if is_rate_limit_error(exc) or is_transient_error(exc):
                raise OpenAIClientError(str(exc)) from exc
            if "response_format" not in create_kwargs:
                raise OpenAIClientError(str(exc)) from exc
            # Some servers reject response_format; retry without it.
            logger.warning(
                "Chat Completions with response_format failed (%s); retrying plain JSON prompt",
                exc,
            )
            create_kwargs.pop("response_format", None)
            try:
                text, finish, usage, ttft = self._chat_create(client, create_kwargs, options, t0)
            except Exception as exc2:
                raise OpenAIClientError(str(exc2)) from exc2

        record.latency_s = round(time.time() - t0, 4)
        record.ttft_s = None if ttft is None else round(ttft, 4)
        record.prompt_tokens, record.completion_tokens = usage_tokens(usage)
        record.finish_reason = finish if isinstance(finish, str) else None
        record.output_chars = len(text or "")
        logger.info(
            "LLM Chat Completions call #%d completed in %.1fs (model=%s)"
            " tokens_in=%s tokens_out=%s finish=%s",
            call_no, record.latency_s, self.config.model,
            record.prompt_tokens, record.completion_tokens, record.finish_reason,
        )
        if record.finish_reason == "length":
            raise TruncatedOutputError(
                f"Chat output hit max_tokens={options.max_tokens}",
                partial_text=str(text or ""),
                max_tokens=options.max_tokens,
            )
        if not str(text or "").strip():
            raise OpenAIClientError("Empty response from chat completions endpoint")
        try:
            return _parse_json_text(str(text))
        except (json.JSONDecodeError, OpenAIClientError) as exc:
            raise OpenAIClientError(f"Non-JSON response: {str(text)[:500]}") from exc

    @staticmethod
    def _chat_create(client, create_kwargs: dict[str, Any], options: RequestOptions, t0: float):
        """Return (text, finish_reason, usage, ttft_seconds)."""
        if not options.stream:
            response = client.chat.completions.create(**create_kwargs)
            try:
                choice = response.choices[0]
                text = choice.message.content or ""
            except (AttributeError, IndexError, TypeError) as exc:
                raise OpenAIClientError(
                    f"Unexpected chat response shape: {response!r}"
                ) from exc
            return text, getattr(choice, "finish_reason", None), getattr(response, "usage", None), None

        stream = client.chat.completions.create(
            **create_kwargs, stream=True, stream_options={"include_usage": True}
        )
        parts: list[str] = []
        finish = None
        usage = None
        ttft: float | None = None
        for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            for choice in getattr(chunk, "choices", None) or []:
                delta = getattr(choice, "delta", None)
                piece = getattr(delta, "content", None) if delta is not None else None
                if piece:
                    if ttft is None:
                        ttft = time.time() - t0
                    parts.append(piece)
                if getattr(choice, "finish_reason", None):
                    finish = choice.finish_reason
        return "".join(parts), finish, usage, ttft


def _as_prepared(images: list[Any]) -> list[PreparedImage]:
    return [i if isinstance(i, PreparedImage) else prepare_image(i) for i in images]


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
