"""Offline token counting (proxy) for studies without a live server.

Live runs always use the server-reported ``usage``. Offline, the exact Qwen
tokenizer is preferred when available; otherwise a close BPE proxy:

1. ``XRD_TOKENIZER_JSON=/path/to/tokenizer.json`` (e.g. the Qwen3.5 tokenizer
   copied from the DGX Spark) via the ``tokenizers`` package;
2. ``tiktoken`` ``o200k_base`` (GPT-4.1 tokenizer) when its file is cached
   (``TIKTOKEN_CACHE_DIR``);
3. a characters/3.6 heuristic.

Every result carries ``TokenCounter.name`` so reports state which was used.
Image tokens follow the Qwen2.5/3-VL rule (one token per 28x28 merged patch,
bounded by ``max_pixels``) -- an estimate, server usage is authoritative.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Callable


class TokenCounter:
    def __init__(self, name: str, fn: Callable[[str], int]) -> None:
        self.name = name
        self._fn = fn

    def __call__(self, text: str) -> int:
        return self._fn(text or "")


@lru_cache(maxsize=1)
def get_counter() -> TokenCounter:
    path = os.environ.get("XRD_TOKENIZER_JSON")
    if path and os.path.isfile(path):
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(path)
            return TokenCounter(f"hf:{os.path.basename(os.path.dirname(path)) or path}",
                                lambda s: len(tok.encode(s).ids))
        except Exception:  # pragma: no cover - optional dependency
            pass
    try:
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        return TokenCounter("tiktoken:o200k_base", lambda s: len(enc.encode(s)))
    except Exception:
        pass
    return TokenCounter("heuristic:chars/3.6", lambda s: int(math.ceil(len(s) / 3.6)))


def qwen_image_tokens(width: int, height: int, *, patch: int = 28,
                      min_pixels: int = 4 * 28 * 28, max_pixels: int = 12845056) -> int:
    """Visual tokens for one image under Qwen-VL smart-resize (estimate)."""
    if width <= 0 or height <= 0:
        return 0
    h = max(patch, round(height / patch) * patch)
    w = max(patch, round(width / patch) * patch)
    if h * w > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h = math.floor(height / beta / patch) * patch
        w = math.floor(width / beta / patch) * patch
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / patch) * patch
        w = math.ceil(width * beta / patch) * patch
    return (h // patch) * (w // patch)
