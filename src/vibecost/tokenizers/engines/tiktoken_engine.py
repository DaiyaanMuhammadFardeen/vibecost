"""Token counting via OpenAI's ``tiktoken`` library.

Provides lookup from model_id patterns to encoding names and safe token
counting with a character-based fallback.
"""

from __future__ import annotations

import functools
import logging

import tiktoken

from vibecost.types.model import Model

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Encoding resolution
# ---------------------------------------------------------------------------

# Known tiktoken encoding names
_ENCODING_MAP_CASES: list[tuple[tuple[str, ...], str]] = [
    (("gpt-4o", "gpt-4o-mini", "o1", "o3-mini"), "o200k_base"),
    (("gpt-4", "gpt-3.5-turbo", "text-embedding-ada-002"), "cl100k_base"),
]

# Prefix-based fallbacks for models not in the exact map
_ENCODING_PREFIX_MAP: list[tuple[str, str]] = [
    ("gpt-4o", "o200k_base"),
    ("o1", "o200k_base"),
    ("o3", "o200k_base"),
    ("gpt-4", "cl100k_base"),
    ("gpt-3.5", "cl100k_base"),
    ("text-embedding", "cl100k_base"),
    ("davinci", "p50k_base"),
    ("code-davinci", "p50k_base"),
    ("text-davinci", "p50k_base"),
]

_DEFAULT_ENCODING = "cl100k_base"


@functools.lru_cache(maxsize=128)
def resolve_encoding(model_id: str, tokenizer: str) -> str:
    """Resolve a ``tiktoken`` encoding name from a *model_id* and *tokenizer* hint.

    The *tokenizer* parameter is tried first (if it looks like a tiktoken
    encoding name), then a case-insensitive lookup against known model
    patterns, and finally a prefix-based fallback.
    """
    # 1. If the tokenizer string itself is a known tiktoken encoding, use it
    known_encodings = {"cl100k_base", "p50k_base", "p50k_edit", "r50k_base", "o200k_base"}
    if tokenizer in known_encodings:
        return tokenizer

    # 2. Exact model-id matching (case-insensitive)
    lower_id = model_id.lower()
    for patterns, encoding in _ENCODING_MAP_CASES:
        if any(p.lower() == lower_id for p in patterns):
            return encoding

    # 3. Prefix matching
    for prefix, encoding in _ENCODING_PREFIX_MAP:
        if lower_id.startswith(prefix):
            return encoding

    # 4. Fallback
    logger.debug("No encoding match for %r, falling back to %s", model_id, _DEFAULT_ENCODING)
    return _DEFAULT_ENCODING


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------


def count_with_tiktoken(text: str, encoding_name: str) -> int:
    """Count tokens in *text* using a ``tiktoken`` encoding.

    Falls back to ``len(text) // 4`` if the encoding cannot be retrieved or
    any other error occurs.
    """
    try:
        enc = tiktoken.get_encoding(encoding_name)
        return len(enc.encode(text))
    except Exception:
        logger.warning("tiktoken encoding %r failed; using char/4 fallback", encoding_name)
        return max(1, len(text) // 4)
