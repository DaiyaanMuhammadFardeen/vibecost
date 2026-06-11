"""Token counting via HuggingFace ``transformers``.

Uses ``AutoTokenizer.from_pretrained`` to load a tokenizer from a HuggingFace
model repository and count tokens.

``transformers`` (and its dependency ``torch``) are optional at install time.
This module does a lazy import so the rest of the package works without them.
If ``transformers`` is not installed, all functions return ``None``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def _get_auto_tokenizer():
    """Lazy import of ``AutoTokenizer`` — returns ``None`` if not installed."""
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415

        return AutoTokenizer
    except ImportError:
        logger.debug("transformers not installed — HuggingFace tokenizer unavailable")
        return None


def get_transformers_tokenizer(hf_repo: str) -> object | None:
    """Load a HuggingFace tokenizer for *hf_repo*.

    Returns ``None`` if ``transformers`` is not installed or on any error
    (network, missing repo, etc.).
    """
    AutoTokenizer = _get_auto_tokenizer()
    if AutoTokenizer is None:
        return None
    try:
        tokenizer = AutoTokenizer.from_pretrained(hf_repo, trust_remote_code=True)
        return tokenizer
    except Exception:
        logger.debug("Failed to load tokenizer from %r", hf_repo, exc_info=True)
        return None


def count_with_transformers(text: str, hf_repo: str) -> int | None:
    """Count tokens using a HuggingFace tokenizer.

    Returns ``None`` if ``transformers`` is not installed or if the tokenizer
    cannot be loaded / encoding fails — so the caller can fall back to another
    engine.
    """
    tokenizer = get_transformers_tokenizer(hf_repo)
    if tokenizer is None:
        return None
    try:
        return len(tokenizer.encode(text))  # type: ignore[union-attr]
    except Exception:
        logger.warning("transformers encoding failed for %r", hf_repo, exc_info=True)
        return None
