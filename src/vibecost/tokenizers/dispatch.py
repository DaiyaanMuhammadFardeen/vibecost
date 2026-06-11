"""Dispatch — main routing for token counting and tokenization.

``count_tokens`` and ``tokenize`` are the primary public entry points.
They select the appropriate engine based on the model configuration, invoke
it, and optionally apply calibration.
"""

from __future__ import annotations

import logging

from vibecost.config.models import load_model
from vibecost.tokenizers.calibration import apply_calibration
from vibecost.tokenizers.engines.heuristic_engine import (
    count_universal,
    heuristic_count,
)
from vibecost.tokenizers.engines.tiktoken_engine import (
    count_with_tiktoken,
    resolve_encoding,
)
from vibecost.tokenizers.engines.transformers_engine import (
    count_with_transformers,
    get_transformers_tokenizer,
)
from vibecost.types.model import CalibrationFactor, Model
from vibecost.types.scan import ContentProfile

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Caching for transformer tokenizers (lazy, in-memory)
# ---------------------------------------------------------------------------
_transformers_cache: dict[str, object] = {}


def _get_cached_transformers_tokenizer(hf_repo: str) -> object | None:
    """Load and cache a transformers tokenizer by repo id."""
    if hf_repo not in _transformers_cache:
        _transformers_cache[hf_repo] = get_transformers_tokenizer(hf_repo)
    return _transformers_cache[hf_repo]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def count_tokens(
    text: str,
    model_id: str,
    profile: ContentProfile | None = None,
    calibration: CalibrationFactor | None = None,
) -> int:
    """Count the number of tokens in *text* for the given *model_id*.

    Steps:
      1. Load the model configuration via ``load_model(model_id)``.
      2. Route to the appropriate engine based on ``tokenizer_engine``:
         - ``"tiktoken"`` — count with ``tiktoken``, resolving the encoding.
         - ``"transformers"`` — count with HuggingFace tokenizer; fall back
           to ``tiktoken`` on failure.
         - ``"heuristic"`` — use the provider-specific heuristic, falling
           back to the universal estimator.
      3. Apply calibration (content-profile adjustment) if provided or if
         the model has a default calibration factor.
    """
    model = load_model(model_id)
    raw_count: int

    if model.tokenizer_engine == "tiktoken":
        encoding_name = resolve_encoding(model_id, model.tokenizer)
        raw_count = count_with_tiktoken(text, encoding_name)

    elif model.tokenizer_engine == "transformers":
        if model.hf_repo:
            result = count_with_transformers(text, model.hf_repo)
            if result is not None:
                raw_count = result
            else:
                # Fall back to tiktoken
                encoding_name = resolve_encoding(model_id, model.tokenizer)
                raw_count = count_with_tiktoken(text, encoding_name)
        else:
            # No HF repo configured — fall back to tiktoken
            encoding_name = resolve_encoding(model_id, model.tokenizer)
            raw_count = count_with_tiktoken(text, encoding_name)

    else:  # "heuristic"
        result = heuristic_count(text, model_id)
        if result is not None:
            raw_count = result
        else:
            raw_count = count_universal(text)

    # Apply calibration (prefer explicit argument over model default)
    cal = calibration if calibration is not None else model.calibration_factor
    return apply_calibration(raw_count, profile, cal)


def tokenize(text: str, model_id: str) -> list[int] | None:
    """Tokenize *text* and return the list of token IDs.

    Works only for engines that support tokenization (``tiktoken``,
    ``transformers``).  Returns ``None`` for heuristic models.
    """
    model = load_model(model_id)

    if model.tokenizer_engine == "tiktoken":
        encoding_name = resolve_encoding(model_id, model.tokenizer)
        try:
            import tiktoken

            enc = tiktoken.get_encoding(encoding_name)
            return enc.encode(text)
        except Exception:
            logger.warning("tiktoken tokenize failed for %r", model_id, exc_info=True)
            return None

    if model.tokenizer_engine == "transformers" and model.hf_repo:
        tokenizer = _get_cached_transformers_tokenizer(model.hf_repo)
        if tokenizer is not None:
            try:
                return tokenizer.encode(text)  # type: ignore[union-attr]
            except Exception:
                logger.warning(
                    "transformers tokenize failed for %r", model_id, exc_info=True
                )
                return None

    # Heuristic or unsupported — return None
    return None
