"""Model registry — loads model definitions from the JSON data file.

Provides ``load_model()`` used by dispatch to resolve ``model_id`` -> ``Model``.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

from vibecost.types.model import (
    AnthropicChatOverhead,
    CalibrationFactor,
    ChatFormatOverhead,
    GenericChatOverhead,
    Model,
    ModelDefinition,
    OpenAIChatOverhead,
    Pricing,
    ReasoningDefaults,
    TokenizerEngine,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_models_path() -> str:
    """Return the absolute path to ``data/models.json`` relative to the package root."""
    return os.path.join(
        os.path.dirname(__file__),
        "..", "..", "..",
        "data", "models.json",
    )


def _parse_calibration_factor(data: dict[str, Any] | None) -> CalibrationFactor | None:
    """Deserialise a ``CalibrationFactor`` from a JSON dict or ``None``."""
    if data is None:
        return None
    return CalibrationFactor(
        english=data.get("english", 1.0),
        code=data.get("code", 1.0),
        cjk=data.get("cjk", 1.0),
        json=data.get("json", 1.0),
    )


def _parse_reasoning_defaults(data: dict[str, Any] | None) -> ReasoningDefaults | None:
    """Deserialise a ``ReasoningDefaults`` from a JSON dict or ``None``."""
    if data is None:
        return None
    return ReasoningDefaults(
        default_profile=data.get("default_profile", "standard"),
        thinking_ratio=data.get("thinking_ratio", 2.0),
        max_thinking_tokens=data.get("max_thinking_tokens", 32768),
    )


def _parse_chat_format_overhead(data: dict[str, Any] | None) -> ChatFormatOverhead | None:
    """Deserialise a ``ChatFormatOverhead`` variant from a JSON dict or ``None``."""
    if data is None:
        return None

    overhead_type = data.get("type", "generic")

    if overhead_type == "openai":
        return OpenAIChatOverhead(
            type="openai",
            per_message=data.get("per_message", 4),
            per_name=data.get("per_name", -1),
            per_tool_call=data.get("per_tool_call", 7),
            priming_tokens=data.get("priming_tokens", 2),
        )
    elif overhead_type == "anthropic":
        return AnthropicChatOverhead(
            type="anthropic",
            per_message=data.get("per_message", 3),
            per_tool_use_block=data.get("per_tool_use_block", 8),
            per_tool_result_block=data.get("per_tool_result_block", 3),
            cache_control_overhead=data.get("cache_control_overhead", 4),
            thinking_prefix=data.get("thinking_prefix", 1),
        )
    else:
        return GenericChatOverhead(
            type="generic",
            per_message=data.get("per_message", 4),
            per_tool_call=data.get("per_tool_call", 8),
            priming_tokens=data.get("priming_tokens", 2),
        )


def _dict_to_model_definition(entry: dict[str, Any]) -> ModelDefinition:
    """Convert a raw JSON dictionary into a ``ModelDefinition``."""
    return ModelDefinition(
        id=entry["id"],
        provider=entry["provider"],
        display_name=entry["display_name"],
        tokenizer=entry["tokenizer"],
        tokenizer_engine=entry["tokenizer_engine"],
        context_window=entry["context_window"],
        max_output=entry["max_output"],
        input_per_million=entry["input_per_million"],
        output_per_million=entry["output_per_million"],
        cache_read_per_million=entry.get("cache_read_per_million"),
        cache_write_per_million=entry.get("cache_write_per_million"),
        calibration_factor=_parse_calibration_factor(entry.get("calibration_factor")),
        supports_prompt_caching=entry.get("supports_prompt_caching", False),
        supports_tool_use=entry.get("supports_tool_use", True),
        is_reasoning=entry.get("is_reasoning", False),
        supports_extended_thinking=entry.get("supports_extended_thinking", False),
        reasoning_defaults=_parse_reasoning_defaults(entry.get("reasoning_defaults")),
        chat_format_overhead=_parse_chat_format_overhead(entry.get("chat_format_overhead")),
        per_loop_overhead=entry.get("per_loop_overhead", 4),
        hf_repo=entry.get("hf_repo"),
        notes=entry.get("notes", ""),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_models() -> dict[str, Model]:
    """Load **all** model definitions from the data file.

    Returns a dictionary mapping ``model_id`` -> ``Model``.
    The result is cached — subsequent calls are O(1).
    """
    path = _get_models_path()
    with open(path, "r", encoding="utf-8") as fh:
        raw: list[dict[str, Any]] = json.load(fh)

    models: dict[str, Model] = {}
    for entry in raw:
        definition = _dict_to_model_definition(entry)
        models[definition.id] = definition.to_model()

    return models


def load_model(model_id: str) -> Model:
    """Load a single ``Model`` by its identifier.

    Raises
    ------
    KeyError
        If *model_id* is not found in the data file.
    """
    models = load_models()
    try:
        return models[model_id]
    except KeyError:
        raise KeyError(
            f"Unknown model '{model_id}'. "
            f"Available models: {', '.join(sorted(models))}"
        ) from None


def get_models_by_provider(provider: str | None = None) -> dict[str, list[Model]]:
    """Return models grouped by provider.

    Parameters
    ----------
    provider
        If given, only return the group for this provider.

    Returns
    -------
    dict[str, list[Model]]
        Provider -> list of models, sorted by ``context_window`` descending.
    """
    models = load_models()

    by_provider: dict[str, list[Model]] = {}
    for m in models.values():
        by_provider.setdefault(m.provider, []).append(m)

    # Sort each group by context_window descending
    for prov in by_provider:
        by_provider[prov].sort(key=lambda x: x.context_window, reverse=True)

    if provider is not None:
        return {provider: by_provider.get(provider, [])}

    return by_provider


def get_all_model_ids() -> list[str]:
    """Return a sorted list of all known model IDs."""
    return sorted(load_models().keys())
