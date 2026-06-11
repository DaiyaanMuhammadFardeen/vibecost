"""Main prompt prediction orchestrator.

Combines file prediction, MCP tool loading, and cost estimation into a
single pipeline producing a ``PromptPrediction``.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any

from vibecost.types.model import Model
from vibecost.types.prompt import (
    PredictedCall,
    PredictedFile,
    PromptPrediction,
)
from vibecost.types.scan import ScanResult

from vibecost.prompt.file_predictor import predict_files, predict_read_calls
from vibecost.prompt.mcp_tools import load_mcp_tools, predict_tool_calls

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Token estimation helpers
# ---------------------------------------------------------------------------

# Rough token / character ratio (conservative – ~4 chars per token)
_CHARS_PER_TOKEN = 4.0

# Base output-token estimates per task category
_BASE_OUTPUT_TOKENS = 500
_EDIT_OUTPUT_PER_FILE = 200
_CREATE_OUTPUT_PER_FILE = 300
_SEARCH_OUTPUT_TOKENS = 300
_EXEC_OUTPUT_TOKENS = 400
_THINK_OUTPUT_TOKENS = 256


def _count_tokens(text: str) -> int:
    """Approximate token count using a simple char-based heuristic."""
    return max(1, math.ceil(len(text) / _CHARS_PER_TOKEN))


def _serialize_tool_defs_for_token_estimation(
    tools: dict[str, Any],
) -> str:
    """Produce a compact JSON string of tool definitions for token estimation."""
    serializable: list[dict[str, Any]] = []
    for name, tool in tools.items():
        entry: dict[str, Any] = {
            "name": getattr(tool, "name", name),
            "description": getattr(tool, "description", ""),
        }
        params = getattr(tool, "parameters", [])
        if params:
            entry["parameters"] = [
                {
                    "name": getattr(p, "name", ""),
                    "type": getattr(p, "type", "string"),
                }
                for p in params
            ]
        serializable.append(entry)
    return json.dumps(serializable, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Estimation functions
# ---------------------------------------------------------------------------


def estimate_output_tokens(
    query: str,
    predicted_files: list[PredictedFile],
    predicted_calls: list[PredictedCall],
) -> int:
    """Estimate the number of output tokens the AI will produce.

    Starts with a base of 500 tokens and adds per-category overhead.
    """
    total = _BASE_OUTPUT_TOKENS
    query_lower = query.lower()

    # Per-call estimation
    edit_count = 0
    create_count = 0
    search_count = 0
    exec_count = 0
    think_count = 0

    for call in predicted_calls:
        name = call.tool_name
        if name == "edit_file":
            edit_count += 1
        elif name == "write_file":
            create_count += 1
        elif name == "grep_search":
            search_count += 1
        elif name == "execute_command":
            exec_count += 1
        elif name == "think":
            think_count += 1
        # read_file calls contribute via result_tokens

    total += edit_count * _EDIT_OUTPUT_PER_FILE
    total += create_count * _CREATE_OUTPUT_PER_FILE
    total += search_count * _SEARCH_OUTPUT_TOKENS
    total += exec_count * _EXEC_OUTPUT_TOKENS
    total += think_count * _THINK_OUTPUT_TOKENS

    # Add estimated result tokens from each call
    for call in predicted_calls:
        total += call.result_tokens

    # If the query mentions editing but has no edit_file call, add extra
    if any(kw in query_lower for kw in ("edit", "change", "update", "fix", "modify")):
        if edit_count == 0:
            total += _EDIT_OUTPUT_PER_FILE * max(1, len(predicted_files))

    # If the query mentions creation but has no write_file call
    if any(kw in query_lower for kw in ("create", "new", "generate")):
        if create_count == 0:
            total += _CREATE_OUTPUT_PER_FILE

    # Add overhead for each predicted file being read
    total += len(predicted_files) * 50  # small overhead per file

    return total


def estimate_cost(
    model: Model,
    input_tokens: int,
    output_tokens: int,
    thinking_tokens: int,
) -> float:
    """Estimate the dollar cost for the predicted token usage.

    Uses the model's pricing information.  Thinking tokens are billed at
    the output rate.
    """
    input_cost = (input_tokens / 1_000_000.0) * model.pricing.input_per_million
    total_output = output_tokens + thinking_tokens
    output_cost = (total_output / 1_000_000.0) * model.pricing.output_per_million
    return round(input_cost + output_cost, 6)


# ---------------------------------------------------------------------------
# Main prediction pipeline
# ---------------------------------------------------------------------------


def predict_prompt(
    query: str,
    scan_result: ScanResult,
    model: Model,
    mcp_tools_path: str | None = None,
    max_files: int = 10,
    max_calls: int = 8,
    reasoning_profile: str = "standard",
) -> PromptPrediction:
    """Run the full prompt prediction pipeline.

    Parameters
    ----------
    query : str
        The user's prompt / query to predict for.
    scan_result : ScanResult
        The directory scan result with file listings and token counts.
    model : Model
        The target model configuration including pricing.
    mcp_tools_path : str | None
        Optional path to a JSON or Python file defining extra MCP tools.
    max_files : int
        Maximum number of files to include in the prediction (default 10).
    max_calls : int
        Maximum number of tool calls to include (default 8).
    reasoning_profile : str
        Reasoning profile name (``"light"``, ``"standard"``, ``"deep"``,
        ``"maximum"``).  Only used for reasoning models.

    Returns
    -------
    PromptPrediction
        The complete prediction result.
    """
    # --- Step 1: Predict relevant files ---
    predicted_files = predict_files(query, scan_result, max_files=max_files)

    # --- Step 2: Load MCP tools ---
    tools = load_mcp_tools(mcp_tools_path)

    # --- Step 3: Predict tool calls ---
    read_calls = predict_read_calls(predicted_files, max_calls=max_calls)
    predicted_calls = predict_tool_calls(query, read_calls, tools)

    # Deduplicate and limit calls
    seen_names: set[str] = set()
    unique_calls: list[PredictedCall] = []
    for call in predicted_calls:
        # Keep the first occurrence of each tool name (maintains priority order)
        if call.tool_name not in seen_names:
            seen_names.add(call.tool_name)
            unique_calls.append(call)
        if len(unique_calls) >= max_calls:
            break
    predicted_calls = unique_calls

    # --- Step 4: Token calculations ---
    # 4a. Query tokens
    query_tokens = _count_tokens(query)

    # 4b. File context tokens (sum of predicted files' actual token counts)
    file_context_tokens = sum(
        pf.tokens for pf in predicted_files if pf.tokens > 0
    )

    # 4c. Tool definition tokens (approximate via serialization)
    tool_def_str = _serialize_tool_defs_for_token_estimation(tools)
    tool_definition_tokens = _count_tokens(tool_def_str)

    total_input_tokens = (
        query_tokens + file_context_tokens + tool_definition_tokens
    )

    # 4d. Output tokens
    total_output_tokens = estimate_output_tokens(
        query, predicted_files, predicted_calls
    )

    # 4e. Thinking tokens (only for reasoning models)
    thinking_tokens = 0
    if model.is_reasoning or model.supports_extended_thinking:
        thinking_ratio = 2.0  # default
        if model.reasoning_defaults is not None:
            # Map profile names to ratios
            profile_ratios = {
                "light": 1.0,
                "standard": model.reasoning_defaults.thinking_ratio,
                "deep": 3.0,
                "maximum": 4.0,
            }
            thinking_ratio = profile_ratios.get(
                reasoning_profile, model.reasoning_defaults.thinking_ratio
            )
        thinking_tokens = min(
            int(total_output_tokens * thinking_ratio),
            model.reasoning_defaults.max_thinking_tokens
            if model.reasoning_defaults
            else 32768,
        )

    # --- Step 5: Cost estimate ---
    estimated_cost = estimate_cost(
        model, total_input_tokens, total_output_tokens, thinking_tokens
    )

    return PromptPrediction(
        query=query,
        model_id=model.id,
        reasoning_profile=reasoning_profile,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        thinking_tokens=thinking_tokens,
        predicted_files=predicted_files,
        predicted_calls=predicted_calls,
        estimated_cost=estimated_cost,
    )
