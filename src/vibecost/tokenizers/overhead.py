"""Chat-format and tool-result token overhead calculations.

When constructing prompts for chat-based LLMs, structural tokens (message
delimiters, tool call markers, priming tokens) add overhead beyond the raw
content.  This module provides helpers to estimate those costs.
"""

from __future__ import annotations

from vibecost.types.model import AnthropicChatOverhead, Model, OpenAIChatOverhead


def get_chat_overhead(
    model: Model,
    num_files: int = 0,
    num_messages: int = 2,
    num_tool_calls: int = 0,
    num_tool_results: int = 0,
) -> int:
    """Estimate structural chat-format token overhead for a *model*.

    Args:
        model: The model configuration (may carry ``chat_format_overhead``).
        num_files: Number of attached files / documents.
        num_messages: Number of messages in the conversation.
        num_tool_calls: Number of tool invocation blocks.
        num_tool_results: Number of tool result blocks.

    Returns:
        Estimated overhead token count.
    """
    overhead = model.chat_format_overhead
    if overhead is None:
        # Generic fallback
        return num_files * 8 + 8

    base: int = 0

    if isinstance(overhead, OpenAIChatOverhead):
        # per-message, per-tool-call, priming
        base += num_messages * overhead.per_message
        base += num_tool_calls * overhead.per_tool_call
        base += overhead.priming_tokens
        # files: each file adds roughly 8 tokens for the file header/metadata
        base += num_files * 8

    elif isinstance(overhead, AnthropicChatOverhead):
        base += num_messages * overhead.per_message
        base += num_tool_calls * overhead.per_tool_use_block
        base += num_tool_results * overhead.per_tool_result_block
        base += num_files * 8

    else:
        # GenericChatOverhead or unknown
        base += num_messages * overhead.per_message  # type: ignore[union-attr]
        base += num_tool_calls * overhead.per_tool_call  # type: ignore[union-attr]
        base += getattr(overhead, "priming_tokens", 0)
        base += num_files * 8

    return base


def estimate_tool_result_tokens(
    model: Model,
    avg_result_size: int = 512,
    num_tool_calls: int = 1,
) -> int:
    """Estimate token overhead for tool result content.

    Args:
        model: The model configuration.
        avg_result_size: Estimated average size (in tokens) of each tool result.
        num_tool_calls: Number of tool calls whose results are included.

    Returns:
        Estimated token count for tool result blocks.
    """
    overhead = model.chat_format_overhead
    if overhead is None:
        return avg_result_size * num_tool_calls

    if isinstance(overhead, AnthropicChatOverhead):
        per_result = overhead.per_tool_result_block
    elif isinstance(overhead, OpenAIChatOverhead):
        per_result = overhead.per_tool_call
    else:
        per_result = getattr(overhead, "per_tool_call", 8)

    return avg_result_size * num_tool_calls + per_result * num_tool_calls
