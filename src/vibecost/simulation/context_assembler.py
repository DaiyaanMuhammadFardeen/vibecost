"""Context assembly — build a full prompt context from scan results."""

from __future__ import annotations

from vibecost.types.scan import FileMap, ContentProfile, ScanResult
from vibecost.types.simulation import AssembledContext
from vibecost.types.model import Model, ChatFormatOverhead
from vibecost.tokenizers.dispatch import count_tokens


def _get_chat_overhead(model: Model | None, num_files: int) -> int:
    """Calculate chat format overhead tokens for a given model and file count.

    Falls back to a generic estimate when no model is provided.
    """
    if model is None or model.chat_format_overhead is None:
        return num_files * 8 + 8

    overhead: ChatFormatOverhead = model.chat_format_overhead
    base = 0
    if hasattr(overhead, "priming_tokens"):
        base += getattr(overhead, "priming_tokens", 0)
    base += getattr(overhead, "per_message", 4) * (1 + num_files)

    if overhead.type == "anthropic":
        base += getattr(overhead, "per_tool_use_block", 8) * num_files
        base += getattr(overhead, "cache_control_overhead", 4)
        base += getattr(overhead, "thinking_prefix", 1)
    elif overhead.type == "openai":
        base += getattr(overhead, "per_tool_call", 7) * num_files
    else:  # generic
        base += getattr(overhead, "per_tool_call", 8) * num_files

    return base


def _aggregate_content_profile(scan_result: ScanResult) -> ContentProfile:
    """Aggregate content profiles from all file entries into a single profile."""
    aggregated = ContentProfile()
    total_chars = 0

    for entry in scan_result.file_map.entries.values():
        profile = entry.profile
        if profile is None:
            continue
        aggregated.english_chars += profile.english_chars
        aggregated.code_chars += profile.code_chars
        aggregated.cjk_chars += profile.cjk_chars
        aggregated.json_chars += profile.json_chars
        aggregated.other_chars += profile.other_chars
        total_chars += profile.total_chars

    aggregated.total_chars = total_chars
    if total_chars > 0:
        aggregated.english_ratio = aggregated.english_chars / total_chars
        aggregated.code_ratio = aggregated.code_chars / total_chars
        aggregated.cjk_ratio = aggregated.cjk_chars / total_chars
        aggregated.json_ratio = aggregated.json_chars / total_chars

    return aggregated


def assemble_context(
    scan_result: ScanResult,
    system_prompt: str = "",
    model: Model | None = None,
) -> AssembledContext:
    """Assemble a full prompt context from a scan result.

    Builds the complete context including system prompt, file context
    (with XML wrapping), conversation placeholder, and estimated overhead.

    Args:
        scan_result: The directory scan result containing file entries.
        system_prompt: Optional system prompt. Defaults to a standard
            assistant prompt if empty.
        model: Optional model configuration for overhead calculation.

    Returns:
        An AssembledContext with detailed token breakdown.
    """
    # Default system prompt
    if not system_prompt:
        system_prompt = "You are a helpful AI assistant."

    # Count system prompt tokens
    model_id = model.id if model else "gpt-4o"
    system_prompt_tokens = count_tokens(system_prompt, model_id)

    # Build file context string
    file_context_parts: list[str] = []
    for entry in scan_result.file_map.entries.values():
        file_path = entry.relative_path
        # We don't have the raw content here; we reconstruct from
        # the file entry. The actual content is used during scanning.
        # For context assembly we work with what we have.
        file_context_parts.append(f'<file path="{file_path}">\n')
        # Content is not stored in FileEntry — we estimate based on char count
        # by approximating ~4 chars per token
        estimated_content_length = entry.tokens * 4
        # This is a placeholder; downstream modules will use the token
        # count directly. We store the wrapping tokens.
        file_context_parts.append("</file>")

    # For token counting, we build representative strings
    # File entry tokens: wrapping XML + content tokens
    file_context_tokens = 0
    for entry in scan_result.file_map.entries.values():
        # Opening tag: <file path="...">\n
        opening = f'<file path="{entry.relative_path}">\n'
        closing = "</file>"
        file_context_tokens += count_tokens(opening + closing, model_id) + entry.tokens

    # Conversation tokens: placeholder (no chat history in current flow)
    conversation_tokens = 0

    # Overhead tokens
    num_files = scan_result.file_map.total_files
    overhead_tokens = (
        _get_chat_overhead(model, num_files) if model else num_files * 8 + 8
    )

    # Total
    total_tokens = (
        system_prompt_tokens
        + file_context_tokens
        + conversation_tokens
        + overhead_tokens
    )

    # Aggregate content profile
    content_profile = _aggregate_content_profile(scan_result)

    return AssembledContext(
        system_prompt_text=system_prompt,
        system_prompt_tokens=system_prompt_tokens,
        file_context_tokens=file_context_tokens,
        conversation_tokens=conversation_tokens,
        tool_result_tokens=0,
        overhead_tokens=overhead_tokens,
        total_tokens=total_tokens,
        content_profile=content_profile,
    )
