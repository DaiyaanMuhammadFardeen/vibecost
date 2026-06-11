"""Tokenizer module — token counting, calibration, and overhead estimation.

Public API
----------
- ``count_tokens`` — main entry point for counting tokens.
- ``tokenize`` — return token IDs (when supported).
- ``apply_calibration`` — content-profile calibration adjustment.
- ``get_chat_overhead`` — structural chat-format token overhead.
- ``estimate_tool_result_tokens`` — tool-result token cost estimation.
"""

from vibecost.tokenizers.calibration import apply_calibration
from vibecost.tokenizers.dispatch import count_tokens, tokenize
from vibecost.tokenizers.overhead import estimate_tool_result_tokens, get_chat_overhead

__all__ = [
    "apply_calibration",
    "count_tokens",
    "estimate_tool_result_tokens",
    "get_chat_overhead",
    "tokenize",
]
