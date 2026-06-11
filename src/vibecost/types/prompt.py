"""Type definitions for the prompt prediction module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class PredictedFile:
    """A file predicted to be needed by the AI."""
    relative_path: str
    relevance_score: float  # 0.0 to 1.0
    reason: str = ""
    tokens: int = 0
    content_preview: str = ""


@dataclass
class MCPToolParam:
    """A parameter for an MCP tool definition."""
    name: str
    type: str  # string, number, boolean, array, object
    description: str = ""
    required: bool = False


@dataclass
class MCPToolDef:
    """Definition of an MCP tool available to the AI."""
    name: str
    description: str
    parameters: List[MCPToolParam] = field(default_factory=list)
    is_builtin: bool = True


@dataclass
class PredictedCall:
    """A predicted MCP tool call or file read by the AI."""
    tool_name: str
    arguments: Dict[str, str] = field(default_factory=dict)
    result_tokens: int = 512


@dataclass
class PromptPrediction:
    """Complete prediction result for a prompt query."""
    query: str
    model_id: str
    reasoning_profile: str = "standard"
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    thinking_tokens: int = 0
    predicted_files: List[PredictedFile] = field(default_factory=list)
    predicted_calls: List[PredictedCall] = field(default_factory=list)
    estimated_cost: float = 0.0
