"""Simulation type definitions for agent loop modeling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal

from vibecost.types.scan import ContentProfile


ReasoningProfile = Literal["LIGHT", "STANDARD", "DEEP", "MAXIMUM"]

THINKING_RATIOS: Dict[ReasoningProfile, float] = {
    "LIGHT": 0.5,
    "STANDARD": 2.0,
    "DEEP": 5.0,
    "MAXIMUM": 12.0,
}


@dataclass
class AssembledContext:
    """Full assembled prompt context ready for simulation."""
    system_prompt_text: str = ""
    system_prompt_tokens: int = 0
    file_context_tokens: int = 0
    conversation_tokens: int = 0
    tool_result_tokens: int = 0
    overhead_tokens: int = 0
    total_tokens: int = 0
    content_profile: ContentProfile | None = None


@dataclass
class LoopResult:
    """Result of a single agent loop iteration."""
    n: int
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    billed_output_tokens: int
    cumulative_context: int


@dataclass
class SimulationResult:
    """Complete simulation result across all loops."""
    model_id: str
    loops: int
    base_context_tokens: int
    total_input_tokens: int
    total_output_tokens: int
    total_billed_tokens: int
    thinking_tokens: int
    loop_breakdown: List[LoopResult] = field(default_factory=list)
    max_safe_loops: int = 0


@dataclass
class SimParams:
    """Parameters for the simulation engine."""
    model_id: str
    base_tokens: int
    output_estimate: int
    loops: int
    avg_tool_result_tokens: int = 512
    per_loop_overhead: int = 4
    thinking_ratio: float = 0.0
    max_thinking_tokens: int = 0
    is_reasoning: bool = False
    context_window: int = 128000
