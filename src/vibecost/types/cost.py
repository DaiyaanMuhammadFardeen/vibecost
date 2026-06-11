"""Cost-related type definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal


PressureLevel = Literal["SAFE", "ELEVATED", "WARNING", "CRITICAL", "OVERFLOW"]


@dataclass
class CostBreakdown:
    """Full cost breakdown for a single model simulation."""
    model_id: str
    display_name: str
    total_input_tokens: int
    total_output_tokens: int
    thinking_tokens: int
    cacheable_tokens: int
    dynamic_tokens: int
    input_cost: float
    output_cost: float
    cache_write_cost: float
    cache_read_cost: float
    total_cost: float
    cache_savings: float
    no_cache_baseline: float
    context_window: int
    pressure_level: PressureLevel
    pressure_ratio: float
    max_safe_loops: int


@dataclass
class ComparisonRow:
    """A single row in a multi-model comparison."""
    model_id: str
    display_name: str
    provider: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    billed_output_tokens: int
    context_ratio: float
    pressure_level: PressureLevel
    total_cost: float
    is_best_value: bool = False


@dataclass
class ComparisonResult:
    """Complete multi-model comparison."""
    directory: str
    output_estimate: int
    rows: List[ComparisonRow] = field(default_factory=list)
