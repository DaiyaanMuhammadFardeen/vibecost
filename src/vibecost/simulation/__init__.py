"""Simulation module — agent loop modeling and context assembly."""

from vibecost.simulation.context_assembler import assemble_context
from vibecost.simulation.agent_loop import (
    simulate_agent_loops,
    calculate_thinking_tokens,
    calculate_max_safe_loops,
)
from vibecost.simulation.reasoning_estimator import infer_reasoning_profile
from vibecost.simulation.cache_calculator import (
    partition_cache_tokens,
    calculate_cache_savings,
)

__all__ = [
    "assemble_context",
    "simulate_agent_loops",
    "infer_reasoning_profile",
    "calculate_thinking_tokens",
    "partition_cache_tokens",
    "calculate_cache_savings",
    "calculate_max_safe_loops",
]
