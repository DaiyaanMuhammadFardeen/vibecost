"""Cost calculator — compute full cost breakdowns from simulation results."""

from __future__ import annotations

from vibecost.types.simulation import SimulationResult
from vibecost.types.cost import CostBreakdown
from vibecost.types.model import Model
from vibecost.costs.pressure_model import compute_pressure
from vibecost.simulation.cache_calculator import (
    partition_cache_tokens,
    calculate_cache_savings,
)
from vibecost.simulation.agent_loop import calculate_max_safe_loops


def compute_costs(
    sim_result: SimulationResult,
    model: Model,
) -> CostBreakdown:
    """Compute a full cost breakdown from a simulation result.

    Handles both cached and non-cached pricing models:
    - If model supports prompt caching, cache costs are calculated
      using cache-write (loop 0) and cache-read (loops 1+) rates.
    - If no caching, all input tokens are billed at the input rate.
    - Output tokens are always billed at the output rate.

    Pressure level is computed from the last loop's cumulative context.

    Args:
        sim_result: The simulation result with per-loop breakdown.
        model: The model configuration including pricing and caching support.

    Returns:
        A fully populated CostBreakdown.
    """
    total_input = sim_result.total_input_tokens
    total_output = sim_result.total_output_tokens
    total_billed = sim_result.total_billed_tokens
    thinking = sim_result.thinking_tokens

    # Per-million to per-token rates
    input_rate = model.pricing.input_per_million / 1_000_000
    output_rate = model.pricing.output_per_million / 1_000_000

    # Determine last loop's cumulative context for pressure
    last_cumulative = 0
    if sim_result.loop_breakdown:
        last_cumulative = sim_result.loop_breakdown[-1].cumulative_context

    pressure_level, pressure_ratio = compute_pressure(
        last_cumulative, model.context_window
    )

    # Max safe loops
    max_safe = calculate_max_safe_loops(
        base_tokens=sim_result.base_context_tokens,
        output_estimate=(
            sim_result.loop_breakdown[0].output_tokens
            if sim_result.loop_breakdown
            else 0
        ),
        avg_tool_result_tokens=512,  # default estimate
        per_loop_overhead=model.per_loop_overhead,
        context_window=model.context_window,
    )

    # Caching logic
    if model.supports_prompt_caching and model.pricing.cache_write_per_million is not None:
        cacheable, dynamic = partition_cache_tokens(
            base_tokens=sim_result.base_context_tokens,
            output_tokens=(
                sim_result.loop_breakdown[0].output_tokens
                if sim_result.loop_breakdown
                else 0
            ),
            loops=sim_result.loops,
        )

        # Calculate cached costs
        cache_write_rate = model.pricing.cache_write_per_million / 1_000_000
        cache_read_rate = (
            model.pricing.cache_read_per_million or model.pricing.input_per_million
        ) / 1_000_000

        # Loop 0: cache write
        loop0_cache_write_cost = cacheable * cache_write_rate
        loop0_dynamic_cost = dynamic * input_rate

        # Loops 1+: cache read
        loops_remaining = max(0, sim_result.loops - 1)
        subsequent_cache_read_cost = cacheable * cache_read_rate * loops_remaining
        subsequent_dynamic_cost = dynamic * input_rate

        cache_write_cost = loop0_cache_write_cost
        cache_read_cost = subsequent_cache_read_cost

        cached_input_cost = (
            loop0_cache_write_cost
            + loop0_dynamic_cost
            + subsequent_cache_read_cost
            + subsequent_dynamic_cost
        )

        # Output cost
        output_cost = total_output * output_rate

        total_cost = cached_input_cost + output_cost

        # No-cache baseline
        total_input_across_loops = (
            sim_result.base_context_tokens * sim_result.loops + dynamic
        )
        no_cache_baseline = total_input_across_loops * input_rate + total_output * output_rate

        cache_savings = no_cache_baseline - total_cost

        # Adjust cost components for display
        input_cost = cached_input_cost
    else:
        # No caching: all input at input rate
        input_cost = total_input * input_rate
        output_cost = total_output * output_rate
        total_cost = input_cost + output_cost
        cache_write_cost = 0.0
        cache_read_cost = 0.0
        cacheable = 0
        dynamic = 0
        no_cache_baseline = total_cost
        cache_savings = 0.0

    return CostBreakdown(
        model_id=model.id,
        display_name=model.display_name,
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        thinking_tokens=thinking,
        cacheable_tokens=cacheable,
        dynamic_tokens=dynamic,
        input_cost=input_cost,
        output_cost=output_cost,
        cache_write_cost=cache_write_cost,
        cache_read_cost=cache_read_cost,
        total_cost=total_cost,
        cache_savings=cache_savings,
        no_cache_baseline=no_cache_baseline,
        context_window=model.context_window,
        pressure_level=pressure_level,
        pressure_ratio=pressure_ratio,
        max_safe_loops=max_safe,
    )
