"""Cache token partitioning and savings calculation for prompt caching."""

from __future__ import annotations

from vibecost.types.model import Pricing


def partition_cache_tokens(
    base_tokens: int,
    output_tokens: int,
    loops: int,
) -> tuple[int, int]:
    """Partition tokens into cacheable (static) and dynamic portions.

    Cacheable tokens are the base context (system prompt + file context)
    that remains static across all loops.

    Dynamic tokens represent the quadratic growth from repeatedly
    appending prior outputs to the context.

    The dynamic portion is calculated as:
        output_tokens * loops * (loops - 1) // 2

    This represents the sum of all prior outputs added to each
    loop's context beyond the first.

    Args:
        base_tokens: Static base context tokens (system + files).
        output_tokens: Output tokens generated per loop.
        loops: Number of agent loops.

    Returns:
        Tuple of (cacheable_tokens, dynamic_tokens).
    """
    cacheable = base_tokens
    # Quadratic growth: sum_{i=1}^{loops-1} (output * i) = output * loops * (loops - 1) / 2
    dynamic = output_tokens * loops * (loops - 1) // 2
    return (cacheable, dynamic)


def calculate_cache_savings(
    model_id: str,
    base_tokens: int,
    total_output_tokens: int,
    loops: int,
    pricing: Pricing,
) -> tuple[float, float, float]:
    """Calculate cost with prompt caching vs no-cache baseline.

    With prompt caching:
    - Loop 0: cacheable tokens at cache-write rate, dynamic tokens at input rate
    - Loops 1+: cacheable tokens at cache-read rate, dynamic tokens at input rate

    Without caching (baseline):
    - All tokens at full input rate

    Args:
        model_id: Model identifier (unused, for interface consistency).
        base_tokens: Static base context tokens.
        total_output_tokens: Total output tokens across all loops.
        loops: Number of agent loops.
        pricing: Model pricing with cache_read/write_per_million rates.

    Returns:
        Tuple of (cached_cost, no_cache_baseline, savings).
        Savings = no_cache_baseline - cached_cost.
    """
    # Partition tokens
    cacheable, dynamic = partition_cache_tokens(base_tokens, total_output_tokens, loops)

    # Convert per-million rates to per-token
    input_rate = pricing.input_per_million / 1_000_000
    cache_write_rate = (pricing.cache_write_per_million or pricing.input_per_million) / 1_000_000
    cache_read_rate = (pricing.cache_read_per_million or pricing.input_per_million) / 1_000_000

    # Loop 0: cache write pricing for cacheable portion
    loop0_cacheable_cost = cacheable * cache_write_rate
    loop0_dynamic_cost = dynamic * input_rate

    # Loops 1+: cache read pricing for cacheable portion
    # (cacheable is read from cache in subsequent loops)
    loops_remaining = max(0, loops - 1)
    subsequent_cacheable_cost = cacheable * cache_read_rate * loops_remaining
    subsequent_dynamic_cost = dynamic * input_rate

    # Total cached cost (only first loop writes to cache, rest reads)
    cached_cost = (
        loop0_cacheable_cost
        + loop0_dynamic_cost
        + subsequent_cacheable_cost
        + subsequent_dynamic_cost
    )

    # No-cache baseline: all input tokens at full input rate
    # Total input tokens across all loops = base_tokens * loops + dynamic_tokens
    total_input_across_loops = base_tokens * loops + dynamic
    no_cache_baseline = total_input_across_loops * input_rate

    savings = no_cache_baseline - cached_cost

    return (cached_cost, no_cache_baseline, savings)
