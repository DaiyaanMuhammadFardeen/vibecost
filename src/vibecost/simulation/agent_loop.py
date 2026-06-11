"""Agent loop simulation — models iterative LLM call patterns."""

from __future__ import annotations

from vibecost.types.simulation import (
    SimParams,
    SimulationResult,
    LoopResult,
)


def calculate_thinking_tokens(
    input_tokens: int,
    ratio: float,
    max_tokens: int,
) -> int:
    """Calculate estimated thinking tokens for a reasoning model.

    Thinking tokens are estimated as a ratio of the input tokens,
    capped by an optional maximum.

    Args:
        input_tokens: Input token count for this loop.
        ratio: Thinking-to-input ratio (e.g., 2.0 means 2x input).
        max_tokens: Maximum allowed thinking tokens (0 = unlimited).

    Returns:
        Estimated thinking token count.
    """
    if ratio <= 0:
        return 0
    raw = round(input_tokens * ratio)
    if max_tokens > 0:
        return min(raw, max_tokens)
    return raw


def calculate_max_safe_loops(
    base_tokens: int,
    output_estimate: int,
    avg_tool_result_tokens: int,
    per_loop_overhead: int,
    context_window: int,
) -> int:
    """Calculate the maximum number of safe agent loops before exceeding
    90% of the context window.

    Each loop adds output + tool_result tokens to the cumulative context.
    The threshold is 90% of context_window to leave headroom.

    Args:
        base_tokens: Initial context tokens (system prompt + files).
        output_estimate: Expected output tokens per loop.
        avg_tool_result_tokens: Average tool result tokens returned per loop.
        per_loop_overhead: Per-loop overhead tokens.
        context_window: Model's maximum context window.

    Returns:
        Maximum safe loops before hitting the threshold.
    """
    threshold = int(context_window * 0.9)
    growth_per_loop = output_estimate + avg_tool_result_tokens + per_loop_overhead

    safe_loops = 0
    cumulative = base_tokens
    while safe_loops < 1000:  # sanity cap
        cumulative += growth_per_loop
        if cumulative >= threshold:
            break
        safe_loops += 1

    return safe_loops


def simulate_agent_loops(params: SimParams) -> SimulationResult:
    """Simulate N agent loops with cumulative context growth.

    Each loop feeds the previous output back into context, growing the
    input for subsequent calls. Thinking tokens are added for reasoning
    models.

    The cumulative context formula:
        Loop 0: context = base_tokens + output + avg_tool_result_tokens
        Loop N: context = base_tokens + N * (output + avg_tool_result_tokens)

    Args:
        params: Simulation parameters including base tokens, output
            estimate, loop count, thinking ratio, and context window.

    Returns:
        SimulationResult with per-loop breakdown and aggregate metrics.
    """
    loop_breakdown: list[LoopResult] = []
    total_input_tokens = 0
    total_output_tokens = 0
    total_billed_tokens = 0
    total_thinking_tokens = 0

    growth_per_loop = (
        params.output_estimate
        + params.avg_tool_result_tokens
        + params.per_loop_overhead
    )

    for n in range(params.loops):
        # Input for this loop = base_tokens + cumulative context from prior loops
        if n == 0:
            input_tokens = params.base_tokens
        else:
            input_tokens = params.base_tokens + n * growth_per_loop

        output_tokens = params.output_estimate

        # Thinking tokens (only for reasoning models)
        thinking_input = input_tokens if params.is_reasoning else 0
        thinking_tokens = calculate_thinking_tokens(
            input_tokens=thinking_input,
            ratio=params.thinking_ratio,
            max_tokens=params.max_thinking_tokens,
        )

        billed_output_tokens = output_tokens + thinking_tokens

        # Cumulative context after this loop
        cumulative_context = params.base_tokens + (n + 1) * growth_per_loop

        loop_breakdown.append(
            LoopResult(
                n=n,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                thinking_tokens=thinking_tokens,
                billed_output_tokens=billed_output_tokens,
                cumulative_context=cumulative_context,
            )
        )

        total_input_tokens += input_tokens
        total_output_tokens += output_tokens
        total_billed_tokens += billed_output_tokens
        total_thinking_tokens += thinking_tokens

    # Calculate max safe loops
    max_safe_loops = calculate_max_safe_loops(
        base_tokens=params.base_tokens,
        output_estimate=params.output_estimate,
        avg_tool_result_tokens=params.avg_tool_result_tokens,
        per_loop_overhead=params.per_loop_overhead,
        context_window=params.context_window,
    )

    return SimulationResult(
        model_id=params.model_id,
        loops=params.loops,
        base_context_tokens=params.base_tokens,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        total_billed_tokens=total_billed_tokens,
        thinking_tokens=total_thinking_tokens,
        loop_breakdown=loop_breakdown,
        max_safe_loops=max_safe_loops,
    )
