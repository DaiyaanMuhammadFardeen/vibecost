"""Cost breakdown formatting and multi-model comparison."""

from __future__ import annotations

from vibecost.types.cost import CostBreakdown, ComparisonRow


def format_cost(cost: float) -> str:
    """Format a cost value to a human-readable string.

    Rules:
    - cost < $0.01: show 4 decimal places (e.g., $0.0023)
    - cost < $1.00: show 3 decimal places (e.g., $0.234)
    - cost >= $1.00: show 2 decimal places (e.g., $12.34)

    Args:
        cost: The cost value in dollars.

    Returns:
        Formatted cost string with '$' prefix.
    """
    if cost < 0.01:
        return f"${cost:.4f}"
    elif cost < 1.0:
        return f"${cost:.3f}"
    else:
        return f"${cost:.2f}"


def format_tokens(tokens: int) -> str:
    """Format a token count to a human-readable string.

    Rules:
    - tokens >= 1,000,000: show as X.XM (e.g., 1.5M)
    - tokens >= 1,000: show as X.XK (e.g., 12.3K)
    - otherwise: show as integer (e.g., 832)

    Args:
        tokens: The token count.

    Returns:
        Formatted token string.
    """
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.1f}M"
    elif tokens >= 1_000:
        return f"{tokens / 1_000:.1f}K"
    else:
        return str(tokens)


def build_comparison_rows(
    cost_breakdowns: list[CostBreakdown],
    model_providers: dict[str, str] | None = None,
) -> list[ComparisonRow]:
    """Build sorted comparison rows from multiple cost breakdowns.

    Rows are sorted by total_cost in ascending order. The cheapest
    model is marked as ``is_best_value = True``.

    Args:
        cost_breakdowns: List of cost breakdowns for different models.
        model_providers: Optional mapping of model_id to provider name.

    Returns:
        List of ComparisonRow sorted by cost ascending, with best value marked.
    """
    if not cost_breakdowns:
        return []

    # Sort by total cost ascending
    sorted_breakdowns = sorted(cost_breakdowns, key=lambda cb: cb.total_cost)

    rows: list[ComparisonRow] = []
    for i, cb in enumerate(sorted_breakdowns):
        rows.append(
            ComparisonRow(
                model_id=cb.model_id,
                display_name=cb.display_name,
                provider=model_providers.get(cb.model_id, "") if model_providers else "",
                input_tokens=cb.total_input_tokens,
                output_tokens=cb.total_output_tokens,
                thinking_tokens=cb.thinking_tokens,
                billed_output_tokens=cb.total_output_tokens + cb.thinking_tokens,
                context_ratio=cb.pressure_ratio,
                pressure_level=cb.pressure_level,
                total_cost=cb.total_cost,
                is_best_value=(i == 0),
            )
        )

    return rows
