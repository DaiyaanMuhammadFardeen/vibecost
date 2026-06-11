"""Overflow / critical-pressure warnings for context window usage."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel

from vibecost.types.cost import CostBreakdown


def format_overflow_warning(cost: CostBreakdown) -> str | None:
    """Return a formatted warning string, or ``None`` when pressure is safe.

    Parameters
    ----------
    cost
        Cost breakdown containing pressure information.

    Returns
    -------
    str or None
        - If **CRITICAL**: yellow warning about nearly full context window.
        - If **OVERFLOW**: red warning with overflow token count.
        - Otherwise: ``None``.
    """
    if cost.pressure_level == "CRITICAL":
        return (
            f"[yellow]⚠ Context window nearly full ({cost.pressure_ratio:.1%}) — "
            "consider reducing file scope, splitting context, "
            "or using a model with a larger window.[/]"
        )

    if cost.pressure_level == "OVERFLOW":
        overflow_amount = cost.total_input_tokens - cost.context_window
        return (
            f"[bold red]⚠  CONTEXT OVERFLOW![/]\n"
            f"Context exceeds window by [bold]{overflow_amount:,}[/] tokens "
            f"({cost.pressure_ratio:.1%}).\n"
            "Reduce the number of files, lower output estimates, "
            "or switch to a model with a larger context window."
        )

    return None


def render_overflow_warning(
    cost: CostBreakdown,
    console: Console | None = None,
) -> None:
    """Print a warning panel to the console if pressure is critical/overflow.

    Parameters
    ----------
    cost
        Cost breakdown containing pressure information.
    console
        Rich console to print to.  Defaults to ``Console()``.
    """
    message = format_overflow_warning(cost)
    if message is None:
        return

    console = console or Console()

    border_style = "red" if cost.pressure_level == "OVERFLOW" else "yellow"
    panel = Panel(
        message,
        title="[bold]Warning[/]",
        border_style=border_style,
    )
    console.print(panel)
    console.print()
