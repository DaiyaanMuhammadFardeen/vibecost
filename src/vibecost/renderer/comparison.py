"""Multi-model comparison table renderer."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table
from rich.text import Text

from vibecost.types.cost import ComparisonResult, ComparisonRow, PressureLevel

# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------

_PRESSURE_STYLES: dict[PressureLevel, str] = {
    "SAFE": "green",
    "ELEVATED": "yellow",
    "WARNING": "orange1",
    "CRITICAL": "red",
    "OVERFLOW": "bold red",
}


def _style_pressure(level: PressureLevel, label: str = "") -> Text:
    """Return a styled ``Text`` object for a pressure level."""
    display = label or level
    style = _PRESSURE_STYLES.get(level, "")
    return Text(display, style=style)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_comparison(
    comparison: ComparisonResult,
    console: Console | None = None,
) -> None:
    """Render a multi-model comparison table.

    Rows are sorted by total cost ascending.  The best-value row is
    highlighted with a ★ and green text.

    Parameters
    ----------
    comparison
        The comparison data to render.
    console
        Rich console to print to.  Defaults to ``Console()``.
    """
    console = console or Console()

    # Sort by total cost ascending
    sorted_rows = sorted(comparison.rows, key=lambda r: r.total_cost)

    # Mark the best value (lowest cost that is not overflow)
    best = _pick_best_value(sorted_rows)
    if best is not None:
        best.is_best_value = True

    table = Table(
        title=f"Model Comparison — {comparison.directory}",
        title_style="bold cyan",
        show_edge=False,
        padding=(0, 1),
    )

    table.add_column("#", justify="right", style="dim", no_wrap=True, width=2)
    table.add_column("Model", style="bold", no_wrap=True)
    table.add_column("Input", justify="right", no_wrap=True)
    table.add_column("Output", justify="right", no_wrap=True)
    table.add_column("Thinking", justify="right", no_wrap=True)
    table.add_column("Ctx%", justify="right", no_wrap=True)
    table.add_column("Pressure", no_wrap=True, width=8)
    table.add_column("Cost", justify="right", no_wrap=True)

    for rank, row in enumerate(sorted_rows, start=1):
        model_label = f"★ {row.display_name}" if row.is_best_value else row.display_name
        if row.is_best_value:
            model_cell = f"[bold green]{model_label}[/]"
        else:
            model_cell = model_label

        context_pct = f"{row.context_ratio:.1%}" if row.context_ratio > 0 else "-"

        cost_str = f"${row.total_cost:.4f}"
        if row.is_best_value:
            cost_str = f"[bold green]{cost_str}[/]"

        thinking_str = f"{row.thinking_tokens:,}" if row.thinking_tokens else "-"
        table.add_row(
            str(rank),
            model_cell,
            f"{row.input_tokens:,}",
            f"{row.output_tokens:,}",
            thinking_str,
            context_pct,
            _style_pressure(row.pressure_level),
            cost_str,
        )

    console.print()
    console.print(table)
    console.print()


def _pick_best_value(rows: list[ComparisonRow]) -> ComparisonRow | None:
    """Return the best-value row (lowest cost that is not overflow)."""
    valid = [r for r in rows if r.pressure_level != "OVERFLOW"]
    if not valid:
        return rows[0] if rows else None
    return min(valid, key=lambda r: r.total_cost)
