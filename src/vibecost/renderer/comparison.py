"""Multi-model comparison table renderer."""

from __future__ import annotations

from rich.columns import Columns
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

_PROVIDER_EMOJI: dict[str, str] = {
    "openai": "🤖",
    "anthropic": "🌀",
    "google": "\U0001F310",
    "deepseek": "🧠",
    "meta": "💜",
    "alibaba": "☁️",
    "mistral": "🌬️",
    "cohere": "🔮",
    "zhipu": "🏔️",
}


def _style_pressure(level: PressureLevel, label: str = "") -> Text:
    """Return a styled ``Text`` object for a pressure level."""
    display = label or level
    style = _PRESSURE_STYLES.get(level, "")
    return Text(display, style=style)


def _cost_bar(total_cost: float, max_cost: float, width: int = 8) -> str:
    """Render a horizontal cost bar proportional to max_cost."""
    if max_cost <= 0:
        return "[dim]░" * width + "[/]"
    ratio = total_cost / max_cost
    filled = max(1, int(ratio * width))
    filled = min(filled, width)
    bar = "█" * filled + "░" * (width - filled)
    # Color based on cost tier
    if total_cost < 0.01:
        style = "green"
    elif total_cost < 0.10:
        style = "yellow"
    else:
        style = "red"
    return f"[{style}]{bar}[/]"


def _provider_emoji(provider: str) -> str:
    """Return an emoji for the given provider name."""
    return _PROVIDER_EMOJI.get(provider.lower(), "⚙️")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_comparison(
    comparison: ComparisonResult,
    console: Console | None = None,
) -> None:
    """Render a multi-model comparison table.

    Rows are sorted by total cost ascending.  The best-value row is
    highlighted with a trophy and green text.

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

    # Determine max cost for bar scaling (skip overflow rows)
    valid_costs = [
        r.total_cost
        for r in sorted_rows
        if r.pressure_level != "OVERFLOW"
    ]
    max_cost = max(valid_costs) if valid_costs else 0

    table = Table(
        title=Text("📊 Model Comparison", style="bold cyan"),
        title_style="bold cyan",
        show_edge=False,
        padding=(0, 1),
    )

    table.add_column("#", justify="right", style="dim", no_wrap=True, width=2)
    table.add_column("Provider", no_wrap=True, width=2)
    table.add_column("Model", style="bold", no_wrap=True)
    table.add_column("Input", justify="right", no_wrap=True)
    table.add_column("Output", justify="right", no_wrap=True)
    table.add_column("Thinking", justify="right", no_wrap=True)
    table.add_column("Ctx%", justify="right", no_wrap=True)
    table.add_column("Pressure", no_wrap=True, width=8)
    table.add_column("Cost", justify="right", no_wrap=True)
    table.add_column("Cost Bar", no_wrap=True, width=10)

    for rank, row in enumerate(sorted_rows, start=1):
        # Provider emoji
        provider_emoji = _provider_emoji(row.provider)

        # Model name styling — overflow red, best value trophy green
        if row.pressure_level == "OVERFLOW":
            model_cell = f"[red]{row.display_name}[/]"
        elif row.is_best_value:
            model_cell = f"[bold green]🏆 {row.display_name}[/]"
        else:
            model_cell = row.display_name

        context_pct = f"{row.context_ratio:.1%}" if row.context_ratio > 0 else "-"

        # Cost styling — overflow shows label, best value has [BEST] tag
        if row.pressure_level == "OVERFLOW":
            cost_str = "[red]OVERFLOW[/]"
        elif row.is_best_value:
            cost_str = f"[bold green]${row.total_cost:.4f}  [BEST][/]"
        else:
            cost_str = f"${row.total_cost:.4f}"

        # Cost bar (skip overflow rows)
        if row.pressure_level == "OVERFLOW":
            bar_str = ""
        else:
            bar_str = _cost_bar(row.total_cost, max_cost)

        thinking_str = f"{row.thinking_tokens:,}" if row.thinking_tokens else "-"
        table.add_row(
            str(rank),
            provider_emoji,
            model_cell,
            f"{row.input_tokens:,}",
            f"{row.output_tokens:,}",
            thinking_str,
            context_pct,
            _style_pressure(row.pressure_level),
            cost_str,
            bar_str,
        )

    console.print()
    console.print(table)
    console.print()

    # Savings recommendation line
    if best and len(sorted_rows) > 1:
        worst = sorted_rows[-1]
        if worst.pressure_level != "OVERFLOW" and worst.total_cost > best.total_cost:
            savings_pct = (1 - best.total_cost / worst.total_cost) * 100
            rec = (
                f"[bold green]💡 Recommendation:[/] [bold]{best.display_name}[/] "
                f"is the best value at [green]${best.total_cost:.4f}[/] — "
                f"saves [bold]{savings_pct:.0f}%[/] vs [dim]{worst.display_name}[/] "
                f"(${worst.total_cost:.4f})"
            )
            console.print(rec)
            console.print()


def _pick_best_value(rows: list[ComparisonRow]) -> ComparisonRow | None:
    """Return the best-value row (lowest cost that is not overflow)."""
    valid = [r for r in rows if r.pressure_level != "OVERFLOW"]
    if not valid:
        return rows[0] if rows else None
    return min(valid, key=lambda r: r.total_cost)
