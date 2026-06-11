"""Render a single-model scan + simulation + cost summary."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn
from rich.table import Table
from rich.text import Text

from vibecost.types.cost import CostBreakdown, PressureLevel
from vibecost.types.scan import ScanResult
from vibecost.types.simulation import AssembledContext, SimulationResult

# ---------------------------------------------------------------------------
# Colour / style helpers
# ---------------------------------------------------------------------------

_PRESSURE_STYLES: dict[PressureLevel, str] = {
    "SAFE": "green",
    "ELEVATED": "yellow",
    "WARNING": "orange1",
    "CRITICAL": "red",
    "OVERFLOW": "bold red blink",
}

_PRESSURE_BAR_COLORS: dict[PressureLevel, str] = {
    "SAFE": "green",
    "ELEVATED": "yellow",
    "WARNING": "orange1",
    "CRITICAL": "red",
    "OVERFLOW": "red",
}


def _format_size(size: float) -> str:
    """Human-readable file size."""
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _pressure_text(level: PressureLevel, ratio: float) -> Text:
    style = _PRESSURE_STYLES.get(level, "")
    return Text(f"{ratio:.1%}  ({level})", style=style)


# ---------------------------------------------------------------------------
# Main renderer
# ---------------------------------------------------------------------------


def render_summary(
    scan_result: ScanResult,
    sim_result: SimulationResult,
    cost: CostBreakdown,
    assembled: AssembledContext | None = None,
    console: Console | None = None,
) -> None:
    """Print a rich terminal summary of the scan, simulation and cost.

    Parameters
    ----------
    scan_result
        Result of the file scanning phase.
    sim_result
        Result of the simulation phase.
    cost
        Cost breakdown for the model.
    assembled
        Optional assembled context for detailed token breakdown.
    console
        Rich console to print to.  Defaults to ``Console()``.
    """
    console = console or Console()

    # ------------------------------------------------------------------
    # 1. Header panel
    # ------------------------------------------------------------------
    model_id = sim_result.model_id
    context_window = cost.context_window
    header = Panel(
        Text(f"vibecost — {cost.display_name}", style="bold cyan"),
        subtitle=f"Context window: {context_window:,} tokens",
        border_style="cyan",
    )
    console.print(header)
    console.print()

    # ------------------------------------------------------------------
    # 2. Token breakdown table
    # ------------------------------------------------------------------
    token_table = Table(
        title="Token Breakdown",
        title_style="bold",
        box=None,
        show_header=False,
        padding=(0, 2),
    )
    token_table.add_column("Category", style="dim")
    token_table.add_column("Value", justify="right")

    # Scan
    token_table.add_row("[bold]Scan[/]", "")
    token_table.add_row("  Total files", f"{scan_result.total_files:,}")
    token_table.add_row("  Total tokens", f"{scan_result.total_tokens:,}")
    token_table.add_row("  Total size", _format_size(scan_result.total_size_bytes))

    # Context breakdown (from AssembledContext if available)
    token_table.add_row("")
    token_table.add_row("[bold]Context[/]", "")
    if assembled:
        token_table.add_row(
            "  System prompt", f"{assembled.system_prompt_tokens:,}"
        )
        token_table.add_row(
            "  File context", f"{assembled.file_context_tokens:,}"
        )
        token_table.add_row(
            "  Overhead", f"{assembled.overhead_tokens:,}"
        )
        token_table.add_row(
            "  [bold]Total base[/]",
            f"[bold]{assembled.total_tokens:,}[/]",
        )
    else:
        token_table.add_row(
            "  Total base context",
            f"{sim_result.base_context_tokens:,}",
        )

    token_table.add_row("")
    token_table.add_row("[bold]Simulation[/]", "")
    token_table.add_row("  Loops", f"{sim_result.loops:,}")
    token_table.add_row("  Total input", f"{sim_result.total_input_tokens:,}")
    token_table.add_row("  Total output", f"{sim_result.total_output_tokens:,}")
    if cost.thinking_tokens:
        token_table.add_row("  Thinking tokens", f"{cost.thinking_tokens:,}")

    console.print(token_table)
    console.print()

    # ------------------------------------------------------------------
    # 3. Context pressure bar
    # ------------------------------------------------------------------
    ratio = cost.pressure_ratio
    level = cost.pressure_level
    bar_color = _PRESSURE_BAR_COLORS.get(level, "green")

    pressure_progress = Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(complete_style=bar_color, finished_style=bar_color),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        console=console,
    )
    # Clamp display percentage to 100 for the bar (overflow still shows 100%)
    display_pct = min(ratio * 100, 100)
    task_id = pressure_progress.add_task(
        _pressure_text(level, ratio).plain,
        total=100,
    )
    pressure_progress.update(task_id, completed=display_pct)
    console.print(pressure_progress)
    # Show explicit text label underneath
    label = _pressure_text(level, ratio)
    console.print(
        f"  {label}  of  #{context_window:,} context window"
    )
    console.print()

    # ------------------------------------------------------------------
    # 4. Cost forecast table
    # ------------------------------------------------------------------
    cost_table = Table(
        title="Cost Forecast",
        title_style="bold",
        box=None,
        show_header=False,
        padding=(0, 2),
    )
    cost_table.add_column("Item", style="dim")
    cost_table.add_column("Value", justify="right")

    cost_table.add_row("Input cost", f"${cost.input_cost:.4f}")
    cost_table.add_row("Output cost", f"${cost.output_cost:.4f}")
    if cost.cache_write_cost > 0:
        cost_table.add_row("Cache write", f"${cost.cache_write_cost:.4f}")
    if cost.cache_read_cost > 0:
        cost_table.add_row("Cache read", f"${cost.cache_read_cost:.4f}")

    cost_table.add_row("")
    cost_table.add_row("[bold]Total cost[/]", f"[bold]${cost.total_cost:.4f}[/]")

    if cost.cache_savings > 0:
        cost_table.add_row("")
        cost_table.add_row(
            "Cache savings",
            f"[green]-${cost.cache_savings:.4f}[/]",
        )
        cost_table.add_row(
            "No-cache baseline",
            f"${cost.no_cache_baseline:.4f}",
        )

    cost_table.add_row("")
    cost_table.add_row("Max safe loops", f"{cost.max_safe_loops:,}")

    console.print(cost_table)
    console.print()

    # ------------------------------------------------------------------
    # 5. Overflow / critical warning
    # ------------------------------------------------------------------
    if level in ("CRITICAL", "OVERFLOW"):
        _render_warning(console, cost)


def _render_warning(console: Console, cost: CostBreakdown) -> None:
    """Print a warning panel for high-pressure scenarios."""
    if cost.pressure_level == "CRITICAL":
        message = (
            f"[yellow]⚠ Context window nearly full ({cost.pressure_ratio:.1%}) — "
            "consider reducing file scope, splitting context, or using a model with a larger window.[/]"
        )
    else:  # OVERFLOW
        overflow_amount = cost.total_input_tokens - cost.context_window
        message = (
            f"[bold red]⚠  CONTEXT OVERFLOW![/]\n"
            f"Context exceeds window by [bold]{overflow_amount:,}[/] tokens "
            f"({cost.pressure_ratio:.1%}).\n"
            "Reduce the number of files, lower output estimates, "
            "or switch to a model with a larger context window."
        )

    panel = Panel(
        message,
        title="[bold]Warning[/]",
        border_style="red" if cost.pressure_level == "OVERFLOW" else "yellow",
    )
    console.print(panel)
    console.print()


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------


def render_json_output(
    scan_result: ScanResult,
    sim_result: SimulationResult,
    cost: CostBreakdown,
) -> str:
    """Return all three results serialised as a single JSON string."""
    payload: dict[str, Any] = {
        "scan": asdict(scan_result),
        "simulation": asdict(sim_result),
        "cost": asdict(cost),
    }
    return json.dumps(payload, indent=2, default=str)
