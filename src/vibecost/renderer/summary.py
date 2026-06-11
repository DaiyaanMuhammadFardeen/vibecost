"""Render a single-model scan + simulation + cost summary."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from vibecost import __version__ as VIBECOST_VERSION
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


def _provider_emoji(display_name: str, model_id: str = "") -> str:
    """Look up the provider emoji from a model display name or model id."""
    # Check display_name first
    lower = display_name.lower()
    for provider, emoji in _PROVIDER_EMOJI.items():
        if provider in lower:
            return emoji
    # Fallback: check model_id for known provider keywords
    if model_id:
        mid = model_id.lower()
        if "gpt" in mid or mid.startswith("o") or "chatgpt" in mid:
            return "🤖"
        if "claude" in mid:
            return "🌀"
        if "gemini" in mid:
            return "\U0001F310"
        if "deepseek" in mid:
            return "🧠"
        if "llama" in mid:
            return "💜"
        if "qwen" in mid:
            return "☁️"
        if "mistral" in mid:
            return "🌬️"
        if "command" in mid:
            return "🔮"
        if "glm" in mid:
            return "🏔️"
    return "⚡"


def _format_size(size: float) -> str:
    """Human-readable file size."""
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _style_cost(total_cost: float) -> Text:
    """Return a colour-styled Text for a cost value."""
    if total_cost < 0.01:
        return Text(f"${total_cost:.4f}", style="green")
    elif total_cost < 0.10:
        return Text(f"${total_cost:.4f}", style="yellow")
    else:
        return Text(f"${total_cost:.4f}", style="bold red")


def _pressure_text(level: PressureLevel, ratio: float) -> Text:
    style = _PRESSURE_STYLES.get(level, "")
    return Text(f"{ratio:.1%}  ({level})", style=style)


def _gradient_bar(ratio: float, width: int = 20) -> str:
    """Render a horizontal pressure bar using Unicode blocks.
    Green → yellow → orange → red gradient based on ratio.
    """
    filled = int(ratio * width)
    filled = min(filled, width)
    bar = ""
    for i in range(width):
        if i < filled:
            pos_ratio = i / width
            if pos_ratio < 0.25:
                bar += "[green]▓[/]"
            elif pos_ratio < 0.50:
                bar += "[yellow]▓[/]"
            elif pos_ratio < 0.75:
                bar += "[orange1]▓[/]"
            else:
                bar += "[red]▓[/]"
        else:
            bar += "[dim]░[/]"
    return bar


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
    emoji = _provider_emoji(cost.display_name, cost.model_id)
    header = Panel(
        Text(f"{emoji}  {cost.display_name}", style="bold cyan"),
        subtitle=f"Context window: {context_window:,} tokens  |  vibecost v{VIBECOST_VERSION}",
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
    if scan_result.total_files > 0:
        avg_tokens = scan_result.total_tokens / scan_result.total_files
        token_table.add_row(
            "  Avg tokens/file", f"{avg_tokens:.1f}"
        )
    token_table.add_row("  Total size", _format_size(scan_result.total_size_bytes))
    if scan_result.skipped_binary > 0 or scan_result.skipped_ignored > 0:
        token_table.add_row(
            "  Skipped",
            f"{scan_result.skipped_binary:,} binary  /  "
            f"{scan_result.skipped_ignored:,} ignored",
        )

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
    # 3. Context pressure bar (gradient)
    # ------------------------------------------------------------------
    ratio = cost.pressure_ratio
    level = cost.pressure_level
    bar = _gradient_bar(ratio)
    label_style = _PRESSURE_STYLES.get(level, "green")
    label = Text(f"  {ratio:.1%}  ({level})  of  {context_window:,} context window", style=label_style)
    console.print(Panel(bar, title="[bold]Context Pressure[/]", border_style=label_style))
    console.print(label)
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

    cost_table.add_row("Input cost", Text(f"${cost.input_cost:.4f}", style="dim"))
    cost_table.add_row("Output cost", Text(f"${cost.output_cost:.4f}", style="dim"))
    if cost.cache_write_cost > 0:
        cost_table.add_row("Cache write", Text(f"${cost.cache_write_cost:.4f}", style="dim"))
    if cost.cache_read_cost > 0:
        cost_table.add_row("Cache read", Text(f"${cost.cache_read_cost:.4f}", style="dim"))

    cost_table.add_row("")
    cost_table.add_row("[bold]Total cost[/]", _style_cost(cost.total_cost))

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
