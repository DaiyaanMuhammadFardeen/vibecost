"""vibecost profile — list available models and their pricing."""

from __future__ import annotations

import click
from rich.console import Console
from rich.table import Table

from vibecost.config.models import get_models_by_provider


@click.group("profile")
def profile() -> None:
    """List available models and their pricing."""
    pass


@profile.command("list")
@click.option(
    "-p", "--provider",
    help="Filter by provider (e.g. 'openai', 'anthropic')",
)
def profile_list(provider: str | None) -> None:
    """Display models grouped by provider with pricing details."""
    _render_providers(provider)


def _render_providers(provider: str | None) -> None:
    """Render provider model tables."""
    console = Console()
    grouped = get_models_by_provider(provider)

    if not grouped:
        if provider:
            console.print(f"[yellow]No models found for provider '{provider}'.[/]")
        else:
            console.print("[yellow]No models loaded.[/]")
        return

    for prov_name, models in grouped.items():
        if not models:
            continue

        table = Table(
            title=f"[bold cyan]{prov_name}[/]",
            title_style="bold",
            show_edge=True,
            padding=(0, 1),
        )

        table.add_column("Model ID", style="bold", no_wrap=True)
        table.add_column("Display Name", style="dim")
        table.add_column("Context", justify="right", no_wrap=True)
        table.add_column("Input $/1M", justify="right", no_wrap=True)
        table.add_column("Output $/1M", justify="right", no_wrap=True)
        table.add_column("Cache Read", justify="right", no_wrap=True)
        table.add_column("Cache Write", justify="right", no_wrap=True)
        table.add_column("Engine", no_wrap=True)
        table.add_column("Reasoning", no_wrap=True)
        table.add_column("Notes")

        for m in models:
            context_str = f"{m.context_window:,}"
            input_price = f"${m.pricing.input_per_million:.2f}"
            output_price = f"${m.pricing.output_per_million:.2f}"
            cache_read = (
                f"${m.pricing.cache_read_per_million:.2f}"
                if m.pricing.cache_read_per_million is not None
                else "-"
            )
            cache_write = (
                f"${m.pricing.cache_write_per_million:.2f}"
                if m.pricing.cache_write_per_million is not None
                else "-"
            )
            reasoning = "yes" if m.is_reasoning else "no"
            notes = m.notes if m.notes else ""

            table.add_row(
                m.id,
                m.display_name,
                context_str,
                input_price,
                output_price,
                cache_read,
                cache_write,
                m.tokenizer_engine,
                reasoning,
                notes,
            )

        console.print()
        console.print(table)
        console.print()
