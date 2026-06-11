"""vibecost profile — list available models and their pricing."""

from __future__ import annotations

import click
from rich.console import Console
from rich.table import Table

from vibecost.config.models import get_models_by_provider

_PROVIDER_EMOJI: dict[str, str] = {
    "openai": "🤖",
    "anthropic": "🌀",
    "google": "🌐",
    "deepseek": "🧠",
    "meta": "💜",
    "alibaba": "☁️",
    "mistral": "🌬️",
    "cohere": "🔮",
    "zhipu": "🏔️",
}

_ENGINE_DISPLAY: dict[str, str] = {
    "tiktoken": "🔢 tiktoken",
    "sentencepiece": "📏 sentencepiece",
}


def _style_price(price: float, threshold_low: float = 3, threshold_high: float = 15) -> str:
    if price < threshold_low:
        return f"[green]${price:.2f}[/]"
    elif price < threshold_high:
        return f"[yellow]${price:.2f}[/]"
    else:
        return f"[red]${price:.2f}[/]"


def _style_context(context: int) -> str:
    if context < 32_000:
        return f"{context:,}"
    elif context < 128_000:
        return f"[green]{context:,}[/]"
    elif context < 500_000:
        return f"[yellow]{context:,}[/]"
    else:
        return f"[bold magenta]{context:,}[/]"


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

    if not grouped or all(len(ms) == 0 for ms in grouped.values()):
        if provider:
            console.print(f"[yellow]No models found for provider '{provider}'.[/]")
        else:
            console.print("[yellow]No models loaded.[/]")
        return

    for prov_name, models in grouped.items():
        if not models:
            continue

        emoji = _PROVIDER_EMOJI.get(prov_name.lower(), "⚡")
        table = Table(
            title=f"{emoji}  [bold cyan]{prov_name}[/]  [dim]({len(models)} models)[/]",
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

        is_alt = False
        for m in models:
            context_str = _style_context(m.context_window)
            input_price = _style_price(m.pricing.input_per_million)
            output_price = _style_price(m.pricing.output_per_million, threshold_low=10, threshold_high=50)
            cache_read = (
                _style_price(m.pricing.cache_read_per_million)
                if m.pricing.cache_read_per_million is not None
                else "-"
            )
            cache_write = (
                _style_price(m.pricing.cache_write_per_million)
                if m.pricing.cache_write_per_million is not None
                else "-"
            )
            reasoning = "[green]✓ Reasoning[/]" if m.is_reasoning else "[dim]—[/]"
            notes = f"[dim italic]{m.notes}[/]" if m.notes else ""

            engine_display = _ENGINE_DISPLAY.get(m.tokenizer_engine, m.tokenizer_engine)
            model_id_str = f"[dim]{m.id}[/]" if is_alt else m.id
            is_alt = not is_alt

            table.add_row(
                model_id_str,
                m.display_name,
                context_str,
                input_price,
                output_price,
                cache_read,
                cache_write,
                engine_display,
                reasoning,
                notes,
            )

        console.print()
        console.print(table)
        console.print()

    total_models = sum(len(ms) for ms in grouped.values())
    console.print(f"[dim]{total_models} models across {len(grouped)} providers[/]")
