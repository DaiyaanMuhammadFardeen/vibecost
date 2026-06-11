"""vibecost CLI entry point — click group and main()."""

from __future__ import annotations

import click
import rich_click
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from vibecost.cli.commands.compare import compare as _compare
from vibecost.cli.commands.init import init as _init
from vibecost.cli.commands.profile import profile as _profile
from vibecost.cli.commands.prompt import prompt as _prompt
from vibecost.cli.commands.scan import scan as _scan

# ---------------------------------------------------------------------------
# rich-click configuration
# ---------------------------------------------------------------------------
rich_click.COLOR_SYSTEM = "auto"
rich_click.STYLE_OPTION = "bold cyan"
rich_click.STYLE_SWITCH = "bold green"
rich_click.STYLE_ARGUMENT = "bold yellow"
rich_click.STYLE_METAVAR = "dim cyan"
rich_click.STYLE_HEADER_TEXT = "bold"
rich_click.STYLE_HELPTEXT = ""
rich_click.USE_MARKDOWN = True
rich_click.GROUP_ARGUMENTS_OPTIONS = True
rich_click.STYLE_ERRORS_SUMMARY = "bold red"
rich_click.STYLE_COMMAND = "bold cyan"


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------
@click.group(invoke_without_command=True)
@click.version_option(version="0.3.0", prog_name="vibecost")
def cli() -> None:
    """vibecost — prompt-based token estimation and LLM cost simulation."""
    pass


@cli.result_callback()
def _handle_result(result: None, **kwargs: object) -> None:
    """Show splash screen when no subcommand was invoked."""
    ctx = click.get_current_context()
    if ctx.invoked_subcommand is not None:
        return  # normal command execution — nothing extra to do

    console = Console()

    # --- title panel ---
    title = Text("vibecost", style="bold cyan")
    subtitle = Text("\nprompt-based token estimation and LLM cost simulation", style="dim white")
    title_panel = Panel(
        subtitle,
        title=title,
        title_align="center",
        border_style="cyan",
        padding=(1, 2),
    )
    console.print(title_panel)

    # --- commands table ---
    table = Table(box=box.SIMPLE_HEAD, show_header=False, padding=(0, 1, 0, 2))
    table.add_column(style="bold cyan", no_wrap=True, min_width=12)
    table.add_column(style="white")

    table.add_row("[bold yellow]Analysis[/]", "")
    table.add_row("scan", "Scan a directory and estimate token usage and cost")
    table.add_row("compare", "Compare token costs across multiple models")
    table.add_row("", "")
    table.add_row("[bold yellow]Planning[/]", "")
    table.add_row("prompt", "Predict what files and tools an AI would use")
    table.add_row("", "")
    table.add_row("[bold yellow]Setup[/]", "")
    table.add_row("init", "Interactive configuration wizard")
    table.add_row("profile", "List available models and their pricing")

    console.print(table)
    console.print()
    console.print("[dim]vibecost <command> --help  for details[/]")


# Register commands
cli.add_command(_scan)
cli.add_command(_compare)
cli.add_command(_init)
cli.add_command(_profile)
cli.add_command(_prompt)


def main() -> None:
    """Entry point for the CLI (called from ``__main__`` or console_scripts)."""
    cli()
