"""vibecost init — interactive configuration wizard."""

from __future__ import annotations

import sys

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from vibecost.config.models import get_all_model_ids
from vibecost.config.user_config import CONFIG_FILE, save_user_config

# ---------------------------------------------------------------------------
# Step definitions
# ---------------------------------------------------------------------------

STEPS = [
    ("🎯", "Default model"),
    ("🔄", "Default loops"),
    ("📝", "Output estimate"),
    ("🧠", "Reasoning profile"),
    ("📏", "Max file size"),
    ("🚫", "Ignore patterns"),
    ("🔧", "Providers"),
    ("📄", "System prompt"),
    ("💰", "Cost limit"),
]

HINTS = [
    "The model used by default when none is specified with --model",
    "Number of agent-loop iterations for cost simulation",
    "Average output tokens generated per agent loop",
    "Reasoning effort: light, standard, deep, or maximum",
    "Files larger than this are skipped during scanning",
    "Glob patterns of files/directories to exclude",
    "Track specific providers (e.g., openai, anthropic) for updates",
    "Optional default system prompt file for context assembly",
    "Maximum cost allowed before scan exits with error code 1",
]


def _show_step(
    current: int, total: int, emoji: str, label: str, hint: str = ""
) -> None:
    """Print a step indicator to the console."""
    console = Console()
    console.print(f"\n[bold cyan]Step {current}/{total}[/]  {emoji}  [bold]{label}[/]")
    if hint:
        console.print(f"  [dim]{hint}[/]")


def _validate_float(val: str) -> bool:
    """Validate that *val* is a non-negative float."""
    try:
        return float(val) >= 0
    except ValueError:
        return False


@click.command("init")
def init() -> None:
    """Interactive configuration wizard.

    Prompts the user for default settings (model, loops, output estimate,
    thinking profile, file limits, ignore patterns, providers, system
    prompt path, and cost limit) and persists them to the user config.
    """
    console = Console()

    try:
        import questionary  # type: ignore[import-untyped]
    except ImportError:
        console.print(
            Panel(
                "[red]The 'init' command requires 'questionary'.\n"
                "Install it with: pip install questionary[/]",
                border_style="red",
                title="[red]Missing Dependency[/]",
            )
        )
        sys.exit(1)

    # ------------------------------------------------------------------
    # ASCII art welcome banner
    # ------------------------------------------------------------------
    banner = Text()
    banner.append(
        "╔══════════════════════════════════════════╗\n", style="cyan"
    )
    banner.append("║       ", style="cyan")
    banner.append("vibecost", style="bold cyan")
    banner.append(" configuration wizard      ║\n", style="cyan")
    banner.append(
        "╚══════════════════════════════════════════╝\n", style="cyan"
    )
    banner.append("\n")
    banner.append(
        "Let's set up your preferences for token estimation and cost simulation.",
        style="dim",
    )
    console.print(banner)
    console.print()

    # ------------------------------------------------------------------
    # 1. Available models
    # ------------------------------------------------------------------
    all_model_ids = get_all_model_ids()

    step_total = len(STEPS)

    # ------------------------------------------------------------------
    # 2. Default model
    # ------------------------------------------------------------------
    _show_step(1, step_total, *STEPS[0], hint=HINTS[0])
    default_model = questionary.select(
        "Default model:",
        choices=all_model_ids,
        default="gpt-4o",
    ).ask()
    if default_model is None:
        return

    # ------------------------------------------------------------------
    # 3. Default loops
    # ------------------------------------------------------------------
    _show_step(2, step_total, *STEPS[1], hint=HINTS[1])
    default_loops_str = questionary.text(
        "Default number of agent loops:",
        default="1",
        validate=lambda val: val.isdigit() and int(val) > 0,
    ).ask()
    if default_loops_str is None:
        return
    default_loops = int(default_loops_str)

    # ------------------------------------------------------------------
    # 4. Default output estimate
    # ------------------------------------------------------------------
    _show_step(3, step_total, *STEPS[2], hint=HINTS[2])
    default_output_str = questionary.text(
        "Default output tokens per loop:",
        default="2000",
        validate=lambda val: val.isdigit() and int(val) > 0,
    ).ask()
    if default_output_str is None:
        return
    default_output = int(default_output_str)

    # ------------------------------------------------------------------
    # 5. Default thinking profile
    # ------------------------------------------------------------------
    _show_step(4, step_total, *STEPS[3], hint=HINTS[3])
    default_thinking = questionary.select(
        "Default reasoning effort profile:",
        choices=[
            "light",
            "standard",
            "deep",
            "maximum",
        ],
        default="standard",
    ).ask()
    if default_thinking is None:
        return

    # ------------------------------------------------------------------
    # 6. Max KB
    # ------------------------------------------------------------------
    _show_step(5, step_total, *STEPS[4], hint=HINTS[4])
    max_kb_str = questionary.text(
        "Maximum file size to scan (KB):",
        default="512",
        validate=lambda val: val.isdigit() and int(val) > 0,
    ).ask()
    if max_kb_str is None:
        return
    max_kb = int(max_kb_str)

    # ------------------------------------------------------------------
    # 7. Ignore patterns
    # ------------------------------------------------------------------
    _show_step(6, step_total, *STEPS[5], hint=HINTS[5])
    ignore_str = questionary.text(
        "Ignore patterns (comma-separated, e.g. *.log,build/):",
        default="",
    ).ask()
    if ignore_str is None:
        return
    ignore_patterns = [p.strip() for p in ignore_str.split(",") if p.strip()]

    # ------------------------------------------------------------------
    # 8. Providers to track
    # ------------------------------------------------------------------
    _show_step(7, step_total, *STEPS[6], hint=HINTS[6])
    providers_str = questionary.text(
        "Providers to track (comma-separated, e.g. openai,anthropic):",
        default="",
    ).ask()
    if providers_str is None:
        return
    providers = [p.strip() for p in providers_str.split(",") if p.strip()]

    # ------------------------------------------------------------------
    # 9. System prompt path
    # ------------------------------------------------------------------
    _show_step(8, step_total, *STEPS[7], hint=HINTS[7])
    system_prompt_path = questionary.text(
        "Path to default system prompt file (leave blank for none):",
        default="",
    ).ask()
    if system_prompt_path is None:
        return

    # ------------------------------------------------------------------
    # 10. Cost limit
    # ------------------------------------------------------------------
    _show_step(9, step_total, *STEPS[8], hint=HINTS[8])
    cost_limit_str = questionary.text(
        "Cost limit (0 for no limit):",
        default="0",
        validate=lambda val: _validate_float(val),
    ).ask()
    if cost_limit_str is None:
        return
    cost_limit = float(cost_limit_str)

    # ------------------------------------------------------------------
    # 11. Build config
    # ------------------------------------------------------------------
    config = {
        "default_model": default_model,
        "default_loops": default_loops,
        "default_output_estimate": default_output,
        "default_thinking": default_thinking,
        "max_kb": max_kb,
        "max_files": 0,
        "ignore_patterns": ignore_patterns,
        "providers": providers,
        "cost_limit": cost_limit,
        "system_prompt_path": system_prompt_path,
    }

    # ------------------------------------------------------------------
    # 12. Summary panel before save
    # ------------------------------------------------------------------
    summary_table = Table(show_header=False, box=None, padding=(0, 2))
    summary_table.add_column("Setting", style="dim")
    summary_table.add_column("Value", style="bold")

    summary_table.add_row("Default model", default_model)
    summary_table.add_row("Default loops", str(default_loops))
    summary_table.add_row("Output estimate", str(default_output))
    summary_table.add_row("Reasoning profile", default_thinking)
    summary_table.add_row("Max file size", f"{max_kb} KB")
    ignore_display = ", ".join(ignore_patterns) if ignore_patterns else "(none)"
    summary_table.add_row("Ignore patterns", ignore_display)
    providers_display = ", ".join(providers) if providers else "(all)"
    summary_table.add_row("Providers", providers_display)
    summary_table.add_row(
        "System prompt", system_prompt_path if system_prompt_path else "(none)"
    )
    if cost_limit > 0:
        summary_table.add_row("Cost limit", f"${cost_limit:.2f}")
    else:
        summary_table.add_row("Cost limit", "(unlimited)")

    console.print()
    summary_panel = Panel(
        summary_table,
        title="📋 Configuration Summary",
        border_style="cyan",
        padding=(1, 2),
    )
    console.print(summary_panel)
    console.print()

    confirm = questionary.confirm("Save this configuration?").ask()
    if not confirm:
        console.print("[yellow]Configuration cancelled.[/]")
        return

    # ------------------------------------------------------------------
    # 13. Save config with spinner
    # ------------------------------------------------------------------
    with console.status("[bold green]Saving configuration...[/]"):
        save_user_config(config)

    console.print(f"\n[green]✅ Configuration saved to {CONFIG_FILE}[/]")
    console.print()
    console.print("[dim]💡 Tip: You can edit this file directly or re-run 'vibecost init'.[/]")

    # ------------------------------------------------------------------
    # 14. Final completion panel
    # ------------------------------------------------------------------
    console.print()
    console.print(
        Panel(
            "[green]You're all set![/]\n\n"
            "[dim]Quick start:[/]\n"
            "  [bold cyan]vibecost scan .[/]  — scan current directory\n"
            "  [bold cyan]vibecost compare .[/]  — compare models\n"
            "  [bold cyan]vibecost prompt \"add feature\"[/]  — predict context\n",
            border_style="green",
            title="✅ Ready",
        )
    )
