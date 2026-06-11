"""vibecost init — interactive configuration wizard."""

from __future__ import annotations

import sys

import click
from rich.console import Console

from vibecost.config.models import get_all_model_ids
from vibecost.config.user_config import CONFIG_FILE, save_user_config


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
            "[red]The 'init' command requires 'questionary'.\n"
            "Install it with: pip install questionary[/]"
        )
        sys.exit(1)

    console.print("[bold cyan]vibecost configuration wizard[/]\n")

    # ------------------------------------------------------------------
    # 1. Available models
    # ------------------------------------------------------------------
    all_model_ids = get_all_model_ids()

    # ------------------------------------------------------------------
    # 2. Default model
    # ------------------------------------------------------------------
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
    system_prompt_path = questionary.text(
        "Path to default system prompt file (leave blank for none):",
        default="",
    ).ask()
    if system_prompt_path is None:
        return

    # ------------------------------------------------------------------
    # 10. Cost limit
    # ------------------------------------------------------------------
    cost_limit_str = questionary.text(
        "Cost limit (0 for no limit):",
        default="0",
        validate=lambda val: _validate_float(val),
    ).ask()
    if cost_limit_str is None:
        return
    cost_limit = float(cost_limit_str)

    # ------------------------------------------------------------------
    # 11. Save config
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

    save_user_config(config)

    console.print()
    console.print(
        f"[green]Configuration saved to {CONFIG_FILE}[/]"
    )
    console.print()
    console.print("[dim]You can edit this file directly or re-run 'vibecost init'.[/]")


def _validate_float(val: str) -> bool:
    """Validate that *val* is a non-negative float."""
    try:
        return float(val) >= 0
    except ValueError:
        return False
