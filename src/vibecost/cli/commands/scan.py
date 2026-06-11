"""vibecost scan — scan a directory and estimate token usage and cost."""

from __future__ import annotations

import difflib
import logging
import sys

import click
from rich.console import Console
from rich.panel import Panel

from vibecost.cli.flags import (
    cost_limit_option,
    format_option,
    ignore_option,
    loops_option,
    max_files_option,
    max_kb_option,
    model_option,
    output_estimate_option,
    system_prompt_option,
    thinking_option,
    verbose_option,
)
from vibecost.config.models import load_model, load_models
from vibecost.config.user_config import load_user_config
from vibecost.renderer import render_json_output, render_summary, render_overflow_warning
from vibecost.renderer.summary import _format_size
from vibecost.scanner import walk_directory
from vibecost.simulation import (
    assemble_context,
    infer_reasoning_profile,
    calculate_max_safe_loops,
    simulate_agent_loops,
)
from vibecost.costs import compute_costs, compute_pressure
from vibecost.types.simulation import SimParams, THINKING_RATIOS

logger = logging.getLogger(__name__)


@click.command("scan")
@click.argument("directory", default=".", type=click.Path(exists=True))
@model_option
@loops_option
@output_estimate_option
@thinking_option
@system_prompt_option
@max_files_option
@max_kb_option
@verbose_option
@format_option
@cost_limit_option
@ignore_option
def scan(
    directory: str,
    model: str,
    loops: int,
    output_estimate: int,
    thinking: str | None,
    system_prompt: str | None,
    max_files: int | None,
    max_kb: int,
    verbose: bool,
    format: str,
    cost_limit: float | None,
    ignore: str | None,
) -> None:
    """Scan DIRECTORY and estimate token usage and cost for a model.

    Walks the directory tree (respecting .gitignore and built-in ignores),
    tokenizes every non-binary file, assembles the prompt context, runs
    N agent-loop simulations, and prints a cost forecast.
    """
    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    console = Console()

    # ------------------------------------------------------------------
    # 1. Load configuration
    # ------------------------------------------------------------------
    user_config = load_user_config()

    if not verbose:
        console.print()
        console.print("[bold cyan]▶[/] Loading configuration...")

    try:
        model_cfg = load_model(model)
    except KeyError:
        all_models = load_models()
        suggestions = difflib.get_close_matches(model, all_models.keys(), n=3, cutoff=0.4)
        msg = f"[red]Error:[/] Unknown model '{model}'"
        if suggestions:
            msg += f"\n[dim]Did you mean:[/] {', '.join(suggestions)}?"
        console.print(Panel(msg, border_style="red"))
        sys.exit(1)

    if not verbose:
        console.print(f"  [green]✓[/] Model loaded: {model_cfg.display_name}")
    elif verbose:
        console.print(f"[dim]Loaded model:[/] {model_cfg.id} ({model_cfg.display_name})")

    # ------------------------------------------------------------------
    # 2. Parse ignore patterns
    # ------------------------------------------------------------------
    ignore_list: list[str] = []
    if ignore:
        ignore_list = [p.strip() for p in ignore.split(",") if p.strip()]
    if user_config.get("ignore_patterns"):
        ignore_list.extend(user_config["ignore_patterns"])

    # Handle max_files from config if not provided
    if max_files is None and user_config.get("max_files"):
        max_files = user_config["max_files"]

    # ------------------------------------------------------------------
    # 3. Walk directory
    # ------------------------------------------------------------------
    if not verbose:
        console.print("[bold cyan]▶[/] Scanning directory...")
    if verbose:
        console.print(f"[dim]Scanning directory:[/] {directory}")

    scan_result = walk_directory(
        directory,
        ignore_patterns=ignore_list,
        max_kb=max_kb,
        model_id=model_cfg.id,
    )

    if not verbose:
        console.print(
            f"  [green]✓[/] Found {scan_result.total_files:,} files "
            f"({scan_result.total_tokens:,} tokens, "
            f"{_format_size(scan_result.total_size_bytes)})"
        )
    elif verbose:
        console.print(
            f"[dim]Found {scan_result.total_files} files, "
            f"{scan_result.total_tokens:,} tokens[/]"
        )

    # Top 5 largest files (verbose mode only)
    if verbose and scan_result.file_map.entries:
        sorted_entries = sorted(
            scan_result.file_map.entries.items(),
            key=lambda x: x[1].tokens,
            reverse=True,
        )[:5]
        from rich.table import Table as RichTable
        table = RichTable(show_header=False, box=None, padding=(0, 2))
        table.add_column("Rank", style="dim", width=4)
        table.add_column("Path", style="bold")
        table.add_column("Tokens", justify="right", style="dim")
        table.add_column("Size", justify="right", style="dim")
        for i, (path, entry) in enumerate(sorted_entries, 1):
            table.add_row(
                f"#{i}",
                path,
                f"{entry.tokens:,}",
                _format_size(entry.size_bytes),
            )
        console.print(table)

    # Large project warning
    if scan_result.total_files > 500 or scan_result.total_size_bytes > 100 * 1024 * 1024:
        panel = Panel(
            f"[yellow]Large project detected:[/] {scan_result.total_files:,} files, "
            f"{_format_size(scan_result.total_size_bytes)}. "
            f"Consider using --max-files or --max-kb to limit scope.",
            border_style="yellow",
        )
        console.print(panel)

    # Optionally limit files
    if max_files is not None and max_files > 0:
        entries = list(scan_result.file_map.entries.items())
        if len(entries) > max_files:
            # Keep only the first max_files entries (sorted by path)
            sorted_entries = sorted(entries, key=lambda x: x[0])
            limited = dict(sorted_entries[:max_files])
            scan_result.file_map.entries = limited
            # Recalculate aggregates
            scan_result.file_map.total_files = len(limited)
            scan_result.file_map.total_tokens = sum(
                e.tokens for e in limited.values()
            )
            scan_result.file_map.total_size_bytes = sum(
                e.size_bytes for e in limited.values()
            )
            scan_result.file_map.total_char_count = sum(
                e.char_count for e in limited.values()
            )
            scan_result.total_files = scan_result.file_map.total_files
            scan_result.total_tokens = scan_result.file_map.total_tokens
            scan_result.total_size_bytes = scan_result.file_map.total_size_bytes
            scan_result.total_char_count = scan_result.file_map.total_char_count

    # ------------------------------------------------------------------
    # 4. Load system prompt
    # ------------------------------------------------------------------
    system_prompt_text = ""
    if system_prompt:
        try:
            with open(system_prompt, "r", encoding="utf-8") as fh:
                system_prompt_text = fh.read()
        except OSError as exc:
            console.print(Panel(f"[red]Error reading system prompt file:[/] {exc}", border_style="red"))
            sys.exit(1)
    elif user_config.get("system_prompt_path"):
        sp_path = user_config["system_prompt_path"]
        if sp_path:
            try:
                with open(sp_path, "r", encoding="utf-8") as fh:
                    system_prompt_text = fh.read()
            except OSError:
                logger.warning("Could not read system prompt from %s", sp_path)

    if verbose and system_prompt_text:
        console.print(f"[dim]Using system prompt ({len(system_prompt_text)} chars)[/]")

    # ------------------------------------------------------------------
    # 5. Assemble context
    # ------------------------------------------------------------------
    if not verbose:
        console.print("[bold cyan]▶[/] Assembling context...")

    assembled = assemble_context(scan_result, system_prompt_text, model_cfg)
    base_tokens = assembled.total_tokens

    if not verbose:
        console.print(f"  [green]✓[/] Context: {base_tokens:,} tokens")
    elif verbose:
        console.print(f"[dim]Assembled context: {base_tokens:,} tokens[/]")

    # ------------------------------------------------------------------
    # 6. Determine thinking profile
    # ------------------------------------------------------------------
    if model_cfg.is_reasoning and not verbose:
        console.print("[bold cyan]▶[/] Configuring reasoning profile...")

    if model_cfg.is_reasoning:
        if thinking:
            # CLI flag provided — map to THINKING_RATIOS
            profile_key = thinking.upper()  # "light" -> "LIGHT"
            thinking_ratio = THINKING_RATIOS.get(profile_key, 2.0)
            max_thinking_tokens = (
                model_cfg.reasoning_defaults.max_thinking_tokens
                if model_cfg.reasoning_defaults
                else 32768
            )
        else:
            # Use model defaults
            if model_cfg.reasoning_defaults:
                thinking_ratio = model_cfg.reasoning_defaults.thinking_ratio
                max_thinking_tokens = model_cfg.reasoning_defaults.max_thinking_tokens
            else:
                thinking_ratio = 2.0
                max_thinking_tokens = 32768
    else:
        thinking_ratio = 0.0
        max_thinking_tokens = 0

    if verbose and model_cfg.is_reasoning:
        console.print(
            f"[dim]Thinking ratio: {thinking_ratio}, "
            f"max thinking tokens: {max_thinking_tokens:,}[/]"
        )
    elif not verbose and model_cfg.is_reasoning:
        console.print(f"  [green]✓[/] Thinking ratio: {thinking_ratio}")

    # ------------------------------------------------------------------
    # 7. Simulate agent loops
    # ------------------------------------------------------------------
    if not verbose:
        console.print("[bold cyan]▶[/] Simulating agent loops...")
    params = SimParams(
        model_id=model_cfg.id,
        base_tokens=base_tokens,
        output_estimate=output_estimate,
        loops=loops,
        avg_tool_result_tokens=512,
        per_loop_overhead=model_cfg.per_loop_overhead,
        thinking_ratio=thinking_ratio,
        max_thinking_tokens=max_thinking_tokens,
        is_reasoning=model_cfg.is_reasoning,
        context_window=model_cfg.context_window,
    )

    sim_result = simulate_agent_loops(params)

    if not verbose:
        console.print("  [green]✓[/] Simulation complete")
    elif verbose:
        console.print(
            f"[dim]Simulation complete: "
            f"{sim_result.total_input_tokens:,} input, "
            f"{sim_result.total_output_tokens:,} output, "
            f"{sim_result.thinking_tokens:,} thinking[/]"
        )

    # ------------------------------------------------------------------
    # 8. Compute costs
    # ------------------------------------------------------------------
    if not verbose:
        console.print("[bold cyan]▶[/] Computing costs...")

    cost = compute_costs(sim_result, model_cfg)

    if not verbose:
        console.print(f"  [green]✓[/] Total cost: ${cost.total_cost:.6f}")
    elif verbose:
        console.print(f"[dim]Total cost: ${cost.total_cost:.6f}[/]")

    # ------------------------------------------------------------------
    # 9. Render output
    # ------------------------------------------------------------------
    if format == "json":
        json_output = render_json_output(scan_result, sim_result, cost)
        console.print(json_output, soft_wrap=True, markup=False, highlight=False)
    else:
        render_summary(scan_result, sim_result, cost, assembled=assembled, console=console)

    # ------------------------------------------------------------------
    # 10. Check cost limit
    # ------------------------------------------------------------------
    if cost_limit is not None and cost.total_cost > cost_limit:
        console.print(
            Panel(
                f"[red]Cost ${cost.total_cost:.4f} exceeds limit "
                f"${cost_limit:.4f} — exiting with code 1[/]",
                border_style="red",
            )
        )
        sys.exit(1)
