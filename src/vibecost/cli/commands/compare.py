"""vibecost compare — compare token costs across multiple models."""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict

import click
from rich.console import Console
from rich.panel import Panel

from vibecost.cli.flags import (
    cost_limit_option,
    format_option,
    ignore_option,
    loops_option,
    output_estimate_option,
    providers_option,
    system_prompt_option,
    thinking_option,
    max_files_option,
    max_kb_option,
)
from vibecost.config.models import load_model, load_models, get_models_by_provider
from vibecost.config.user_config import load_user_config
from vibecost.renderer import render_comparison
from vibecost.scanner import walk_directory
from vibecost.simulation import (
    assemble_context,
    simulate_agent_loops,
)
from vibecost.costs import compute_costs, build_comparison_rows
from vibecost.types.cost import ComparisonResult
from vibecost.types.simulation import SimParams, THINKING_RATIOS

logger = logging.getLogger(__name__)


@click.command("compare")
@click.argument("directory", default=".", type=click.Path(exists=True))
@loops_option
@output_estimate_option
@thinking_option
@system_prompt_option
@max_files_option
@max_kb_option
@format_option
@cost_limit_option
@providers_option
@ignore_option
def compare(
    directory: str,
    loops: int,
    output_estimate: int,
    thinking: str | None,
    system_prompt: str | None,
    max_files: int | None,
    max_kb: int,
    format: str,
    cost_limit: float | None,
    providers: str | None,
    ignore: str | None,
) -> None:
    """Compare token costs across multiple models for DIRECTORY.

    Scans the directory once, then runs the simulation for every
    available model (or a filtered subset via --providers) and prints
    a comparison table sorted by total cost.
    """
    console = Console()

    # ------------------------------------------------------------------
    # 1. Load user config
    # ------------------------------------------------------------------
    user_config = load_user_config()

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
    # 3. Walk directory (once, shared across all models)
    # ------------------------------------------------------------------
    console.print("[bold cyan]▶[/] Scanning directory...")

    scan_result = walk_directory(
        directory,
        ignore_patterns=ignore_list,
        max_kb=max_kb,
        model_id="gpt-4o",  # default model for token counting
    )

    console.print(
        f"  [green]✓[/] Found {scan_result.total_files:,} files "
        f"({scan_result.total_tokens:,} tokens)"
    )

    # Optionally limit files
    if max_files is not None and max_files > 0:
        entries = list(scan_result.file_map.entries.items())
        if len(entries) > max_files:
            sorted_entries = sorted(entries, key=lambda x: x[0])
            limited = dict(sorted_entries[:max_files])
            scan_result.file_map.entries = limited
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
            console.print(Panel(
                f"[red]Error reading system prompt file:[/] {exc}",
                border_style="red",
            ))
            sys.exit(1)
    elif user_config.get("system_prompt_path"):
        sp_path = user_config["system_prompt_path"]
        if sp_path:
            try:
                with open(sp_path, "r", encoding="utf-8") as fh:
                    system_prompt_text = fh.read()
            except OSError:
                logger.warning("Could not read system prompt from %s", sp_path)

    # ------------------------------------------------------------------
    # 5. Determine models to compare
    # ------------------------------------------------------------------
    if providers:
        provider_list = [p.strip() for p in providers.split(",") if p.strip()]
        models = []
        for prov in provider_list:
            grouped = get_models_by_provider(prov)
            for m_list in grouped.values():
                models.extend(m_list)
        if not models:
            all_grouped = get_models_by_provider()
            available_providers = list(all_grouped.keys())
            msg = (
                f"[yellow]Warning: No models found for provider(s): {providers}[/]\n"
                f"[dim]Available providers: {', '.join(sorted(available_providers))}[/]"
            )
            console.print(Panel(msg, border_style="yellow"))
            sys.exit(0)
    else:
        all_models = load_models()
        models = list(all_models.values())

    if not models:
        console.print(Panel(
            "[red]No models available for comparison.[/]",
            border_style="red",
        ))
        sys.exit(1)

    console.print(f"[bold cyan]▶[/] Comparing {len(models)} models...")

    # ------------------------------------------------------------------
    # 6. Determine global thinking defaults
    # ------------------------------------------------------------------
    # Pre-compute the thinking ratio map so we don't re-compute per model
    # When --thinking is given it applies to all reasoning models uniformly;
    # otherwise each reasoning model uses its own defaults.
    cli_thinking_ratio: float | None = None
    cli_max_thinking: int = 32768
    if thinking:
        profile_key = thinking.upper()
        cli_thinking_ratio = THINKING_RATIOS.get(profile_key, 2.0)

    # ------------------------------------------------------------------
    # 7. Run simulation + cost for every model
    # ------------------------------------------------------------------
    cost_breakdowns = []

    # Assemble context once using the first model for overhead calculation
    # (overhead differences between models are negligible for this comparison)
    assembled = assemble_context(scan_result, system_prompt_text, models[0])
    base_tokens = assembled.total_tokens

    for model_cfg in models:
        # Determine thinking for this model
        if model_cfg.is_reasoning:
            if cli_thinking_ratio is not None:
                thinking_ratio = cli_thinking_ratio
                max_thinking_tokens = (
                    model_cfg.reasoning_defaults.max_thinking_tokens
                    if model_cfg.reasoning_defaults
                    else cli_max_thinking
                )
            else:
                if model_cfg.reasoning_defaults:
                    thinking_ratio = model_cfg.reasoning_defaults.thinking_ratio
                    max_thinking_tokens = model_cfg.reasoning_defaults.max_thinking_tokens
                else:
                    thinking_ratio = 2.0
                    max_thinking_tokens = 32768
        else:
            thinking_ratio = 0.0
            max_thinking_tokens = 0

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
        cost = compute_costs(sim_result, model_cfg)
        cost_breakdowns.append(cost)

    # ------------------------------------------------------------------
    # 8. Build comparison and render
    # ------------------------------------------------------------------
    model_providers = {m.id: m.provider for m in models}
    rows = build_comparison_rows(cost_breakdowns, model_providers)
    comparison = ComparisonResult(
        directory=directory,
        output_estimate=output_estimate,
        rows=rows,
    )

    # Header panel
    unique_providers = len(set(m.provider for m in models))
    console.print()
    console.print(Panel(
        f"[bold cyan]📊 Model Comparison[/]\n"
        f"[dim]Directory:[/] {directory}\n"
        f"[dim]Models:[/] {len(models)} models across {unique_providers} providers\n"
        f"[dim]Files:[/] {scan_result.total_files:,}  |  "
        f"[dim]Tokens:[/] {scan_result.total_tokens:,}",
        border_style="cyan",
    ))
    console.print()

    if format == "json":
        payload = asdict(comparison)
        # Add provider info from models
        model_providers = {m.id: m.provider for m in models}
        for row in payload.get("rows", []):
            row["provider"] = model_providers.get(row["model_id"], "")
        console.print(json.dumps(payload, indent=2, default=str), soft_wrap=True, markup=False, highlight=False)
    else:
        render_comparison(comparison, console=console)

    # ------------------------------------------------------------------
    # 9. Check cost limit
    # ------------------------------------------------------------------
    if cost_limit is not None:
        exceeded = [cb for cb in cost_breakdowns if cb.total_cost > cost_limit]
        if exceeded:
            names = ", ".join(cb.model_id for cb in exceeded)
            console.print(
                f"[red]Cost limit ${cost_limit:.4f} exceeded by: {names}[/]"
            )
            sys.exit(1)
