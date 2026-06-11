"""vibecost prompt — predict what files and tools an AI would use."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict

import click
import rich.box
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from vibecost.cli.flags import (
    format_option,
    max_files_option,
    model_option,
    thinking_option,
)
from vibecost.config.models import load_model
from vibecost.prompt import predict_prompt
from vibecost.scanner import walk_directory


# ------------------------------------------------------------------
# Visual helpers
# ------------------------------------------------------------------


def _relevance_bar(score: float, width: int = 12) -> str:
    """Render a horizontal bar showing relevance score."""
    filled = int(score * width)
    filled = max(0, min(filled, width))
    bar = "█" * filled + "░" * (width - filled)
    if score >= 0.8:
        return f"[green]{bar}[/]"
    elif score >= 0.5:
        return f"[yellow]{bar}[/]"
    else:
        return f"[dim]{bar}[/]"


def _style_filepath(path: str) -> str:
    """Color-code a file path based on its extension."""
    ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    code_exts = {"py", "js", "ts", "tsx", "jsx", "rs", "go", "java", "c", "cpp", "h"}
    doc_exts = {"md", "rst", "txt"}
    config_exts = {"json", "yaml", "yml", "toml", "cfg", "ini"}
    style_exts = {"css", "scss", "html"}
    if ext in code_exts:
        return f"[cyan]{path}[/]"
    elif ext in doc_exts:
        return f"[green]{path}[/]"
    elif ext in config_exts:
        return f"[yellow]{path}[/]"
    elif ext in style_exts:
        return f"[magenta]{path}[/]"
    return path


def _tool_emoji(tool_name: str) -> str:
    """Pick an emoji for a tool based on its name keywords."""
    name_lower = tool_name.lower()
    if any(kw in name_lower for kw in ("read", "write", "edit", "search", "glob", "grep", "find")):
        return "📁"
    elif any(kw in name_lower for kw in ("fetch", "request", "browse", "search", "curl", "web")):
        return "🌐"
    elif any(kw in name_lower for kw in ("run", "exec", "bash", "shell", "python", "node")):
        return "⚡"
    elif any(kw in name_lower for kw in ("query", "sql", "db", "mongo", "postgres")):
        return "🗄️"
    elif any(kw in name_lower for kw in ("message", "email", "slack", "discord")):
        return "💬"
    return "🔧"


@click.command("prompt")
@click.argument("query")
@click.option(
    "--dir", "directory",
    default=".",
    type=click.Path(exists=True),
    help="Project directory to scan",
)
@model_option
@thinking_option
@click.option(
    "--mcp-tools", "mcp_tools_path",
    type=click.Path(exists=True),
    help="Path to custom MCP tools config",
)
@max_files_option
@format_option
def prompt(
    query: str,
    directory: str,
    model: str,
    thinking: str | None,
    mcp_tools_path: str | None,
    max_files: int | None,
    format: str,
) -> None:
    """Predict what files and tools an AI would use for a given QUERY.

    Scans the project directory to understand available files, then
    predicts which files are relevant and which MCP tools would be
    invoked to fulfill the query.
    """
    console = Console()

    # ------------------------------------------------------------------
    # 1. Load model
    # ------------------------------------------------------------------
    try:
        model_cfg = load_model(model)
    except KeyError as exc:
        console.print(f"[red]Error:[/] {exc}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Scan directory
    # ------------------------------------------------------------------
    console.print(f"[dim]Scanning directory: {directory}[/]")

    scan_result = walk_directory(
        directory,
        model_id=model_cfg.id,
    )

    console.print(
        f"[dim]Found {scan_result.total_files} files, "
        f"{scan_result.total_tokens:,} tokens[/]"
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
    # 3. Get prediction
    # ------------------------------------------------------------------
    reasoning_profile = thinking or "standard"

    prediction = predict_prompt(
        query=query,
        scan_result=scan_result,
        model=model_cfg,
        mcp_tools_path=mcp_tools_path,
        max_files=max_files or 10,
        reasoning_profile=reasoning_profile,
    )

    # ------------------------------------------------------------------
    # 4. Render output
    # ------------------------------------------------------------------
    if format == "json":
        payload = asdict(prediction)
        console.print(json.dumps(payload, indent=2, default=str))
        return

    # -- Header
    header = Panel(
        f"[bold cyan]🔮 Prompt Prediction[/]\n"
        f"[dim]Model:[/] {prediction.model_id}  |  "
        f"[dim]Reasoning:[/] {prediction.reasoning_profile}\n"
        f"[dim]Query:[/] {prediction.query}\n"
        f"[dim]Files scanned:[/] {scan_result.total_files:,}  |  "
        f"[dim]Tokens scanned:[/] {scan_result.total_tokens:,}",
        border_style="cyan",
    )
    console.print()
    console.print(header)
    console.print()

    # -- Confidence indicator
    confidence_pct = len(prediction.predicted_files) / max(scan_result.total_files, 1) * 100
    if confidence_pct < 1:
        style = "green"
    elif confidence_pct < 5:
        style = "yellow"
    else:
        style = "dim"
    console.print(
        f"[{style}]Selected {len(prediction.predicted_files)}/{scan_result.total_files} files "
        f"({confidence_pct:.1f}%)[/]"
    )
    console.print()

    # -- Predicted files
    if prediction.predicted_files:
        file_table = Table(
            title="Predicted Files",
            title_style="bold",
            show_edge=True,
            padding=(0, 1),
            box=rich.box.ROUNDED,
        )
        file_table.add_column("#", justify="right", style="dim")
        file_table.add_column("File", style="bold")
        file_table.add_column("Relevance", justify="right")
        file_table.add_column("Relevance Bar")
        file_table.add_column("Tokens", justify="right")
        file_table.add_column("Reason")

        for idx, pf in enumerate(prediction.predicted_files, start=1):
            score_str = f"{pf.relevance_score:.0%}" if pf.relevance_score <= 1.0 else f"{pf.relevance_score:.1f}"
            file_table.add_row(
                str(idx),
                _style_filepath(pf.relative_path),
                score_str,
                _relevance_bar(pf.relevance_score),
                f"{pf.tokens:,}" if pf.tokens else "-",
                pf.reason,
            )

        console.print(file_table)
        console.print()
    else:
        console.print("[yellow]📭 No files predicted for this query.[/]")
        console.print()

    # -- Predicted MCP tool calls
    if prediction.predicted_calls:
        tool_table = Table(
            title="Predicted Tool Calls",
            title_style="bold",
            show_edge=True,
            padding=(0, 1),
            box=rich.box.ROUNDED,
        )
        tool_table.add_column("#", justify="right", style="dim")
        tool_table.add_column("Tool", style="bold")
        tool_table.add_column("Arguments")
        tool_table.add_column("Result Tokens", justify="right")

        for idx, pc in enumerate(prediction.predicted_calls, start=1):
            args_str = ", ".join(
                f"{k}={v}" for k, v in pc.arguments.items()
            ) if pc.arguments else "-"
            tool_table.add_row(
                str(idx),
                f"{_tool_emoji(pc.tool_name)}  {pc.tool_name}",
                args_str,
                f"{pc.result_tokens:,}",
            )

        console.print(tool_table)
        console.print()
    else:
        console.print("[dim]No tool calls predicted.[/]")
        console.print()

    # -- Token & cost summary
    summary_table = Table(
        title="Estimated Usage",
        title_style="bold",
        box=None,
        show_header=False,
        padding=(0, 2),
    )
    summary_table.add_column("Metric", style="dim")
    summary_table.add_column("Value", justify="right")

    summary_table.add_row("Total input tokens", f"{prediction.total_input_tokens:,}")
    summary_table.add_row("Total output tokens", f"{prediction.total_output_tokens:,}")
    if prediction.thinking_tokens:
        summary_table.add_row("Thinking tokens", f"{prediction.thinking_tokens:,}")

    input_rate = model_cfg.pricing.input_per_million / 1_000_000
    output_rate = model_cfg.pricing.output_per_million / 1_000_000
    estimated_input_cost = prediction.total_input_tokens * input_rate
    estimated_output_cost = prediction.total_output_tokens * output_rate
    estimated_total = estimated_input_cost + estimated_output_cost

    summary_table.add_row("")
    summary_table.add_row(
        "[bold]Estimated cost[/]",
        f"[bold]${estimated_total:.4f}[/]",
    )

    summary_panel = Panel(
        summary_table,
        title="💰 Estimated Usage",
        border_style="green",
        padding=(1, 2),
    )
    console.print(summary_panel)
    console.print()
