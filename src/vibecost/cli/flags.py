"""Shared click option decorators for vibecost CLI commands."""

import click

model_option = click.option(
    "-m", "--model",
    default="gpt-4o",
    help="Model ID to use for estimation",
)

loops_option = click.option(
    "-l", "--loops",
    type=int,
    default=1,
    help="Number of agent loop iterations",
)

output_estimate_option = click.option(
    "-o", "--output-estimate",
    type=int,
    default=2000,
    help="Estimated output tokens per loop",
)

thinking_option = click.option(
    "-t", "--thinking",
    type=click.Choice(["light", "standard", "deep", "maximum"]),
    help="Reasoning effort profile",
)

system_prompt_option = click.option(
    "-s", "--system-prompt",
    type=click.Path(exists=True),
    help="Path to system prompt file",
)

max_files_option = click.option(
    "--max-files",
    type=int,
    help="Maximum files to scan",
)

max_kb_option = click.option(
    "--max-kb",
    type=int,
    default=512,
    help="Maximum file size in KB",
)

verbose_option = click.option(
    "--verbose",
    is_flag=True,
    help="Verbose output",
)

format_option = click.option(
    "-f", "--format",
    type=click.Choice(["terminal", "json"]),
    default="terminal",
    help="Output format",
)

cost_limit_option = click.option(
    "--cost-limit",
    type=float,
    help="Exit with code 1 if cost exceeds limit",
)

providers_option = click.option(
    "-p", "--providers",
    help="Comma-separated provider filter",
)

ignore_option = click.option(
    "-i", "--ignore",
    help="Comma-separated ignore patterns",
)
