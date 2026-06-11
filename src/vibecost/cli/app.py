"""vibecost CLI entry point — click group and main()."""

import click

from vibecost.cli.commands.compare import compare as _compare
from vibecost.cli.commands.init import init as _init
from vibecost.cli.commands.profile import profile as _profile
from vibecost.cli.commands.prompt import prompt as _prompt
from vibecost.cli.commands.scan import scan as _scan


@click.group()
@click.version_option(version="0.2.0", prog_name="vibecost")
def cli() -> None:
    """vibecost — prompt-based token estimation and LLM cost simulation."""
    pass


# Register commands
cli.add_command(_scan)
cli.add_command(_compare)
cli.add_command(_init)
cli.add_command(_profile)
cli.add_command(_prompt)


def main() -> None:
    """Entry point for the CLI (called from ``__main__`` or console_scripts)."""
    cli()
