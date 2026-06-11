"""Command registration for vibecost CLI."""

from vibecost.cli.commands.scan import scan
from vibecost.cli.commands.compare import compare
from vibecost.cli.commands.init import init
from vibecost.cli.commands.profile import profile
from vibecost.cli.commands.prompt import prompt

__all__ = [
    "scan",
    "compare",
    "init",
    "profile",
    "prompt",
]
