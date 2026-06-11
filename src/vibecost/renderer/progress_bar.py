"""Scan progress indicator using Rich progress bars."""

from __future__ import annotations

from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn


class ScanProgress:
    """Context-managed progress bar for the file-scanning phase.

    Usage::

        with ScanProgress(total=42) as bar:
            for _ in files:
                do_work()
                bar.update()
    """

    def __init__(self, total: int, description: str = "Scanning") -> None:
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        )
        self.task = self.progress.add_task(description, total=total)

    def update(self, advance: int = 1) -> None:
        """Advance the progress bar by *advance* steps (default 1)."""
        self.progress.update(self.task, advance=advance)

    def __enter__(self) -> ScanProgress:
        self.progress.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.progress.stop()
