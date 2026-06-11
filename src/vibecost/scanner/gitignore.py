"""Gitignore file parsing and pattern discovery."""

from __future__ import annotations

import os


def parse_gitignore(gitignore_path: str) -> list[str]:
    """Read a ``.gitignore`` file and return non-empty, non-comment lines.

    Negation patterns (leading ``!``) are kept as-is.
    """
    patterns: list[str] = []
    with open(gitignore_path, "r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                continue
            patterns.append(line)
    return patterns


_SKIP_DIRS = frozenset({".git", "node_modules", ".venv", "__pycache__", "dist", ".vibecost"})


def find_gitignore_files(directory: str) -> list[str]:
    """Recursively find all ``.gitignore`` files under *directory*.

    Skips common ignored directories (``.git``, ``node_modules``, ``.venv``,
    etc.) to avoid picking up patterns from generated environments.
    """
    results: list[str] = []
    for root, dirs, files in os.walk(directory, followlinks=False):
        # Prune known non-project dirs
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        if ".gitignore" in files:
            results.append(os.path.join(root, ".gitignore"))
    return results


def load_gitignore_patterns(directory: str) -> list[str]:
    """Find and parse all ``.gitignore`` files under *directory*.

    Returns a flattened list of all patterns found.
    """
    all_patterns: list[str] = []
    for gitignore_path in find_gitignore_files(directory):
        try:
            all_patterns.extend(parse_gitignore(gitignore_path))
        except (OSError, UnicodeDecodeError):
            # Skip unreadable gitignore files
            pass
    return all_patterns
