"""Scanner — file-system scanning, gitignore handling, and content profiling."""

from __future__ import annotations

from vibecost.scanner.binary_detector import (
    BINARY_EXTENSIONS,
    MAGIC_BYTES,
    TEXT_EXTENSIONS,
    is_binary_file,
    is_text_extension,
)
from vibecost.scanner.content_profiler import (
    classify_content_type,
    profile_content,
)
from vibecost.scanner.file_map import (
    build_file_map,
    build_scan_result,
)
from vibecost.scanner.gitignore import (
    find_gitignore_files,
    load_gitignore_patterns,
    parse_gitignore,
)
from vibecost.scanner.walker import (
    walk_directory,
)

__all__ = [
    # gitignore
    "parse_gitignore",
    "find_gitignore_files",
    "load_gitignore_patterns",
    # binary_detector
    "BINARY_EXTENSIONS",
    "TEXT_EXTENSIONS",
    "MAGIC_BYTES",
    "is_binary_file",
    "is_text_extension",
    # content_profiler
    "profile_content",
    "classify_content_type",
    # file_map
    "build_file_map",
    "build_scan_result",
    # walker
    "walk_directory",
]
