"""Directory walker — traverse a directory tree, classify, and token-count files."""

from __future__ import annotations

import logging
import os

import pathspec

from vibecost.scanner.binary_detector import is_binary_file
from vibecost.scanner.content_profiler import classify_content_type, profile_content
from vibecost.scanner.gitignore import load_gitignore_patterns
from vibecost.tokenizers.dispatch import count_tokens
from vibecost.types.scan import FileEntry, FileMap, ScanResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default patterns always ignored
# ---------------------------------------------------------------------------
_DEFAULT_IGNORE_PATTERNS: list[str] = [
    "node_modules/**",
    ".git/**",
    "dist/**",
    ".vibecost/**",
    ".venv/**",
    "__pycache__/**",
    "*.pyc",
    ".DS_Store",
]


def walk_directory(
    directory: str,
    ignore_patterns: list[str] | None = None,
    max_kb: int = 512,
    model_id: str = "gpt-4o",
) -> ScanResult:
    """Walk *directory*, tokenise every non-ignored, non-binary file.

    Steps
    -----
    1. Resolve *directory* to an absolute path.
    2. Build a combined set of ignore patterns from:
       - Built-in defaults (``node_modules/``, ``.git/``, …)
       - User-supplied *ignore_patterns* argument
       - Any ``.gitignore`` files found under *directory*
    3. Compile all patterns into a ``pathspec.PathSpec``.
    4. Walk the directory with ``os.walk``, skipping files/dirs matched by
       the ``PathSpec``.
    5. For each non-ignored file:
       - Skip if larger than *max_kb* × 1024 bytes.
       - Skip (and count) if detected as binary.
       - Read text content, profile it, count tokens via
         ``vibecost.tokenizers.dispatch.count_tokens``.
       - Build a ``FileEntry`` and add it to the ``FileMap``.
    6. Return a ``ScanResult`` with all aggregates.

    Parameters
    ----------
    directory
        Root directory to scan.
    ignore_patterns
        Additional gitwildmatch patterns to ignore.
    max_kb
        Maximum file size in kilobytes. Larger files are skipped.
    model_id
        Model identifier passed to ``count_tokens`` for token counting.

    Returns
    -------
    ScanResult
        Aggregated scan results including the ``FileMap``.
    """
    root = os.path.abspath(directory)

    # ---- Build ignore patterns -------------------------------------------
    all_patterns: list[str] = list(_DEFAULT_IGNORE_PATTERNS)

    if ignore_patterns:
        all_patterns.extend(ignore_patterns)

    # Add patterns from .gitignore files
    try:
        all_patterns.extend(load_gitignore_patterns(root))
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Failed to load .gitignore patterns: %s", exc)

    spec = pathspec.PathSpec.from_lines("gitwildmatch", all_patterns)

    # ---- Walk ------------------------------------------------------------
    file_map = FileMap()
    skipped_binary = 0
    skipped_ignored = 0
    skipped_size = 0
    max_bytes = max_kb * 1024

    for current_root, dirs, files in os.walk(root, followlinks=False):
        # Compute relative paths for directories and prune ignored dirs
        rel_root = os.path.relpath(current_root, root)
        if rel_root == ".":
            rel_root = ""

        # Prune directories that match ignore patterns
        filtered_dirs: list[str] = []
        for d in dirs:
            if rel_root:
                rel_dir_path = os.path.join(rel_root, d)
            else:
                rel_dir_path = d

            # PathSpec match_file expects paths with forward slashes
            rel_dir_posix = rel_dir_path.replace(os.sep, "/")

            # Also check with trailing slash for directory match
            if spec.match_file(rel_dir_posix) or spec.match_file(rel_dir_posix + "/"):
                skipped_ignored += 1
                logger.debug("Ignored directory: %s", rel_dir_posix)
                continue
            filtered_dirs.append(d)
        dirs[:] = filtered_dirs

        # Process files
        for fname in files:
            if rel_root:
                rel_file_path = os.path.join(rel_root, fname)
            else:
                rel_file_path = fname

            rel_file_posix = rel_file_path.replace(os.sep, "/")

            # Check ignore patterns
            if spec.match_file(rel_file_posix):
                skipped_ignored += 1
                logger.debug("Ignored file: %s", rel_file_posix)
                continue

            abs_file_path = os.path.join(current_root, fname)

            # Check size
            try:
                st = os.stat(abs_file_path)
            except OSError:
                skipped_ignored += 1
                continue

            if st.st_size > max_bytes:
                skipped_size += 1
                logger.debug("Skipped (too large): %s (%d bytes)", rel_file_posix, st.st_size)
                continue

            # Check binary
            try:
                if is_binary_file(abs_file_path):
                    skipped_binary += 1
                    file_map.skipped_binary += 1
                    # Still record a binary entry so the file map is complete
                    entry = FileEntry(
                        path=abs_file_path,
                        relative_path=rel_file_posix,
                        size_bytes=st.st_size,
                        char_count=0,
                        tokens=0,
                        content_type=classify_content_type(abs_file_path),
                        is_binary=True,
                    )
                    file_map.add_file(entry)
                    logger.debug("Binary file: %s", rel_file_posix)
                    continue
            except OSError:
                skipped_ignored += 1
                continue

            # Read text content
            try:
                with open(abs_file_path, "r", encoding="utf-8", errors="replace") as fh:
                    content = fh.read()
            except OSError:
                skipped_ignored += 1
                continue

            # Profile content
            content_type = classify_content_type(abs_file_path)
            profile = profile_content(content, content_type)

            # Count tokens
            try:
                tokens = count_tokens(content, model_id, profile)
            except Exception:
                logger.warning("Token counting failed for %s; using 0", rel_file_posix)
                tokens = 0

            entry = FileEntry(
                path=abs_file_path,
                relative_path=rel_file_posix,
                size_bytes=st.st_size,
                char_count=len(content),
                tokens=tokens,
                content_type=content_type,
                profile=profile,
                is_binary=False,
            )
            file_map.add_file(entry)

    file_map.skipped_ignored = skipped_ignored

    return ScanResult(
        directory=root,
        total_files=file_map.total_files,
        skipped_binary=skipped_binary,
        skipped_ignored=skipped_ignored + skipped_size,
        total_size_bytes=file_map.total_size_bytes,
        total_char_count=file_map.total_char_count,
        total_tokens=file_map.total_tokens,
        file_map=file_map,
    )
