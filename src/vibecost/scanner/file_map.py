"""File-map utilities — assemble ``ScanResult`` and ``FileMap`` from walk data."""

from __future__ import annotations

import logging
import warnings

from vibecost.scanner.walker import walk_directory
from vibecost.types.scan import FileMap, ScanResult, WalkResult

logger = logging.getLogger(__name__)


def build_scan_result(file_map: FileMap, directory: str) -> ScanResult:
    """Build a ``ScanResult`` from a completed ``FileMap``.

    This is useful when a ``FileMap`` has been constructed externally or
    incrementally and you need to wrap it into a ``ScanResult``.

    Parameters
    ----------
    file_map
        The populated file map.
    directory
        The root directory that was scanned.

    Returns
    -------
    ScanResult
        Aggregated result referencing the same ``FileMap`` instance.
    """
    return ScanResult(
        directory=directory,
        total_files=file_map.total_files,
        skipped_binary=file_map.skipped_binary,
        skipped_ignored=file_map.skipped_ignored,
        total_size_bytes=file_map.total_size_bytes,
        total_char_count=file_map.total_char_count,
        total_tokens=file_map.total_tokens,
        file_map=file_map,
    )


def build_file_map(
    walk_results: list[WalkResult],
    model_id: str = "gpt-4o",
) -> FileMap:
    """Build a ``FileMap`` from walk results.

    .. deprecated::
        This function is kept for compatibility. New code should call
        ``walk_directory()`` directly, which returns a ``ScanResult``
        containing a fully populated ``FileMap``.

    Parameters
    ----------
    walk_results
        List of ``WalkResult`` instances (unused — kept for signature compat).
    model_id
        Model identifier for token counting (unused — kept for signature
        compat).

    Returns
    -------
    FileMap
        An empty ``FileMap``.  The legacy interface is a no-op.
    """
    warnings.warn(
        "build_file_map() is deprecated. Use walk_directory() directly.",
        DeprecationWarning,
        stacklevel=2,
    )
    # The original contract was to process WalkResult items, but the current
    # architecture delegates all scanning to walk_directory().  We issue a
    # deprecation warning and return an empty FileMap as a placeholder.
    logger.warning(
        "build_file_map() called with %d walk results; returning empty FileMap. "
        "Use walk_directory() instead.",
        len(walk_results),
    )
    return FileMap()
