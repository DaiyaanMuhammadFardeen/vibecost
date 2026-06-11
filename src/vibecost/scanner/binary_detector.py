"""Binary file detection via extension and magic-byte heuristics."""

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# Known binary extensions (fast path)
# ---------------------------------------------------------------------------
BINARY_EXTENSIONS: frozenset[str] = frozenset({
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".ico",
    ".webp",
    ".mp3",
    ".mp4",
    ".wav",
    ".ogg",
    ".mov",
    ".avi",
    ".pdf",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".ppt",
    ".pptx",
    ".zip",
    ".tar",
    ".gz",
    ".bz2",
    ".xz",
    ".7z",
    ".rar",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".bin",
    ".dat",
    ".ttf",
    ".otf",
    ".woff",
    ".woff2",
    ".eot",
    ".o",
    ".a",
    ".lib",
    ".obj",
    ".pyc",
    ".pyo",
    ".pyd",
    ".DS_Store",
    ".gitkeep",
    ".wasm",
})

# ---------------------------------------------------------------------------
# Known text extensions
# ---------------------------------------------------------------------------
TEXT_EXTENSIONS: frozenset[str] = frozenset({
    ".py",
    ".js",
    ".ts",
    ".md",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".cfg",
    ".ini",
    ".conf",
    ".sh",
    ".bash",
    ".zsh",
    ".fish",
    ".env",
    ".csv",
    ".xml",
    ".html",
    ".css",
    ".scss",
    ".less",
    ".sql",
    ".rb",
    ".rs",
    ".go",
    ".java",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".swift",
    ".kt",
    ".tsx",
    ".jsx",
    ".vue",
    ".svelte",
    ".astro",
    ".mjs",
    ".cjs",
    ".mts",
    ".cts",
})

# ---------------------------------------------------------------------------
# Magic byte signatures
# ---------------------------------------------------------------------------
MAGIC_BYTES: dict[bytes, str] = {
    b"\x89PNG\r\n\x1a\n": "png",
    b"\xff\xd8\xff": "jpeg",
    b"%PDF": "pdf",
    b"PK": "zip",
    b"GIF8": "gif",
    b"BM": "bmp",
}

_MAGIC_MAX_LEN: int = max(len(sig) for sig in MAGIC_BYTES)


def is_binary_file(file_path: str) -> bool:
    """Return ``True`` if *file_path* appears to be a binary file.

    Checks the file extension first (fast path), then falls back to reading
    the first few bytes and comparing against known magic byte signatures.
    """
    _ext = os.path.splitext(file_path)[1].lower()

    # Fast path — known binary extension
    if _ext in BINARY_EXTENSIONS:
        return True

    # Fast path — known text extension
    if _ext in TEXT_EXTENSIONS:
        return False

    # Fallback — magic bytes
    try:
        with open(file_path, "rb") as fh:
            header = fh.read(_MAGIC_MAX_LEN)
    except OSError:
        # If we can't read it, conservatively treat as binary
        return True

    for signature in MAGIC_BYTES:
        if header.startswith(signature):
            return True

    # If the file contains a null byte, it is likely binary
    if b"\x00" in header:
        return True

    return False


def is_text_extension(ext: str) -> bool | None:
    """Check whether *ext* is a known text or binary extension.

    Parameters
    ----------
    ext
        File extension including the leading dot (e.g. ``.py``).

    Returns
    -------
    bool or None
        ``True`` for known text extensions,
        ``False`` for known binary extensions,
        ``None`` when unknown.
    """
    ext_lower = ext.lower()
    if ext_lower in TEXT_EXTENSIONS:
        return True
    if ext_lower in BINARY_EXTENSIONS:
        return False
    return None
