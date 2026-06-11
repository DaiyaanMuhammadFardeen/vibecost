"""Content analysis — classify character composition of a file."""

from __future__ import annotations

import os
import re

from vibecost.types.scan import ContentProfile

# ---------------------------------------------------------------------------
# CJK Unicode ranges
# ---------------------------------------------------------------------------
_CJK_RANGES: list[tuple[int, int]] = [
    (0x4E00, 0x9FFF),   # CJK Unified Ideographs
    (0x3400, 0x4DBF),   # CJK Unified Ideographs Extension A
    (0x3040, 0x309F),   # Hiragana
    (0x30A0, 0x30FF),   # Katakana
    (0xAC00, 0xD7AF),   # Hangul Syllables
    (0xFF00, 0xFFEF),   # Full-width forms
    (0x3000, 0x303F),   # CJK Symbols and Punctuation
    (0x2E80, 0x2EFF),   # CJK Radicals Supplement
    (0x2F00, 0x2FDF),   # Kangxi Radicals
    (0x3100, 0x312F),   # Bopomofo
    (0x31A0, 0x31BF),   # Bopomofo Extended
    (0x31F0, 0x31FF),   # Katakana Phonetic Extensions
    (0xA000, 0xA4CF),   # Yi
    (0x1100, 0x11FF),   # Hangul Jamo
    (0xA960, 0xA97F),   # Hangul Jamo Extended-A
    (0xD7B0, 0xD7FF),   # Hangul Jamo Extended-B
]


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    for lo, hi in _CJK_RANGES:
        if lo <= code <= hi:
            return True
    return False


def _is_code_line(line: str) -> bool:
    """Heuristic: does *line* look like source code?"""
    stripped = line.strip()
    if not stripped:
        return False
    # Lines ending with a semicolon or brace
    if stripped[-1] in (";", "{", "}"):
        return True
    # Lines with indentation (tabs or 2+ spaces)
    if line.startswith(("\t", "  ")):
        return True
    # Lines containing common operators
    if re.search(r"[-=+*/%<>!&|^~?:]+", stripped):
        return True
    # Lines with common code constructs
    if re.search(
        r"\b(if|else|for|while|do|switch|case|return|def|class|import|from|function"
        r"|var|let|const|async|await|yield|try|catch|throw|raise|with|lambda)\b",
        stripped,
    ):
        return True
    return False


def _is_json_line(line: str) -> bool:
    """Heuristic: does *line* look like JSON content?"""
    stripped = line.strip()
    if not stripped:
        return False
    # Lines that are key-value pairs with colons and quotes
    if re.search(r'"[^"]*"\s*:', stripped):
        return True
    return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def profile_content(text: str, content_type: str = "") -> ContentProfile:
    """Analyse *text* and return a ``ContentProfile`` with character ratios.

    The profiler classifies every character into one of four overlapping
    categories (english, code, cjk, json) using heuristic rules and then
    computes ``*_ratio`` fields (category_chars / total_chars).

    Parameters
    ----------
    text
        The file contents to profile.
    content_type
        Optional content type hint (e.g. ``"python"``) — reserved for future
        refinement of heuristics.
    """
    total_chars = len(text)
    if total_chars == 0:
        return ContentProfile(total_chars=0)

    lines = text.splitlines(keepends=False)

    # Classify lines
    code_lines: set[int] = set()
    json_lines: set[int] = set()

    for idx, line in enumerate(lines):
        if _is_code_line(line):
            code_lines.add(idx)
        if _is_json_line(line):
            json_lines.add(idx)

    # Count characters per category
    english_chars = 0
    cjk_chars = 0
    code_chars = 0
    json_chars = 0

    for idx, line in enumerate(lines):
        for ch in line:
            if _is_cjk(ch):
                cjk_chars += 1
            elif ch.isascii() and (ch.isalpha() or ch.isspace() or ch in ".,!?;:'\"-()[]"):
                english_chars += 1

        if idx in code_lines:
            code_chars += len(line)
        if idx in json_lines:
            json_chars += len(line)

    # Avoid double-counting: if a character is CJK, it shouldn't be english
    # But our simple char counting already separates by is_cjk vs ascii alpha,
    # so there shouldn't be overlap. However, code/json lines overlap with
    # english/CJK chars — we keep the line-level counts additive.
    other_chars = total_chars - english_chars - cjk_chars - code_chars - json_chars
    other_chars = max(other_chars, 0)

    profile = ContentProfile(
        english_ratio=english_chars / total_chars,
        code_ratio=code_chars / total_chars,
        cjk_ratio=cjk_chars / total_chars,
        json_ratio=json_chars / total_chars,
        english_chars=english_chars,
        code_chars=code_chars,
        cjk_chars=cjk_chars,
        json_chars=json_chars,
        other_chars=other_chars,
        total_chars=total_chars,
    )
    return profile


# ---------------------------------------------------------------------------
# Content type classification
# ---------------------------------------------------------------------------

_CONTENT_TYPE_MAP: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".md": "markdown",
    ".txt": "text",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".html": "html",
    ".css": "css",
    ".scss": "scss",
    ".less": "less",
    ".xml": "xml",
    ".sql": "sql",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".fish": "shell",
    ".rb": "ruby",
    ".rs": "rust",
    ".go": "golang",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c_header",
    ".hpp": "cpp_header",
    ".swift": "swift",
    ".kt": "kotlin",
    ".vue": "vue",
    ".svelte": "svelte",
    ".astro": "astro",
    ".env": "dotenv",
    ".cfg": "config",
    ".ini": "ini",
    ".conf": "config",
    ".csv": "csv",
}


def classify_content_type(file_path: str) -> str:
    """Return a human-readable content type label for *file_path*.

    This is primarily the file extension (without dot), lowercased.
    Well-known extensions are mapped to friendlier names
    (``.py`` → ``"python"``, ``.js`` → ``"javascript"``, etc.).

    Files without an extension return ``"unknown"``.
    """
    _ext = os.path.splitext(file_path)[1].lower()
    if not _ext:
        return "unknown"
    return _CONTENT_TYPE_MAP.get(_ext, _ext.lstrip("."))
