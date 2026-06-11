"""Scan-related type definitions for file scanning and tokenization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class ContentProfile:
    """Composition ratios of a file's content."""
    english_ratio: float = 0.0
    code_ratio: float = 0.0
    cjk_ratio: float = 0.0
    json_ratio: float = 0.0
    english_chars: int = 0
    code_chars: int = 0
    cjk_chars: int = 0
    json_chars: int = 0
    other_chars: int = 0
    total_chars: int = 0

    @property
    def dominant(self) -> str:
        """Return the dominant content type label."""
        ratios: dict[str, float] = {
            "code": self.code_ratio,
            "english": self.english_ratio,
            "json": self.json_ratio,
            "cjk": self.cjk_ratio,
        }
        return max(ratios, key=lambda k: ratios[k])  # type: ignore[arg-type]


@dataclass
class WalkResult:
    """Result of walking a single file."""
    file_path: str
    relative_path: str
    size_bytes: int


@dataclass
class FileEntry:
    """A single file with its token count and profile."""
    path: str
    relative_path: str
    size_bytes: int
    char_count: int
    tokens: int
    content_type: str  # file extension or special type
    profile: ContentProfile | None = None
    is_binary: bool = False


@dataclass
class FileMap:
    """Map of relative file paths to FileEntry, plus aggregates."""
    entries: Dict[str, FileEntry] = field(default_factory=dict)
    total_files: int = 0
    total_tokens: int = 0
    total_size_bytes: int = 0
    total_char_count: int = 0
    skipped_binary: int = 0
    skipped_ignored: int = 0

    def add_file(self, entry: FileEntry) -> None:
        self.entries[entry.relative_path] = entry
        self.total_files += 1
        self.total_tokens += entry.tokens
        self.total_size_bytes += entry.size_bytes
        self.total_char_count += entry.char_count

    def get_file(self, relative_path: str) -> FileEntry | None:
        return self.entries.get(relative_path)


@dataclass
class ScanResult:
    """Complete result of scanning a directory."""
    directory: str
    total_files: int
    skipped_binary: int
    skipped_ignored: int
    total_size_bytes: int
    total_char_count: int
    total_tokens: int
    file_map: FileMap
