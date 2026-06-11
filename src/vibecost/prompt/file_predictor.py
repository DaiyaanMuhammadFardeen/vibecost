"""File prediction based on query keywords and scan results."""

from __future__ import annotations

import re
import os
from typing import List

from vibecost.types.prompt import PredictedFile, PredictedCall
from vibecost.types.scan import ScanResult

# Mapping from query keywords to relevant file extensions.
# Used in predict_files for extension-relevance scoring.
_EXTENSION_MAP: dict[str, set[str]] = {
    "python": {".py", ".pyi", ".pyx", ".pxd", ".pxi"},
    "javascript": {".js", ".jsx", ".mjs", ".cjs"},
    "typescript": {".ts", ".tsx", ".mts", ".cts"},
    "js": {".js", ".jsx", ".mjs", ".cjs"},
    "ts": {".ts", ".tsx", ".mts", ".cts"},
    "html": {".html", ".htm", ".xhtml"},
    "css": {".css", ".scss", ".sass", ".less"},
    "rust": {".rs", ".rlib"},
    "go": {".go"},
    "java": {".java", ".jar", ".gradle", ".kt"},
    "cpp": {".cpp", ".cxx", ".cc", ".c", ".h", ".hpp"},
    "c": {".c", ".h"},
    "ruby": {".rb", ".erb"},
    "php": {".php", ".phtml"},
    "swift": {".swift"},
    "kotlin": {".kt", ".kts"},
    "sql": {".sql", ".ddl", ".dml"},
    "shell": {".sh", ".bash", ".zsh"},
    "yaml": {".yaml", ".yml"},
    "json": {".json", ".jsonc"},
    "markdown": {".md", ".mdx", ".markdown"},
    "doc": {".md", ".mdx", ".rst", ".txt", ".doc", ".docx"},
    "config": {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf"},
    "test": {".test.py", "_test.py", ".spec.js", "_test.go", ".test.go"},
}

# Content type keywords
_CODE_KEYWORDS = {
    "implement", "function", "class", "method", "code", "write", "program",
    "develop", "refactor", "fix", "bug", "feature", "api", "endpoint",
    "route", "handler", "middleware", "component", "module",
}

_DOC_KEYWORDS = {
    "documentation", "doc", "readme", "explain", "describe", "overview",
    "guide", "tutorial", "manual", "spec", "specification",
}


def _tokenize(text: str) -> list[str]:
    """Split text into lowercase keywords, removing punctuation."""
    text = text.lower()
    # Split on whitespace and punctuation
    tokens = re.split(r"[^a-z0-9_./-]+", text)
    return [t for t in tokens if t and len(t) >= 2]


def _file_extension(path: str) -> str:
    """Return the file extension including the dot, lowercased."""
    _, ext = os.path.splitext(path)
    return ext.lower()


def predict_files(
    query: str,
    scan_result: ScanResult,
    max_files: int = 10,
) -> list[PredictedFile]:
    """Predict which files are relevant to the query using keyword scoring.

    Scoring factors (per file):
        - Keyword matches in file path/name (weight 0.3 per match, capped at 1.0)
        - Keyword matches in content type / extension (weight 0.15)
        - Content type relevance (code vs doc keywords) (weight 0.15)
        - Keyword matches in content preview (weight 0.2 per match)

    Total score = sum(weights) / max(1, num_keywords), normalised to 0-1.
    """
    if not query or not scan_result.file_map.entries:
        return []

    keywords = _tokenize(query)
    if not keywords:
        return []

    num_keywords = len(keywords)
    scored: list[tuple[float, PredictedFile]] = []

    # Pre-compute checks to avoid repeated work
    query_lower = query.lower()
    has_code_keyword = any(kw in _CODE_KEYWORDS for kw in keywords)
    has_doc_keyword = any(kw in _DOC_KEYWORDS for kw in keywords)

    for rel_path, entry in scan_result.file_map.entries.items():
        score = 0.0
        reasons: list[str] = []
        path_lower = rel_path.lower()
        fname_lower = os.path.basename(rel_path).lower()
        ext = _file_extension(rel_path)

        # --- 1. Keyword matches in file path / name (weight 0.3 each, cap 1.0) ---
        path_match_count = 0
        for kw in keywords:
            if kw in path_lower:
                path_match_count += 1

        if path_match_count > 0:
            path_score = min(path_match_count * 0.3, 1.0)
            score += path_score
            for kw in keywords:
                if kw in path_lower:
                    reasons.append(f"Keyword '{kw}' found in path")
                    break  # one reason is enough

        # --- 2. Extension relevance (weight 0.15) ---
        ext_score = 0.0
        ext_reason = ""
        for kw in keywords:
            if kw in _EXTENSION_MAP and ext in _EXTENSION_MAP[kw]:
                ext_score = 0.15
                ext_reason = f"Extension .{ext.lstrip('.')} relevant to '{kw}'"
                break

        # Also reward if the file extension keyword appears literally
        if ext_score == 0.0 and ext.strip(".") in keywords:
            ext_score = 0.15
            ext_reason = f"Extension '{ext}' matches query"
        score += ext_score
        if ext_reason:
            reasons.append(ext_reason)

        # --- 3. Content type match (code vs doc keywords) (weight 0.15) ---
        content_score = 0.0
        content_reason = ""
        if has_code_keyword and ext in {".py", ".js", ".ts", ".jsx", ".tsx", ".rs", ".go",
                                          ".java", ".c", ".cpp", ".h", ".hpp", ".rb",
                                          ".php", ".swift", ".kt", ".scala"}:
            content_score = 0.15
            content_reason = "Code file relevant to implementation query"
        elif has_doc_keyword and ext in {".md", ".mdx", ".rst", ".txt"}:
            content_score = 0.15
            content_reason = "Documentation file relevant to doc query"
        score += content_score
        if content_reason:
            reasons.append(content_reason)

        # --- 4. Content preview keyword matches (weight 0.2 each, cap 1.0) ---
        if entry.is_binary is False and entry.size_bytes > 0:
            try:
                with open(entry.path, "r", encoding="utf-8", errors="replace") as fh:
                    preview = fh.read(2000).lower()
                content_match_count = 0
                matched_kws = set()
                for kw in keywords:
                    if kw in preview and kw not in matched_kws:
                        content_match_count += 1
                        matched_kws.add(kw)
                if content_match_count > 0:
                    content_preview_score = min(content_match_count * 0.2, 1.0)
                    score += content_preview_score
                    reasons.append(
                        f"Content matches {content_match_count} keyword(s)"
                    )
            except OSError:
                pass  # Skip unreadable files

        # --- Normalise ---
        total_score = score / max(1, num_keywords)
        # Clamp to 0-1
        total_score = max(0.0, min(1.0, total_score))

        if total_score > 0.0:
            # Build a concise reason string
            reason = "; ".join(reasons[:3]) if reasons else "Keyword match"
            entry_tokens = entry.tokens if hasattr(entry, "tokens") else 0
            pf = PredictedFile(
                relative_path=rel_path,
                relevance_score=round(total_score, 4),
                reason=reason,
                tokens=entry_tokens,
            )
            scored.append((total_score, pf))

    # Sort by score descending, take top max_files
    scored.sort(key=lambda x: (-x[0], x[1].relative_path))
    return [pf for _, pf in scored[:max_files]]


def predict_files_simple(
    query_keywords: list[str],
    scan_result: ScanResult,
    max_files: int,
) -> list[PredictedFile]:
    """Simpler file prediction: match query keywords directly in file paths.

    Each keyword match in the relative path adds 0.3 to the score.
    """
    if not query_keywords or not scan_result.file_map.entries:
        return []

    scored: list[tuple[float, str]] = []

    for rel_path in scan_result.file_map.entries:
        path_lower = rel_path.lower()
        score = 0.0
        for kw in query_keywords:
            if kw.lower() in path_lower:
                score += 0.3
        if score > 0.0:
            entry = scan_result.file_map.entries[rel_path]
            scored.append((score, rel_path))

    scored.sort(key=lambda x: (-x[0], x[1]))
    results: list[PredictedFile] = []
    for score, rel_path in scored[:max_files]:
        entry = scan_result.file_map.entries[rel_path]
        entry_tokens = entry.tokens if hasattr(entry, "tokens") else 0
        results.append(
            PredictedFile(
                relative_path=rel_path,
                relevance_score=round(min(score, 1.0), 4),
                reason=f"Path matches {int(score / 0.3)} keyword(s)",
                tokens=entry_tokens,
            )
        )
    return results


def predict_read_calls(
    predicted_files: list[PredictedFile],
    max_calls: int = 5,
) -> list[PredictedCall]:
    """Convert top N predicted files into PredictedCall objects for read_file."""
    if not predicted_files:
        return []

    calls: list[PredictedCall] = []
    for pf in predicted_files[:max_calls]:
        # Estimate result tokens based on file's token count (~80% of total tokens as result)
        result_tokens = max(512, int(pf.tokens * 0.8)) if pf.tokens > 0 else 512
        calls.append(
            PredictedCall(
                tool_name="read_file",
                arguments={"file_path": pf.relative_path},
                result_tokens=result_tokens,
            )
        )
    return calls
