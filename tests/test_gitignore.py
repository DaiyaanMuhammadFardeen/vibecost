"""Tests for vibecost.scanner.gitignore."""

from __future__ import annotations

import os

import pytest

from vibecost.scanner.gitignore import (
    _SKIP_DIRS,
    find_gitignore_files,
    load_gitignore_patterns,
    parse_gitignore,
)


class TestParseGitignore:
    def test_parse_basic_patterns(self, tmp_path):
        gitignore = tmp_path / ".gitignore"
        gitignore.write_text("*.pyc\n.env/\n/dist\n")
        patterns = parse_gitignore(str(gitignore))
        assert patterns == ["*.pyc", ".env/", "/dist"]

    def test_empty_lines_and_comments(self, tmp_path):
        gitignore = tmp_path / ".gitignore"
        gitignore.write_text(
            "# This is a comment\n\n*.log\n\n# Another comment\n__pycache__/\n"
        )
        patterns = parse_gitignore(str(gitignore))
        assert patterns == ["*.log", "__pycache__/"]

    def test_negation_patterns_preserved(self, tmp_path):
        gitignore = tmp_path / ".gitignore"
        gitignore.write_text("*.secret\n!important.secret\n")
        patterns = parse_gitignore(str(gitignore))
        assert patterns == ["*.secret", "!important.secret"]

    def test_trailing_whitespace_stripped(self, tmp_path):
        gitignore = tmp_path / ".gitignore"
        gitignore.write_text("  build/  \n\tdist/\n")
        patterns = parse_gitignore(str(gitignore))
        assert patterns == ["build/", "dist/"]

    def test_only_comments_returns_empty(self, tmp_path):
        gitignore = tmp_path / ".gitignore"
        gitignore.write_text("# just a comment\n\n# another one\n")
        patterns = parse_gitignore(str(gitignore))
        assert patterns == []

    def test_file_not_found_raises(self):
        with pytest.raises(FileNotFoundError):
            parse_gitignore("/nonexistent/.gitignore")


class TestFindGitignoreFiles:
    def test_finds_single_gitignore(self, tmp_path):
        gitignore = tmp_path / ".gitignore"
        gitignore.write_text("*.tmp\n")
        results = find_gitignore_files(str(tmp_path))
        assert len(results) == 1
        assert results[0] == str(gitignore)

    def test_finds_nested_gitignore(self, tmp_path):
        (tmp_path / ".gitignore").write_text("*.log\n")
        sub = tmp_path / "subdir"
        sub.mkdir()
        (sub / ".gitignore").write_text("*.tmp\n")
        results = find_gitignore_files(str(tmp_path))
        assert len(results) == 2

    def test_skips_venv_directory(self, tmp_path):
        (tmp_path / ".gitignore").write_text("")
        venv = tmp_path / ".venv"
        venv.mkdir()
        (venv / ".gitignore").write_text("should be skipped\n")
        results = find_gitignore_files(str(tmp_path))
        assert all(".venv" not in r for r in results)

    def test_skips_pycache_directory(self, tmp_path):
        (tmp_path / ".gitignore").write_text("")
        cache = tmp_path / "__pycache__"
        cache.mkdir()
        (cache / ".gitignore").write_text("should be skipped\n")
        results = find_gitignore_files(str(tmp_path))
        assert all("__pycache__" not in r for r in results)

    def test_skips_git_directory(self, tmp_path):
        (tmp_path / ".gitignore").write_text("")
        gitdir = tmp_path / ".git"
        gitdir.mkdir()
        (gitdir / ".gitignore").write_text("should be skipped\n")
        results = find_gitignore_files(str(tmp_path))
        assert all(os.path.sep + ".git" + os.path.sep not in r for r in results)

    def test_all_skip_dirs_are_respected(self, tmp_path):
        (tmp_path / ".gitignore").write_text("")
        for d in _SKIP_DIRS:
            (tmp_path / d).mkdir(exist_ok=True)
            (tmp_path / d / ".gitignore").write_text("skip\n")
        results = find_gitignore_files(str(tmp_path))
        assert len(results) == 1  # only the root one

    def test_no_gitignore_returns_empty(self, tmp_path):
        results = find_gitignore_files(str(tmp_path))
        assert results == []

    def test_non_existent_directory_returns_empty(self):
        results = find_gitignore_files("/nonexistent_dir_xyz")
        assert results == []


class TestLoadGitignorePatterns:
    def test_loads_patterns_from_single_file(self, tmp_path):
        (tmp_path / ".gitignore").write_text("*.pyc\n__pycache__/\n")
        patterns = load_gitignore_patterns(str(tmp_path))
        assert patterns == ["*.pyc", "__pycache__/"]

    def test_loads_patterns_from_nested_files(self, tmp_path):
        (tmp_path / ".gitignore").write_text("*.log\n")
        sub = tmp_path / "subdir"
        sub.mkdir()
        (sub / ".gitignore").write_text("*.tmp\n")
        patterns = load_gitignore_patterns(str(tmp_path))
        assert "*.log" in patterns
        assert "*.tmp" in patterns

    def test_no_gitignore_returns_empty(self, tmp_path):
        patterns = load_gitignore_patterns(str(tmp_path))
        assert patterns == []

    def test_skips_unreadable_gitignore(self, tmp_path):
        gitignore = tmp_path / ".gitignore"
        gitignore.write_text("*.pyc\n")
        os.chmod(str(gitignore), 0o000)
        try:
            patterns = load_gitignore_patterns(str(tmp_path))
            assert patterns == []
        finally:
            os.chmod(str(gitignore), 0o644)

    def test_uses_find_gitignore_files(self, tmp_path, monkeypatch):
        (tmp_path / ".gitignore").write_text("original\n")

        called = []

        def fake_find(dirpath):
            called.append(dirpath)
            return [str(tmp_path / ".gitignore")]

        monkeypatch.setattr(
            "vibecost.scanner.gitignore.find_gitignore_files", fake_find
        )
        patterns = load_gitignore_patterns(str(tmp_path))
        assert patterns == ["original"]
        assert called == [str(tmp_path)]
