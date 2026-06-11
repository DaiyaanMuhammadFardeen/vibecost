"""Tests for vibecost.prompt.file_predictor."""

from __future__ import annotations

import pytest

from vibecost.prompt.file_predictor import (
    _tokenize,
    predict_files,
    predict_files_simple,
    predict_read_calls,
)
from vibecost.types.prompt import PredictedFile, PredictedCall
from vibecost.types.scan import ScanResult, FileMap


class TestTokenize:
    def test_lowercase_keywords(self):
        assert _tokenize("Hello World") == ["hello", "world"]

    def test_removes_punctuation(self):
        assert _tokenize("hello! world?") == ["hello", "world"]

    def test_preserves_dots_and_slashes(self):
        assert _tokenize("main.py src/utils") == ["main.py", "src/utils"]

    def test_preserves_hyphens(self):
        assert _tokenize("user-profile") == ["user-profile"]

    def test_skips_short_tokens(self):
        assert _tokenize("a bc def") == ["bc", "def"]

    def test_empty_string(self):
        assert _tokenize("") == []

    def test_only_punctuation(self):
        assert _tokenize("!! ??? #$%") == []

    def test_mixed_case_lowercased(self):
        tokens = _tokenize("README Main.TS")
        assert "readme" in tokens
        assert "main.ts" in tokens


class TestPredictFiles:
    def test_empty_query_returns_empty(self, scan_result_minimal):
        assert predict_files("", scan_result_minimal) == []

    def test_whitespace_query_returns_empty(self, scan_result_minimal):
        assert predict_files("   ", scan_result_minimal) == []

    def test_empty_scan_result_returns_empty(self):
        sr = ScanResult(
            directory="/", total_files=0, skipped_binary=0,
            skipped_ignored=0, total_size_bytes=0, total_char_count=0,
            total_tokens=0, file_map=FileMap(),
        )
        assert predict_files("python", sr) == []

    def test_keyword_matches_path(self, scan_result_minimal):
        results = predict_files("main", scan_result_minimal)
        assert len(results) >= 1
        assert results[0].relative_path == "main.py"
        assert 0.0 < results[0].relevance_score <= 1.0

    def test_keyword_matches_path_simple(self, scan_result_minimal):
        results = predict_files("utils", scan_result_minimal)
        assert len(results) >= 1
        assert results[0].relative_path == "utils.py"

    def test_query_keyword_matches_extension(self, scan_result_minimal):
        """'python' should boost .py files via extension relevance."""
        results = predict_files("python", scan_result_minimal)
        assert len(results) >= 1
        for r in results:
            assert r.relevance_score > 0

    def test_no_match_returns_empty(self, scan_result_minimal):
        results = predict_files("zzznotmatched", scan_result_minimal)
        assert results == []

    def test_content_based_scoring(self, scan_result_with_real_files):
        """'handler' keyword should match api.py via content preview."""
        results = predict_files("handler", scan_result_with_real_files)
        paths = [r.relative_path for r in results]
        assert any("api.py" in p for p in paths)

    def test_doc_keyword_boosts_markdown(self, scan_result_with_real_files):
        results = predict_files("documentation", scan_result_with_real_files)
        paths = [r.relative_path for r in results]
        assert any("readme.md" in p for p in paths)

    def test_max_files_limit(self, scan_result_minimal):
        results = predict_files("python main utils", scan_result_minimal, max_files=1)
        assert len(results) <= 1

    def test_multiple_keywords_match_same_file(self, scan_result_minimal):
        results = predict_files("main py", scan_result_minimal)
        assert len(results) >= 1

    def test_result_has_reason(self, scan_result_minimal):
        results = predict_files("main", scan_result_minimal)
        if results:
            assert results[0].reason != ""


class TestPredictFilesSimple:
    def test_empty_keywords_returns_empty(self, scan_result_minimal):
        assert predict_files_simple([], scan_result_minimal, 10) == []

    def test_empty_scan_result_returns_empty(self):
        sr = ScanResult(
            directory="/", total_files=0, skipped_binary=0,
            skipped_ignored=0, total_size_bytes=0, total_char_count=0,
            total_tokens=0, file_map=FileMap(),
        )
        assert predict_files_simple(["main"], sr, 10) == []

    def test_matches_keywords_to_paths(self, scan_result_minimal):
        results = predict_files_simple(["main"], scan_result_minimal, 10)
        assert len(results) >= 1
        assert results[0].relative_path == "main.py"

    def test_multiple_keywords(self, scan_result_minimal):
        results = predict_files_simple(["main", "utils"], scan_result_minimal, 10)
        assert len(results) >= 2

    def test_score_capped_at_one(self, scan_result_minimal):
        results = predict_files_simple(
            ["main", "py", "file", "python"],
            scan_result_minimal,
            10,
        )
        assert all(r.relevance_score <= 1.0 for r in results)


class TestPredictReadCalls:
    def test_converts_predictions(self):
        files = [
            PredictedFile(
                relative_path="main.py", relevance_score=0.5, tokens=100,
            )
        ]
        calls = predict_read_calls(files, max_calls=5)
        assert len(calls) == 1
        assert calls[0].tool_name == "read_file"
        assert calls[0].arguments == {"file_path": "main.py"}
        assert calls[0].result_tokens == max(512, int(100 * 0.8))

    def test_empty_list_returns_empty(self):
        assert predict_read_calls([]) == []

    def test_max_calls_limit(self):
        files = [
            PredictedFile(
                relative_path=f"file{i}.py", relevance_score=0.5, tokens=100,
            )
            for i in range(10)
        ]
        calls = predict_read_calls(files, max_calls=3)
        assert len(calls) == 3

    def test_result_tokens_minimum_for_zero_tokens(self):
        files = [
            PredictedFile(
                relative_path="empty.py", relevance_score=0.5, tokens=0,
            )
        ]
        calls = predict_read_calls(files, max_calls=5)
        assert calls[0].result_tokens == 512

    def test_result_tokens_minimum_for_small_files(self):
        files = [
            PredictedFile(
                relative_path="tiny.py", relevance_score=0.5, tokens=1,
            )
        ]
        calls = predict_read_calls(files, max_calls=5)
        assert calls[0].result_tokens == 512

    def test_result_tokens_scales_with_file_size(self):
        files = [
            PredictedFile(
                relative_path="large.py", relevance_score=0.5, tokens=10000,
            )
        ]
        calls = predict_read_calls(files, max_calls=5)
        assert calls[0].result_tokens == int(10000 * 0.8)

    def test_all_returned_are_predicted_call_instances(self):
        files = [
            PredictedFile(
                relative_path=f"f{i}.py", relevance_score=0.5, tokens=50,
            )
            for i in range(3)
        ]
        calls = predict_read_calls(files, max_calls=5)
        assert all(isinstance(c, PredictedCall) for c in calls)


class TestScoreNormalization:
    def test_scores_between_zero_and_one(self, scan_result_minimal):
        results = predict_files("python main utils", scan_result_minimal)
        for r in results:
            assert 0.0 <= r.relevance_score <= 1.0

    def test_scores_between_zero_and_one_real_files(
        self, scan_result_with_real_files
    ):
        results = predict_files(
            "python main handler documentation",
            scan_result_with_real_files,
        )
        for r in results:
            assert 0.0 <= r.relevance_score <= 1.0

    def test_no_score_outside_range(self, scan_result_minimal):
        results = predict_files("main py", scan_result_minimal, max_files=10)
        assert all(0.0 <= r.relevance_score <= 1.0 for r in results)
