"""Tests for vibecost.tokenizers.engines.heuristic_engine."""

from __future__ import annotations

from vibecost.tokenizers.engines.heuristic_engine import (
    count_cl100k_approx,
    count_cohere,
    count_gemini,
    count_glm,
    count_qwen,
    count_universal,
    heuristic_count,
)


class TestCountGemini:
    def test_basic(self):
        assert count_gemini("Hello world") == max(1, round(11 / 3.5))

    def test_empty_string(self):
        assert count_gemini("") == 1

    def test_long_text(self):
        text = "a" * 1000
        expected = max(1, round(1000 / 3.5))
        assert count_gemini(text) == expected

    def test_no_negative_return(self):
        assert count_gemini("") >= 1
        assert count_gemini("a") >= 1


class TestCountQwen:
    def test_ascii_only(self):
        text = "Hello world"
        expected = max(1, round(len(text) * 0.25))
        assert count_qwen(text) == expected

    def test_cjk_only(self):
        text = "你好世界"
        expected = max(1, round(len(text) * 0.7))
        assert count_qwen(text) == expected

    def test_mixed_ascii_cjk(self):
        text = "Hello你好World世界"
        expected = max(1, round(10 * 0.25 + 4 * 0.7))
        assert count_qwen(text) == expected

    def test_empty_string(self):
        assert count_qwen("") == 1

    def test_cjk_counts_differ_from_gemini(self):
        cjk_text = "你好世界" * 10
        qwen = count_qwen(cjk_text)
        gemini = count_gemini(cjk_text)
        assert qwen != gemini


class TestCountCohere:
    def test_basic(self):
        text = "Hello world"
        expected = max(1, round(len(text) / 5 * 0.85))
        assert count_cohere(text) == expected

    def test_empty_string(self):
        assert count_cohere("") == 1

    def test_long_text(self):
        text = "a" * 5000
        expected = max(1, round(5000 / 5 * 0.85))
        assert count_cohere(text) == expected

    def test_no_negative_return(self):
        assert count_cohere("") >= 1


class TestCountGLM:
    def test_basic(self):
        text = "Hello world"
        expected = max(1, round(len(text) / 2.5))
        assert count_glm(text) == expected

    def test_cjk_optimized(self):
        text = "你好世界这是一段中文"
        expected = max(1, round(len(text) / 2.5))
        assert count_glm(text) == expected

    def test_empty_string(self):
        assert count_glm("") == 1


class TestCountCl100kApprox:
    def test_ascii_only(self):
        text = "hello"
        expected = max(1, round(len(text) * 0.25))
        assert count_cl100k_approx(text) == expected

    def test_wide_chars(self):
        text = "你好"
        expected = max(1, round(len(text) * 0.5))
        assert count_cl100k_approx(text) == expected

    def test_mixed(self):
        text = "ab你好"
        expected = max(1, round(2 * 0.25 + 2 * 0.5))
        assert count_cl100k_approx(text) == expected

    def test_empty_string(self):
        assert count_cl100k_approx("") == 1


class TestCountUniversal:
    def test_basic(self):
        assert count_universal("Hello world") == max(1, len("Hello world") // 4)

    def test_empty_string(self):
        assert count_universal("") == 1

    def test_short_text(self):
        assert count_universal("a") == 1
        assert count_universal("ab") == 1
        assert count_universal("abc") == 1
        assert count_universal("abcd") == 1

    def test_long_text(self):
        assert count_universal("a" * 100) == 25


class TestHeuristicCount:
    def test_gemini_routing(self):
        result = heuristic_count("Hello world", "gemini-2-0-flash")
        assert result == max(1, round(len("Hello world") / 3.5))

    def test_qwen_routing(self):
        result = heuristic_count("你好世界", "qwen-2.5-72b")
        assert result is not None
        assert isinstance(result, int)

    def test_cohere_routing(self):
        result = heuristic_count("Hello world", "command-r-plus")
        assert result is not None
        assert isinstance(result, int)

    def test_glm_routing(self):
        result = heuristic_count("Hello world", "glm-4-plus")
        assert result is not None
        assert isinstance(result, int)

    def test_unknown_model_returns_none(self):
        assert heuristic_count("Hello world", "llama-3-70b") is None

    def test_case_insensitive_routing(self):
        gem = heuristic_count("text", "GEMINI-pro")
        assert gem is not None
        qw = heuristic_count("text", "QWEN-2.5")
        assert qw is not None
        co = heuristic_count("text", "COMMAND-r")
        assert co is not None

    def test_qwen_vs_gemini_cjk_difference(self):
        cjk = "你好世界" * 50
        qwen_count = heuristic_count(cjk, "qwen-2.5-72b")
        gemini_count = heuristic_count(cjk, "gemini-2-0-flash")
        assert qwen_count is not None
        assert gemini_count is not None
        assert qwen_count != gemini_count

    def test_edge_empty_string(self):
        for model in ["gemini-2-0-flash", "qwen-2.5-72b", "command-r", "glm-4"]:
            result = heuristic_count("", model)
            assert result is not None
            assert result >= 1

    def test_edge_very_long_string(self):
        long_text = "Hello world " * 10_000
        for model in ["gemini-2-0-flash", "qwen-2.5-72b", "command-r", "glm-4"]:
            result = heuristic_count(long_text, model)
            assert result is not None
            assert isinstance(result, int)
            assert result > 0

    def test_edge_mixed_content(self):
        mixed = "Hello 你好 こんにちは `print(1)` {data: 42} " * 100
        for model in ["gemini-2-0-flash", "qwen-2.5-72b", "command-r", "glm-4"]:
            result = heuristic_count(mixed, model)
            assert result is not None
            assert result >= 1

    def test_no_function_returns_negative(self):
        texts = ["", "a", "hello", "你好世界"]
        models = ["gemini-2-0-flash", "qwen-2.5-72b", "command-r", "glm-4"]
        for text in texts:
            for model in models:
                result = heuristic_count(text, model)
                assert result is not None
                assert result >= 1, f"heuristic_count({text!r}, {model!r}) = {result}"
