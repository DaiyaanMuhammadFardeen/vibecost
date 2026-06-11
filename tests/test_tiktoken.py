"""Tests for vibecost.tokenizers.engines.tiktoken_engine."""

from __future__ import annotations

from unittest.mock import ANY, patch

import pytest

from vibecost.tokenizers.engines.tiktoken_engine import (
    _DEFAULT_ENCODING,
    count_with_tiktoken,
    resolve_encoding,
)


class TestResolveEncoding:
    def test_exact_model_match_gpt4o(self):
        assert resolve_encoding("gpt-4o", "o200k_base") == "o200k_base"

    def test_exact_model_match_gpt4o_mini(self):
        assert resolve_encoding("gpt-4o-mini", "") == "o200k_base"

    def test_exact_model_match_gpt4(self):
        assert resolve_encoding("gpt-4", "") == "cl100k_base"

    def test_exact_model_match_gpt35_turbo(self):
        assert resolve_encoding("gpt-3.5-turbo", "") == "cl100k_base"

    def test_exact_case_insensitive(self):
        assert resolve_encoding("GPT-4O", "") == "o200k_base"
        assert resolve_encoding("GPT-4o-MINI", "") == "o200k_base"

    def test_prefix_match_o1(self):
        assert resolve_encoding("o1-preview", "") == "o200k_base"

    def test_prefix_match_o3_mini(self):
        assert resolve_encoding("o3-mini", "") == "o200k_base"

    def test_prefix_match_davinci(self):
        assert resolve_encoding("text-davinci-003", "") == "p50k_base"
        assert resolve_encoding("davinci-002", "") == "p50k_base"
        assert resolve_encoding("code-davinci-002", "") == "p50k_base"

    def test_prefix_match_gpt4(self):
        assert resolve_encoding("gpt-4-turbo", "") == "cl100k_base"

    def test_prefix_match_gpt35(self):
        assert resolve_encoding("gpt-3.5-turbo-16k", "") == "cl100k_base"

    def test_tokenizer_param_takes_precedence(self):
        assert resolve_encoding("gpt-4o", "p50k_base") == "p50k_base"

    def test_unknown_model_falls_back_to_cl100k(self):
        assert resolve_encoding("unknown-model-v7", "") == _DEFAULT_ENCODING

    def test_unknown_model_with_legacy_prefix_falls_through(self):
        assert resolve_encoding("foobar-2000", "") == _DEFAULT_ENCODING

    def test_known_encoding_passed_as_tokenizer(self):
        assert resolve_encoding("anything", "r50k_base") == "r50k_base"
        assert resolve_encoding("anything", "p50k_edit") == "p50k_edit"


class TestCountWithTiktoken:
    def test_basic_count(self):
        count = count_with_tiktoken("Hello, world!", "cl100k_base")
        assert isinstance(count, int)
        assert count > 0

    def test_empty_string(self):
        count = count_with_tiktoken("", "cl100k_base")
        assert isinstance(count, int)

    def test_unknown_encoding_uses_fallback(self):
        count = count_with_tiktoken("Hello, world!", "nonexistent_encoding")
        assert count > 0
        assert count == max(1, len("Hello, world!") // 4)

    def test_fallback_never_negative(self):
        count = count_with_tiktoken("", "__invalid__")
        assert count >= 1

    def test_count_wikipedia_text(self):
        text = "The quick brown fox jumps over the lazy dog."
        count = count_with_tiktoken(text, "cl100k_base")
        assert count == 10

    def test_count_with_o200k(self):
        count = count_with_tiktoken("Hello, world!", "o200k_base")
        assert isinstance(count, int)
        assert count > 0

    def test_encoding_error_fallback(self):
        with patch(
            "vibecost.tokenizers.engines.tiktoken_engine.tiktoken.get_encoding",
            side_effect=ValueError("bad encoding"),
        ):
            count = count_with_tiktoken("test text", "cl100k_base")
            assert count == max(1, len("test text") // 4)

    def test_encode_error_fallback(self):
        mock_enc = pytest.importorskip("tiktoken").get_encoding("cl100k_base")

        def failing_encode(text):
            raise RuntimeError("encode failed")

        with patch.object(mock_enc, "encode", side_effect=failing_encode):
            with patch(
                "vibecost.tokenizers.engines.tiktoken_engine.tiktoken.get_encoding",
                return_value=mock_enc,
            ):
                count = count_with_tiktoken("test", "cl100k_base")
                assert count == max(1, len("test") // 4)

    def test_long_text_fallback(self):
        long_text = "a" * 10_000
        count = count_with_tiktoken(long_text, "cl100k_base")
        assert isinstance(count, int)
        assert count > 0

    def test_no_function_returns_negative(self):
        for text in ["a", "hello world", "a" * 100]:
            count = count_with_tiktoken(text, "cl100k_base")
            assert count >= 1, f"count_with_tiktoken returned {count} for {text!r}"

    def test_empty_string_returns_zero(self):
        count = count_with_tiktoken("", "cl100k_base")
        assert count == 0
