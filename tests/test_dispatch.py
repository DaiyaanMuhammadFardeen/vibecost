"""Tests for vibecost.tokenizers.dispatch."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from vibecost.types.model import CalibrationFactor, Model, Pricing
from vibecost.types.scan import ContentProfile


def _make_model(
    model_id: str = "gpt-4o",
    tokenizer: str = "o200k_base",
    engine: str = "tiktoken",
    hf_repo: str | None = None,
    calibration: CalibrationFactor | None = None,
) -> Model:
    return Model(
        id=model_id,
        provider="test",
        display_name="Test Model",
        tokenizer=tokenizer,
        tokenizer_engine=engine,
        context_window=128000,
        max_output=4096,
        pricing=Pricing(
            input_per_million=1.0,
            output_per_million=2.0,
        ),
        calibration_factor=calibration,
        hf_repo=hf_repo,
    )


class TestCountTokens:
    @patch("vibecost.tokenizers.dispatch.load_model")
    @patch("vibecost.tokenizers.dispatch.count_with_tiktoken", return_value=10)
    def test_tiktoken_engine(
        self, mock_tiktoken: MagicMock, mock_load: MagicMock
    ):
        mock_load.return_value = _make_model(
            model_id="gpt-4o",
            tokenizer="o200k_base",
            engine="tiktoken",
        )
        from vibecost.tokenizers.dispatch import count_tokens

        result = count_tokens("Hello world", "gpt-4o")
        assert result == 10
        mock_tiktoken.assert_called_once()

    @patch("vibecost.tokenizers.dispatch.load_model")
    @patch("vibecost.tokenizers.dispatch.heuristic_count")
    def test_heuristic_engine(
        self, mock_heuristic: MagicMock, mock_load: MagicMock
    ):
        mock_load.return_value = _make_model(
            model_id="gemini-2-0-flash",
            tokenizer="",
            engine="heuristic",
        )
        mock_heuristic.return_value = 42

        from vibecost.tokenizers.dispatch import count_tokens

        result = count_tokens("Hello world", "gemini-2-0-flash")
        assert result == 42
        mock_heuristic.assert_called_once_with("Hello world", "gemini-2-0-flash")

    @patch("vibecost.tokenizers.dispatch.load_model")
    @patch("vibecost.tokenizers.dispatch.heuristic_count")
    @patch("vibecost.tokenizers.dispatch.count_universal", return_value=5)
    def test_heuristic_fallback_to_universal(
        self,
        mock_universal: MagicMock,
        mock_heuristic: MagicMock,
        mock_load: MagicMock,
    ):
        mock_load.return_value = _make_model(
            model_id="unknown-model",
            tokenizer="",
            engine="heuristic",
        )
        mock_heuristic.return_value = None

        from vibecost.tokenizers.dispatch import count_tokens

        result = count_tokens("Hello world", "unknown-model")
        assert result == 5
        mock_heuristic.assert_called_once()
        mock_universal.assert_called_once_with("Hello world")

    @patch("vibecost.tokenizers.dispatch.load_model")
    @patch("vibecost.tokenizers.dispatch.count_with_transformers")
    @patch("vibecost.tokenizers.dispatch.count_with_tiktoken")
    def test_transformers_engine_success(
        self,
        mock_tiktoken: MagicMock,
        mock_transformers: MagicMock,
        mock_load: MagicMock,
    ):
        mock_load.return_value = _make_model(
            model_id="test-hf-model",
            tokenizer="",
            engine="transformers",
            hf_repo="test-org/test-model",
        )
        mock_transformers.return_value = 77

        from vibecost.tokenizers.dispatch import count_tokens

        result = count_tokens("Hello world", "test-hf-model")
        assert result == 77
        mock_transformers.assert_called_once()
        mock_tiktoken.assert_not_called()

    @patch("vibecost.tokenizers.dispatch.load_model")
    @patch("vibecost.tokenizers.dispatch.count_with_transformers", return_value=None)
    @patch("vibecost.tokenizers.dispatch.count_with_tiktoken", return_value=15)
    def test_transformers_engine_fallback_to_tiktoken(
        self,
        mock_tiktoken: MagicMock,
        mock_transformers: MagicMock,
        mock_load: MagicMock,
    ):
        mock_load.return_value = _make_model(
            model_id="test-hf-model",
            tokenizer="o200k_base",
            engine="transformers",
            hf_repo="test-org/test-model",
        )

        from vibecost.tokenizers.dispatch import count_tokens

        result = count_tokens("Hello world", "test-hf-model")
        assert result == 15
        mock_transformers.assert_called_once()
        mock_tiktoken.assert_called_once()

    @patch("vibecost.tokenizers.dispatch.load_model")
    @patch("vibecost.tokenizers.dispatch.count_with_tiktoken", return_value=20)
    def test_transformers_no_hf_repo_falls_back_to_tiktoken(
        self, mock_tiktoken: MagicMock, mock_load: MagicMock
    ):
        mock_load.return_value = _make_model(
            model_id="test-no-hf",
            tokenizer="cl100k_base",
            engine="transformers",
            hf_repo=None,
        )

        from vibecost.tokenizers.dispatch import count_tokens

        result = count_tokens("Hello world", "test-no-hf")
        assert result == 20
        mock_tiktoken.assert_called_once()

    @patch("vibecost.tokenizers.dispatch.load_model")
    def test_unknown_model_raises_key_error(self, mock_load: MagicMock):
        mock_load.side_effect = KeyError("Unknown model 'foo'")

        from vibecost.tokenizers.dispatch import count_tokens

        with pytest.raises(KeyError):
            count_tokens("Hello world", "foo")

    @patch("vibecost.tokenizers.dispatch.load_model")
    @patch("vibecost.tokenizers.dispatch.count_with_tiktoken", return_value=100)
    @patch("vibecost.tokenizers.dispatch.apply_calibration", return_value=85)
    def test_calibration_applied(
        self,
        mock_cal: MagicMock,
        mock_tiktoken: MagicMock,
        mock_load: MagicMock,
    ):
        mock_load.return_value = _make_model(
            model_id="gpt-4o", tokenizer="o200k_base", engine="tiktoken"
        )
        profile = ContentProfile(english_ratio=0.8, code_ratio=0.2, total_chars=100)
        cal = CalibrationFactor(english=1.0, code=0.9, cjk=1.0, json=1.0)

        from vibecost.tokenizers.dispatch import count_tokens

        result = count_tokens("Hello world", "gpt-4o", profile=profile, calibration=cal)
        assert result == 85
        mock_cal.assert_called_once_with(100, profile, cal)

    @patch("vibecost.tokenizers.dispatch.load_model")
    @patch("vibecost.tokenizers.dispatch.count_with_tiktoken", return_value=50)
    def test_no_calibration_returns_raw_count(
        self, mock_tiktoken: MagicMock, mock_load: MagicMock
    ):
        mock_load.return_value = _make_model(
            model_id="gpt-4o",
            tokenizer="o200k_base",
            engine="tiktoken",
            calibration=None,
        )

        from vibecost.tokenizers.dispatch import count_tokens

        result = count_tokens("Hello world", "gpt-4o")
        assert result == 50


class TestTokenize:
    @patch("vibecost.tokenizers.dispatch.load_model")
    def test_tiktoken_tokenize(self, mock_load: MagicMock):
        mock_load.return_value = _make_model(
            model_id="gpt-4o",
            tokenizer="o200k_base",
            engine="tiktoken",
        )

        from vibecost.tokenizers.dispatch import tokenize

        tokens = tokenize("Hello world", "gpt-4o")
        assert tokens is not None
        assert isinstance(tokens, list)
        assert all(isinstance(t, int) for t in tokens)

    @patch("vibecost.tokenizers.dispatch.load_model")
    def test_heuristic_tokenize_returns_none(self, mock_load: MagicMock):
        mock_load.return_value = _make_model(
            model_id="gemini-2-0-flash",
            tokenizer="",
            engine="heuristic",
        )

        from vibecost.tokenizers.dispatch import tokenize

        tokens = tokenize("Hello world", "gemini-2-0-flash")
        assert tokens is None

    @patch("vibecost.tokenizers.dispatch.load_model")
    @patch("vibecost.tokenizers.dispatch.get_transformers_tokenizer", return_value=None)
    def test_transformers_tokenize_fallback_none(
        self,
        mock_get: MagicMock,
        mock_load: MagicMock,
    ):
        mock_load.return_value = _make_model(
            model_id="test-hf",
            tokenizer="",
            engine="transformers",
            hf_repo="test-org/test-model",
        )

        from vibecost.tokenizers.dispatch import tokenize

        tokens = tokenize("Hello world", "test-hf")
        assert tokens is None

    @patch("vibecost.tokenizers.dispatch.load_model")
    def test_tiktoken_tokenize_encoding_error_returns_none(
        self, mock_load: MagicMock
    ):
        mock_load.return_value = _make_model(
            model_id="bad-model",
            tokenizer="o200k_base",
            engine="tiktoken",
        )

        with patch(
            "tiktoken.get_encoding",
            side_effect=Exception("no internet"),
        ):
            from vibecost.tokenizers.dispatch import tokenize

            tokens = tokenize("Hello world", "bad-model")
            assert tokens is None
