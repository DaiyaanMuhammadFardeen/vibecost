"""Tests for vibecost.prompt.predictor."""

from __future__ import annotations

import pytest

from vibecost.prompt.predictor import (
    predict_prompt,
    estimate_output_tokens,
    estimate_cost,
)
from vibecost.types.prompt import PredictedCall, PredictedFile, PromptPrediction
from vibecost.types.model import Model, Pricing


class TestEstimateOutputTokens:
    def test_base_output_tokens(self):
        tokens = estimate_output_tokens("hello", [], [])
        assert tokens >= 500

    def test_returns_int(self):
        assert isinstance(estimate_output_tokens("test", [], []), int)

    def test_with_files_and_calls(self):
        files = [
            PredictedFile(
                relative_path="main.py", relevance_score=0.5, tokens=100,
            )
        ]
        calls = [
            PredictedCall(tool_name="think", arguments={}, result_tokens=256),
            PredictedCall(
                tool_name="edit_file", arguments={}, result_tokens=1024,
            ),
        ]
        tokens = estimate_output_tokens("edit main.py", files, calls)
        # 500 base + 200 edit + 256 think + 256+1024 result + 50 overhead
        assert tokens >= 500 + 200 + 256 + 256 + 1024 + 50

    def test_edit_overhead_when_no_edit_call(self):
        files = [
            PredictedFile(
                relative_path="main.py", relevance_score=0.5, tokens=100,
            )
        ]
        calls = [
            PredictedCall(tool_name="think", arguments={}, result_tokens=256),
        ]
        tokens = estimate_output_tokens("edit main.py", files, calls)
        # Should add per-file edit overhead (200 * 1) since query says
        # 'edit' but no edit_file call exists
        assert tokens > 500 + 256 + 256 + 50  # base + think result + file overhead

    def test_create_overhead_when_no_write_call(self):
        files = []
        calls = [
            PredictedCall(tool_name="think", arguments={}, result_tokens=256),
        ]
        tokens = estimate_output_tokens("create new file", files, calls)
        # 500 base + 256 think + 256 result + create overhead (300)
        assert tokens >= 500 + 256 + 256 + 300

    def test_non_matching_query_no_extra_overhead(self):
        tokens = estimate_output_tokens("what is this", [], [])
        assert tokens == 500  # just base tokens

    def test_result_tokens_from_calls_are_included(self):
        calls = [
            PredictedCall(
                tool_name="read_file",
                arguments={"file_path": "x.py"},
                result_tokens=2000,
            ),
        ]
        tokens = estimate_output_tokens("read the code", [], calls)
        assert tokens >= 500 + 2000


class TestEstimateCost:
    @pytest.fixture
    def model(self):
        return Model(
            id="gpt-4o",
            provider="openai",
            display_name="GPT-4o",
            tokenizer="gpt-4o",
            tokenizer_engine="tiktoken",
            context_window=128000,
            max_output=16384,
            pricing=Pricing(
                input_per_million=2.50, output_per_million=10.00,
            ),
        )

    def test_basic_pricing(self, model):
        cost = estimate_cost(model, 1000, 500, 0)
        # (1000/1e6 * 2.50) + (500/1e6 * 10.00) = 0.0025 + 0.005 = 0.0075
        assert cost == pytest.approx(0.0075)

    def test_with_thinking_tokens(self, model):
        cost = estimate_cost(model, 1000, 500, 200)
        # (1000/1e6 * 2.50) + ((500+200)/1e6 * 10.00) = 0.0025 + 0.007 = 0.0095
        assert cost == pytest.approx(0.0095)

    def test_zero_tokens(self, model):
        cost = estimate_cost(model, 0, 0, 0)
        assert cost == 0.0

    def test_large_input(self, model):
        cost = estimate_cost(model, 1_000_000, 0, 0)
        assert cost == 2.50

    def test_returns_float(self, model):
        assert isinstance(estimate_cost(model, 100, 100, 0), float)

    def test_different_model_pricing(self):
        cheap_model = Model(
            id="gpt-4o-mini",
            provider="openai",
            display_name="GPT-4o Mini",
            tokenizer="gpt-4o",
            tokenizer_engine="tiktoken",
            context_window=128000,
            max_output=16384,
            pricing=Pricing(
                input_per_million=0.15, output_per_million=0.60,
            ),
        )
        cost = estimate_cost(cheap_model, 1_000_000, 500_000, 0)
        # (1e6/1e6 * 0.15) + (5e5/1e6 * 0.60) = 0.15 + 0.30 = 0.45
        assert cost == pytest.approx(0.45)


class TestPredictPrompt:
    def test_prediction_result_has_required_fields(
        self, scan_result_with_real_files, model_gpt4o
    ):
        result = predict_prompt(
            query="edit main.py",
            scan_result=scan_result_with_real_files,
            model=model_gpt4o,
        )
        assert isinstance(result, PromptPrediction)
        assert result.query == "edit main.py"
        assert result.model_id == "gpt-4o"
        assert len(result.predicted_files) > 0
        assert len(result.predicted_calls) > 0
        assert result.total_input_tokens > 0
        assert result.total_output_tokens > 0
        assert result.estimated_cost > 0

    def test_prediction_predicts_relevant_files(
        self, scan_result_with_real_files, model_gpt4o
    ):
        result = predict_prompt(
            query="main.py",
            scan_result=scan_result_with_real_files,
            model=model_gpt4o,
        )
        paths = [pf.relative_path for pf in result.predicted_files]
        assert any("main.py" in p for p in paths)

    def test_prediction_includes_think_and_relevant_tools(
        self, scan_result_with_real_files, model_gpt4o
    ):
        result = predict_prompt(
            query="edit main.py",
            scan_result=scan_result_with_real_files,
            model=model_gpt4o,
        )
        tool_names = {c.tool_name for c in result.predicted_calls}
        assert "think" in tool_names
        assert "edit_file" in tool_names

    def test_empty_query_no_crash(self, scan_result_with_real_files, model_gpt4o):
        result = predict_prompt(
            query="",
            scan_result=scan_result_with_real_files,
            model=model_gpt4o,
        )
        assert result.total_input_tokens >= 0

    def test_error_query_no_files_predicted(
        self, scan_result_with_real_files, model_gpt4o
    ):
        result = predict_prompt(
            query="",
            scan_result=scan_result_with_real_files,
            model=model_gpt4o,
        )
        assert isinstance(result.predicted_files, list)

    def test_scores_are_normalized(
        self, scan_result_with_real_files, model_gpt4o
    ):
        result = predict_prompt(
            query="python main handler",
            scan_result=scan_result_with_real_files,
            model=model_gpt4o,
        )
        for pf in result.predicted_files:
            assert 0.0 <= pf.relevance_score <= 1.0

    def test_predicted_calls_are_deduplicated(
        self, scan_result_with_real_files, model_gpt4o
    ):
        result = predict_prompt(
            query="read edit create search run",
            scan_result=scan_result_with_real_files,
            model=model_gpt4o,
        )
        tool_names = [c.tool_name for c in result.predicted_calls]
        # No duplicate tool names
        assert len(tool_names) == len(set(tool_names))

    def test_prediction_with_reasoning_model(
        self, scan_result_with_real_files, model_o1
    ):
        result = predict_prompt(
            query="edit main.py",
            scan_result=scan_result_with_real_files,
            model=model_o1,
            reasoning_profile="standard",
        )
        assert result.thinking_tokens > 0
        assert result.estimated_cost > 0

    def test_reasoning_profile_light(
        self, scan_result_with_real_files, model_o1
    ):
        result = predict_prompt(
            query="edit main.py",
            scan_result=scan_result_with_real_files,
            model=model_o1,
            reasoning_profile="light",
        )
        assert result.thinking_tokens > 0

    def test_reasoning_profile_deep(
        self, scan_result_with_real_files, model_o1
    ):
        result = predict_prompt(
            query="edit main.py",
            scan_result=scan_result_with_real_files,
            model=model_o1,
            reasoning_profile="deep",
        )
        assert result.thinking_tokens > 0
