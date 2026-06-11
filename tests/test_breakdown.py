"""Tests for vibecost.costs.breakdown."""

from __future__ import annotations

import pytest

from vibecost.types.cost import CostBreakdown, ComparisonRow
from vibecost.costs.breakdown import (
    format_cost,
    format_tokens,
    build_comparison_rows,
)


class TestFormatCost:
    def test_below_one_cent_shows_4_decimals(self):
        assert format_cost(0.0023) == "$0.0023"
        assert format_cost(0.0001) == "$0.0001"
        assert format_cost(0.0099) == "$0.0099"

    def test_below_one_dollar_shows_3_decimals(self):
        assert format_cost(0.234) == "$0.234"
        assert format_cost(0.999) == "$0.999"
        assert format_cost(0.01) == "$0.010"

    def test_one_dollar_and_above_shows_2_decimals(self):
        assert format_cost(12.34) == "$12.34"
        assert format_cost(1.00) == "$1.00"
        assert format_cost(100.50) == "$100.50"
        assert format_cost(0.999) == "$0.999"  # < $1.00

    def test_exact_boundaries(self):
        """Test the switch points between formatting rules."""
        # 0.009999 -> below 1 cent -> 4 decimals
        assert format_cost(0.009999) == "$0.0100"
        # 0.01 -> >= 1 cent -> 3 decimals
        assert format_cost(0.01) == "$0.010"
        # 0.999999 -> below $1 -> 3 decimals
        assert format_cost(0.999999) == "$1.000"
        # 1.00 -> >= $1 -> 2 decimals
        assert format_cost(1.00) == "$1.00"


class TestFormatTokens:
    def test_below_1000_shows_integer(self):
        assert format_tokens(832) == "832"
        assert format_tokens(0) == "0"
        assert format_tokens(999) == "999"

    def test_thousands_shows_k(self):
        assert format_tokens(12300) == "12.3K"
        assert format_tokens(1000) == "1.0K"
        assert format_tokens(10000) == "10.0K"
        assert format_tokens(999999) == "1000.0K"

    def test_millions_shows_m(self):
        assert format_tokens(1500000) == "1.5M"
        assert format_tokens(1000000) == "1.0M"
        assert format_tokens(10000000) == "10.0M"

    def test_exact_boundaries(self):
        assert format_tokens(999) == "999"
        assert format_tokens(1000) == "1.0K"
        assert format_tokens(999999) == "1000.0K"
        assert format_tokens(1000000) == "1.0M"


class TestBuildComparisonRows:
    def test_empty_list(self):
        rows = build_comparison_rows([])
        assert rows == []

    def test_sorts_by_cost_ascending(self):
        breakdowns = [
            CostBreakdown(
                model_id="model-b", display_name="Model B",
                total_input_tokens=1000, total_output_tokens=500,
                thinking_tokens=0, cacheable_tokens=500, dynamic_tokens=500,
                input_cost=0.03, output_cost=0.06,
                cache_write_cost=0.01, cache_read_cost=0.005,
                total_cost=0.09, cache_savings=0.01,
                no_cache_baseline=0.10, context_window=128000,
                pressure_level="SAFE", pressure_ratio=0.05,
                max_safe_loops=100,
            ),
            CostBreakdown(
                model_id="model-a", display_name="Model A",
                total_input_tokens=1000, total_output_tokens=500,
                thinking_tokens=0, cacheable_tokens=500, dynamic_tokens=500,
                input_cost=0.01, output_cost=0.02,
                cache_write_cost=0.005, cache_read_cost=0.002,
                total_cost=0.03, cache_savings=0.005,
                no_cache_baseline=0.035, context_window=128000,
                pressure_level="SAFE", pressure_ratio=0.05,
                max_safe_loops=100,
            ),
        ]
        rows = build_comparison_rows(breakdowns)
        assert len(rows) == 2
        assert rows[0].model_id == "model-a"  # cheaper first
        assert rows[1].model_id == "model-b"

    def test_marks_best_value(self):
        breakdowns = [
            CostBreakdown(
                model_id="m1", display_name="M1",
                total_input_tokens=100, total_output_tokens=50,
                thinking_tokens=0, cacheable_tokens=50, dynamic_tokens=50,
                input_cost=0.01, output_cost=0.02,
                cache_write_cost=0.0, cache_read_cost=0.0,
                total_cost=0.03, cache_savings=0.0,
                no_cache_baseline=0.03, context_window=128000,
                pressure_level="SAFE", pressure_ratio=0.01,
                max_safe_loops=200,
            ),
            CostBreakdown(
                model_id="m2", display_name="M2",
                total_input_tokens=100, total_output_tokens=50,
                thinking_tokens=0, cacheable_tokens=50, dynamic_tokens=50,
                input_cost=0.05, output_cost=0.10,
                cache_write_cost=0.0, cache_read_cost=0.0,
                total_cost=0.15, cache_savings=0.0,
                no_cache_baseline=0.15, context_window=128000,
                pressure_level="SAFE", pressure_ratio=0.01,
                max_safe_loops=200,
            ),
        ]
        rows = build_comparison_rows(breakdowns)
        assert rows[0].is_best_value is True
        assert rows[1].is_best_value is False

    def test_sets_provider_from_dict(self):
        breakdowns = [
            CostBreakdown(
                model_id="gpt-4o", display_name="GPT-4o",
                total_input_tokens=100, total_output_tokens=50,
                thinking_tokens=0, cacheable_tokens=50, dynamic_tokens=50,
                input_cost=0.01, output_cost=0.02,
                cache_write_cost=0.0, cache_read_cost=0.0,
                total_cost=0.03, cache_savings=0.0,
                no_cache_baseline=0.03, context_window=128000,
                pressure_level="SAFE", pressure_ratio=0.01,
                max_safe_loops=200,
            ),
        ]
        providers = {"gpt-4o": "openai", "claude-sonnet-4-5": "anthropic"}
        rows = build_comparison_rows(breakdowns, model_providers=providers)
        assert rows[0].provider == "openai"

    def test_empty_provider_for_unknown_model(self):
        breakdowns = [
            CostBreakdown(
                model_id="unknown-model", display_name="Unknown",
                total_input_tokens=100, total_output_tokens=50,
                thinking_tokens=0, cacheable_tokens=50, dynamic_tokens=50,
                input_cost=0.01, output_cost=0.02,
                cache_write_cost=0.0, cache_read_cost=0.0,
                total_cost=0.03, cache_savings=0.0,
                no_cache_baseline=0.03, context_window=128000,
                pressure_level="SAFE", pressure_ratio=0.01,
                max_safe_loops=200,
            ),
        ]
        rows = build_comparison_rows(breakdowns, model_providers={"a": "b"})
        assert rows[0].provider == ""

    def test_single_row(self):
        cb = CostBreakdown(
            model_id="gpt-4o", display_name="GPT-4o",
            total_input_tokens=1000, total_output_tokens=500,
            thinking_tokens=0, cacheable_tokens=500, dynamic_tokens=500,
            input_cost=0.01, output_cost=0.02,
            cache_write_cost=0.005, cache_read_cost=0.002,
            total_cost=0.03, cache_savings=0.005,
            no_cache_baseline=0.035, context_window=128000,
            pressure_level="SAFE", pressure_ratio=0.05,
            max_safe_loops=100,
        )
        rows = build_comparison_rows([cb])
        assert len(rows) == 1
        row = rows[0]
        assert row.model_id == "gpt-4o"
        assert row.display_name == "GPT-4o"
        assert row.input_tokens == 1000
        assert row.output_tokens == 500
        assert row.thinking_tokens == 0
        assert row.billed_output_tokens == 500
        assert row.context_ratio == pytest.approx(0.05)
        assert row.pressure_level == "SAFE"
        assert row.total_cost == pytest.approx(0.03)
        assert row.is_best_value is True

    def test_no_providers_dict_uses_empty_string(self):
        cb = CostBreakdown(
            model_id="gpt-4o", display_name="GPT-4o",
            total_input_tokens=100, total_output_tokens=50,
            thinking_tokens=0, cacheable_tokens=50, dynamic_tokens=50,
            input_cost=0.01, output_cost=0.02,
            cache_write_cost=0.0, cache_read_cost=0.0,
            total_cost=0.03, cache_savings=0.0,
            no_cache_baseline=0.03, context_window=128000,
            pressure_level="SAFE", pressure_ratio=0.01,
            max_safe_loops=200,
        )
        rows = build_comparison_rows([cb])
        assert rows[0].provider == ""

    def test_billed_output_tokens_includes_thinking(self):
        cb = CostBreakdown(
            model_id="o1", display_name="o1",
            total_input_tokens=5000, total_output_tokens=800,
            thinking_tokens=4000, cacheable_tokens=0, dynamic_tokens=0,
            input_cost=0.05, output_cost=0.20,
            cache_write_cost=0.0, cache_read_cost=0.0,
            total_cost=0.25, cache_savings=0.0,
            no_cache_baseline=0.25, context_window=200000,
            pressure_level="SAFE", pressure_ratio=0.02,
            max_safe_loops=200,
        )
        rows = build_comparison_rows([cb])
        assert rows[0].billed_output_tokens == 800 + 4000
