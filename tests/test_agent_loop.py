"""Tests for vibecost.simulation.agent_loop."""

from __future__ import annotations

import pytest

from vibecost.types.simulation import SimParams
from vibecost.simulation.agent_loop import (
    simulate_agent_loops,
    calculate_max_safe_loops,
    calculate_thinking_tokens,
)


class TestCalculateThinkingTokens:
    def test_zero_ratio(self):
        assert calculate_thinking_tokens(1000, 0.0, 0) == 0

    def test_ratio_applied_correctly(self):
        result = calculate_thinking_tokens(1000, 2.0, 0)
        assert result == 2000

    def test_respects_max_tokens_cap(self):
        result = calculate_thinking_tokens(1000, 5.0, 3000)
        assert result == 3000  # raw would be 5000, capped at 3000

    def test_below_max_tokens_uncapped(self):
        result = calculate_thinking_tokens(1000, 2.0, 5000)
        assert result == 2000  # 2000 < 5000, no cap applied

    def test_rounding(self):
        result = calculate_thinking_tokens(333, 1.0, 0)
        assert result == 333

    def test_large_input_with_cap(self):
        result = calculate_thinking_tokens(50000, 2.0, 32000)
        assert result == 32000


class TestCalculateMaxSafeLoops:
    def test_basic_calculation(self):
        safe = calculate_max_safe_loops(
            base_tokens=1000,
            output_estimate=500,
            avg_tool_result_tokens=200,
            per_loop_overhead=4,
            context_window=128000,
        )
        threshold = int(128000 * 0.9)  # 115200
        growth = 500 + 200 + 4  # 704
        # cum = 1000 + (k+1)*704. Need cum < 115200 to continue.
        # (k+1)*704 < 114200 => k+1 < 162.2 => max k = 161 => safe_loops = 162
        assert safe == 162

    def test_growth_per_loop_zero(self):
        safe = calculate_max_safe_loops(
            base_tokens=1000, output_estimate=0,
            avg_tool_result_tokens=0, per_loop_overhead=0,
            context_window=128000,
        )
        assert safe == 1000  # hit sanity cap

    def test_already_over_threshold(self):
        safe = calculate_max_safe_loops(
            base_tokens=200000, output_estimate=500,
            avg_tool_result_tokens=200, per_loop_overhead=4,
            context_window=128000,
        )
        # base_tokens > threshold immediately, so 0 safe loops
        assert safe == 0

    def test_small_context_window(self):
        safe = calculate_max_safe_loops(
            base_tokens=100, output_estimate=50,
            avg_tool_result_tokens=10, per_loop_overhead=4,
            context_window=1000,
        )
        threshold = int(1000 * 0.9)  # 900
        growth = 50 + 10 + 4  # 64
        # 100 + (k+1)*64 < 900 => k+1 < 12.5 => k max = 11 => safe_loops = 12
        assert safe == 12

    def test_sanity_cap(self):
        safe = calculate_max_safe_loops(
            base_tokens=10, output_estimate=1,
            avg_tool_result_tokens=0, per_loop_overhead=0,
            context_window=1000000,
        )
        assert safe == 1000  # sanity cap


class TestSimulateAgentLoops:
    def test_1_loop_equals_base_plus_output(self, sim_params_simple):
        result = simulate_agent_loops(sim_params_simple)
        assert result.loops == 1
        assert len(result.loop_breakdown) == 1
        loop = result.loop_breakdown[0]
        assert loop.n == 0
        assert loop.input_tokens == 1000  # base_tokens for loop 0
        assert loop.output_tokens == 500
        assert loop.thinking_tokens == 0
        assert loop.billed_output_tokens == 500
        assert loop.cumulative_context == 1000 + (500 + 512 + 4)  # base + growth

    def test_3_loops_quadratic_growth(self, sim_params_multi):
        result = simulate_agent_loops(sim_params_multi)
        assert result.loops == 3
        assert len(result.loop_breakdown) == 3

        growth = 500 + 512 + 4  # 1016

        # Loop 0: input = base
        assert result.loop_breakdown[0].input_tokens == 1000
        assert result.loop_breakdown[0].cumulative_context == 1000 + growth

        # Loop 1: input = base + 1*growth
        assert result.loop_breakdown[1].input_tokens == 1000 + growth
        assert result.loop_breakdown[1].cumulative_context == 1000 + 2 * growth

        # Loop 2: input = base + 2*growth
        assert result.loop_breakdown[2].input_tokens == 1000 + 2 * growth
        assert result.loop_breakdown[2].cumulative_context == 1000 + 3 * growth

    def test_output_accumulates_across_loops(self, sim_params_multi):
        result = simulate_agent_loops(sim_params_multi)
        # Each loop produces 500 output tokens
        assert result.total_output_tokens == 3 * 500  # 1500
        # billed = output (no thinking for non-reasoning)
        assert result.total_billed_tokens == 1500
        assert result.thinking_tokens == 0

    def test_thinking_tokens_for_reasoning(self, sim_params_reasoning):
        result = simulate_agent_loops(sim_params_reasoning)
        growth = 800 + 512 + 4  # 1316

        # Loop 0: input=2000, thinking = 2000*2.0=4000
        assert result.loop_breakdown[0].thinking_tokens == 4000
        assert result.loop_breakdown[0].billed_output_tokens == 800 + 4000

        # Loop 1: input=2000+1316=3316, thinking = round(3316*2.0)=6632
        assert result.loop_breakdown[1].thinking_tokens == 6632

        # Loop 2: input=2000+2*1316=4632, thinking = round(4632*2.0)=9264
        assert result.loop_breakdown[2].thinking_tokens == 9264

        total_thinking = 4000 + 6632 + 9264
        assert result.thinking_tokens == total_thinking

    def test_thinking_tokens_capped(self):
        params = SimParams(
            model_id="o1",
            base_tokens=10000,
            output_estimate=500,
            loops=1,
            thinking_ratio=5.0,
            max_thinking_tokens=30000,
            is_reasoning=True,
            context_window=200000,
        )
        result = simulate_agent_loops(params)
        # raw = 10000*5=50000, capped at 30000
        assert result.loop_breakdown[0].thinking_tokens == 30000

    def test_0_loops(self):
        params = SimParams(
            model_id="gpt-4o",
            base_tokens=1000,
            output_estimate=500,
            loops=0,
            context_window=128000,
        )
        result = simulate_agent_loops(params)
        assert result.loops == 0
        assert len(result.loop_breakdown) == 0
        assert result.total_input_tokens == 0
        assert result.total_output_tokens == 0
        assert result.total_billed_tokens == 0
        assert result.thinking_tokens == 0

    def test_max_safe_loops_computed(self, sim_params_multi):
        result = simulate_agent_loops(sim_params_multi)
        threshold = int(128000 * 0.9)
        growth = 500 + 512 + 4
        expected_safe = 0
        cumulative = 1000
        while expected_safe < 1000:
            cumulative += growth
            if cumulative >= threshold:
                break
            expected_safe += 1
        assert result.max_safe_loops == expected_safe

    def test_input_accumulation(self, sim_params_multi):
        result = simulate_agent_loops(sim_params_multi)
        growth = 500 + 512 + 4
        expected_total_input = 1000 + (1000 + growth) + (1000 + 2 * growth)
        assert result.total_input_tokens == expected_total_input
