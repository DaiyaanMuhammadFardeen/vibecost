"""Tests for vibecost.simulation.cache_calculator."""

from __future__ import annotations

import pytest

from vibecost.types.model import Pricing
from vibecost.simulation.cache_calculator import (
    partition_cache_tokens,
    calculate_cache_savings,
)


class TestPartitionCacheTokens:
    def test_partition_base_vs_dynamic(self):
        cacheable, dynamic = partition_cache_tokens(
            base_tokens=1000, output_tokens=500, loops=3,
        )
        assert cacheable == 1000
        # dynamic = 500 * 3 * (3 - 1) // 2 = 500 * 3 = 1500
        assert dynamic == 1500

    def test_single_loop_no_dynamic(self):
        cacheable, dynamic = partition_cache_tokens(
            base_tokens=1000, output_tokens=500, loops=1,
        )
        assert cacheable == 1000
        # dynamic = 500 * 1 * 0 // 2 = 0
        assert dynamic == 0

    def test_two_loops(self):
        cacheable, dynamic = partition_cache_tokens(
            base_tokens=2000, output_tokens=300, loops=2,
        )
        assert cacheable == 2000
        # dynamic = 300 * 2 * 1 // 2 = 300
        assert dynamic == 300

    def test_zero_base_tokens(self):
        cacheable, dynamic = partition_cache_tokens(
            base_tokens=0, output_tokens=500, loops=3,
        )
        assert cacheable == 0
        assert dynamic == 1500

    def test_many_loops_quadratic_growth(self):
        cacheable, dynamic = partition_cache_tokens(
            base_tokens=1000, output_tokens=100, loops=10,
        )
        # dynamic = 100 * 10 * 9 // 2 = 4500
        assert dynamic == 4500


class TestCalculateCacheSavings:
    def test_computes_savings_correctly(self):
        pricing = Pricing(
            input_per_million=2.50,
            output_per_million=10.00,
            cache_read_per_million=1.25,
            cache_write_per_million=2.50,
        )
        cached, baseline, savings = calculate_cache_savings(
            model_id="gpt-4o",
            base_tokens=1000,
            total_output_tokens=500,
            loops=3,
            pricing=pricing,
        )
        # Partition: cacheable=1000, dynamic=1500
        input_rate = 2.50 / 1_000_000
        cache_write_rate = 2.50 / 1_000_000
        cache_read_rate = 1.25 / 1_000_000

        # Loop 0: cacheable*cache_write + dynamic*input
        loop0 = 1000 * cache_write_rate + 1500 * input_rate
        # Loops 1-2: cacheable*cache_read*2 + dynamic*input
        subsequent = 1000 * cache_read_rate * 2 + 1500 * input_rate
        expected_cached = loop0 + subsequent

        # No-cache: base*loops + dynamic = 1000*3 + 1500 = 4500
        expected_baseline = 4500 * input_rate

        assert cached == pytest.approx(expected_cached)
        assert baseline == pytest.approx(expected_baseline)
        assert savings == pytest.approx(expected_baseline - expected_cached)

    def test_cache_unaware_model(self):
        """Models with null cache prices fall back to input_per_million
        for both cache_write and cache_read.  The cached path still
        splits tokens, so cached_cost differs from the no-cache baseline
        (dynamic tokens are charged twice in the cached path)."""
        pricing = Pricing(
            input_per_million=0.59,
            output_per_million=0.79,
            cache_read_per_million=None,
            cache_write_per_million=None,
        )
        cached, baseline, savings = calculate_cache_savings(
            model_id="llama-3-3-70b",
            base_tokens=1000,
            total_output_tokens=500,
            loops=3,
            pricing=pricing,
        )
        input_rate = 0.59 / 1_000_000
        cache_write_rate = 0.59 / 1_000_000  # fallback
        cache_read_rate = 0.59 / 1_000_000   # fallback

        cacheable = 1000
        dynamic = 500 * 3 * 2 // 2  # 1500

        # cached = loop0_cacheable + loop0_dynamic + subsequent_cacheable + subsequent_dynamic
        # loop0_cacheable = 1000 * cache_write_rate
        # loop0_dynamic = 1500 * input_rate
        # subsequent_cacheable = 1000 * cache_read_rate * 2
        # subsequent_dynamic = 1500 * input_rate
        expected_cached = (
            1000 * cache_write_rate
            + 1500 * input_rate
            + 1000 * cache_read_rate * 2
            + 1500 * input_rate
        )

        # no-cache baseline = (1000*3 + 1500) * input_rate = 4500 * input_rate
        expected_baseline = 4500 * input_rate
        expected_savings = expected_baseline - expected_cached

        assert cached == pytest.approx(expected_cached)
        assert baseline == pytest.approx(expected_baseline)
        assert savings == pytest.approx(expected_savings)

    def test_single_loop(self):
        pricing = Pricing(
            input_per_million=3.00,
            output_per_million=15.00,
            cache_read_per_million=0.30,
            cache_write_per_million=3.75,
        )
        cached, baseline, savings = calculate_cache_savings(
            model_id="claude-sonnet-4-5",
            base_tokens=2000,
            total_output_tokens=500,
            loops=1,
            pricing=pricing,
        )
        # Partition: cacheable=2000, dynamic=0
        # Loop 0: cacheable*cache_write + 0
        # No subsequent loops
        input_rate = 3.00 / 1_000_000
        cache_write_rate = 3.75 / 1_000_000

        expected_cached = 2000 * cache_write_rate
        expected_baseline = (2000 * 1 + 0) * input_rate  # 2000 * input_rate
        expected_savings = expected_baseline - expected_cached

        assert cached == pytest.approx(expected_cached)
        assert baseline == pytest.approx(expected_baseline)
        assert savings == pytest.approx(expected_savings)

    def test_zero_base_tokens(self):
        pricing = Pricing(
            input_per_million=2.50,
            output_per_million=10.00,
            cache_read_per_million=1.25,
            cache_write_per_million=2.50,
        )
        cached, baseline, savings = calculate_cache_savings(
            model_id="gpt-4o",
            base_tokens=0,
            total_output_tokens=500,
            loops=3,
            pricing=pricing,
        )
        input_rate = 2.50 / 1_000_000
        cache_write_rate = 2.50 / 1_000_000
        cache_read_rate = 1.25 / 1_000_000

        # Partition: cacheable=0, dynamic=1500
        # Loop 0: 0 + 1500*input
        # Subsequent: 0 + 1500*input
        expected_cached = 1500 * input_rate + 1500 * input_rate
        expected_baseline = (0 * 3 + 1500) * input_rate
        expected_savings = expected_baseline - expected_cached

        assert cached == pytest.approx(expected_cached)
        assert savings == pytest.approx(expected_savings)
