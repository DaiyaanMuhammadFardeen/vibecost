"""Tests for vibecost.costs.pressure_model."""

from __future__ import annotations

import pytest

from vibecost.costs.pressure_model import compute_pressure


class TestComputePressure:
    def test_safe_below_65_percent(self):
        level, ratio = compute_pressure(600, 1000)
        assert level == "SAFE"
        assert ratio == pytest.approx(0.6)

    def test_safe_at_exactly_64_percent(self):
        level, ratio = compute_pressure(640, 1000)
        assert level == "SAFE"
        assert ratio == pytest.approx(0.64)

    def test_elevated_at_75_percent(self):
        level, ratio = compute_pressure(750, 1000)
        assert level == "ELEVATED"
        assert ratio == pytest.approx(0.75)

    def test_elevated_lower_boundary(self):
        level, ratio = compute_pressure(650, 1000)
        assert level == "ELEVATED"
        assert ratio == pytest.approx(0.65)

    def test_warning_at_85_percent(self):
        level, ratio = compute_pressure(850, 1000)
        assert level == "WARNING"
        assert ratio == pytest.approx(0.85)

    def test_warning_lower_boundary(self):
        level, _ = compute_pressure(800, 1000)
        assert level == "WARNING"

    def test_critical_at_95_percent(self):
        level, ratio = compute_pressure(950, 1000)
        assert level == "CRITICAL"
        assert ratio == pytest.approx(0.95)

    def test_critical_lower_boundary(self):
        level, _ = compute_pressure(900, 1000)
        assert level == "CRITICAL"

    def test_overflow_at_exactly_100_percent(self):
        level, ratio = compute_pressure(1000, 1000)
        assert level == "OVERFLOW"
        assert ratio == pytest.approx(1.0)

    def test_overflow_above_100_percent(self):
        level, ratio = compute_pressure(1200, 1000)
        assert level == "OVERFLOW"
        assert ratio == pytest.approx(1.2)

    def test_overflow_when_context_window_zero(self):
        level, ratio = compute_pressure(500, 0)
        assert level == "OVERFLOW"
        assert ratio == pytest.approx(1.0)

    def test_overflow_when_context_window_negative(self):
        level, ratio = compute_pressure(500, -100)
        assert level == "OVERFLOW"
        assert ratio == pytest.approx(1.0)

    def test_exact_boundaries(self):
        """Test all thresholds precisely."""
        # SAFE < 0.65: 649/1000 = 0.649
        level, ratio = compute_pressure(649, 1000)
        assert level == "SAFE"
        assert ratio == pytest.approx(0.649)

        # ELEVATED >= 0.65 and < 0.80
        level, _ = compute_pressure(650, 1000)
        assert level == "ELEVATED"

        level, _ = compute_pressure(799, 1000)
        assert level == "ELEVATED"

        # WARNING >= 0.80 and < 0.90
        level, _ = compute_pressure(800, 1000)
        assert level == "WARNING"

        level, _ = compute_pressure(899, 1000)
        assert level == "WARNING"

        # CRITICAL >= 0.90 and < 1.00
        level, _ = compute_pressure(900, 1000)
        assert level == "CRITICAL"

        level, _ = compute_pressure(999, 1000)
        assert level == "CRITICAL"

    def test_large_numbers(self):
        level, ratio = compute_pressure(100000, 200000)
        assert level == "SAFE"  # 0.5 < 0.65
        assert ratio == pytest.approx(0.5)

    def test_zero_used_tokens(self):
        level, ratio = compute_pressure(0, 128000)
        assert level == "SAFE"
        assert ratio == pytest.approx(0.0)
