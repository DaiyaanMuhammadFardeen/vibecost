"""Tests for vibecost.renderer modules (summary, comparison, overflow)."""

from __future__ import annotations

import json
from io import StringIO

import pytest
from rich.console import Console

from vibecost.renderer.summary import render_summary, render_json_output, _format_size
from vibecost.renderer.comparison import render_comparison, _pick_best_value
from vibecost.renderer.overflow import format_overflow_warning, render_overflow_warning
from vibecost.types.cost import CostBreakdown, ComparisonResult, ComparisonRow
from vibecost.types.scan import ScanResult, FileMap
from vibecost.types.simulation import SimulationResult


class TestFormatSize:
    def test_zero_bytes(self):
        assert _format_size(0) == "0.0 B"

    def test_bytes(self):
        assert _format_size(500) == "500.0 B"
        assert _format_size(1) == "1.0 B"
        assert _format_size(1023) == "1023.0 B"

    def test_kilobytes(self):
        assert _format_size(1024) == "1.0 KB"
        assert _format_size(2048) == "2.0 KB"
        assert _format_size(1536) == "1.5 KB"

    def test_megabytes(self):
        assert _format_size(1048576) == "1.0 MB"
        assert _format_size(1572864) == "1.5 MB"

    def test_gigabytes(self):
        assert _format_size(1073741824) == "1.0 GB"
        assert _format_size(1610612736) == "1.5 GB"

    def test_terabytes(self):
        assert _format_size(1099511627776) == "1.0 TB"


class TestRenderJsonOutput:
    def test_returns_valid_json(
        self, scan_result_minimal, simulation_result_fixed, cost_breakdown_fixed
    ):
        output = render_json_output(
            scan_result_minimal, simulation_result_fixed, cost_breakdown_fixed
        )
        data = json.loads(output)
        assert "scan" in data
        assert "simulation" in data
        assert "cost" in data

    def test_scan_has_expected_keys(
        self, scan_result_minimal, simulation_result_fixed, cost_breakdown_fixed
    ):
        output = render_json_output(
            scan_result_minimal, simulation_result_fixed, cost_breakdown_fixed
        )
        data = json.loads(output)
        scan = data["scan"]
        assert "directory" in scan
        assert "total_files" in scan
        assert "file_map" in scan
        assert scan["directory"] == "/project"

    def test_simulation_has_model_id(
        self, scan_result_minimal, simulation_result_fixed, cost_breakdown_fixed
    ):
        output = render_json_output(
            scan_result_minimal, simulation_result_fixed, cost_breakdown_fixed
        )
        data = json.loads(output)
        assert data["simulation"]["model_id"] == "gpt-4o"
        assert data["simulation"]["loops"] == 3

    def test_cost_has_pricing(
        self, scan_result_minimal, simulation_result_fixed, cost_breakdown_fixed
    ):
        output = render_json_output(
            scan_result_minimal, simulation_result_fixed, cost_breakdown_fixed
        )
        data = json.loads(output)
        assert data["cost"]["total_cost"] == 0.0075
        assert data["cost"]["input_cost"] == 0.0025
        assert data["cost"]["output_cost"] == 0.0050


class TestFormatOverflowWarning:
    def test_safe_returns_none(self, cost_breakdown_fixed):
        assert format_overflow_warning(cost_breakdown_fixed) is None

    def test_elevated_returns_none(self):
        cost = CostBreakdown(
            model_id="gpt-4o",
            display_name="GPT-4o",
            total_input_tokens=30000,
            total_output_tokens=500,
            thinking_tokens=0,
            cacheable_tokens=0,
            dynamic_tokens=0,
            input_cost=0.0,
            output_cost=0.0,
            cache_write_cost=0.0,
            cache_read_cost=0.0,
            total_cost=0.0,
            cache_savings=0.0,
            no_cache_baseline=0.0,
            context_window=128000,
            pressure_level="ELEVATED",
            pressure_ratio=0.2344,
            max_safe_loops=10,
        )
        assert format_overflow_warning(cost) is None

    def test_warning_returns_none(self):
        cost = CostBreakdown(
            model_id="gpt-4o",
            display_name="GPT-4o",
            total_input_tokens=80000,
            total_output_tokens=500,
            thinking_tokens=0,
            cacheable_tokens=0,
            dynamic_tokens=0,
            input_cost=0.0,
            output_cost=0.0,
            cache_write_cost=0.0,
            cache_read_cost=0.0,
            total_cost=0.0,
            cache_savings=0.0,
            no_cache_baseline=0.0,
            context_window=128000,
            pressure_level="WARNING",
            pressure_ratio=0.625,
            max_safe_loops=5,
        )
        assert format_overflow_warning(cost) is None

    def test_critical_returns_warning(self):
        cost = CostBreakdown(
            model_id="gpt-4o",
            display_name="GPT-4o",
            total_input_tokens=120000,
            total_output_tokens=500,
            thinking_tokens=0,
            cacheable_tokens=0,
            dynamic_tokens=0,
            input_cost=0.0,
            output_cost=0.0,
            cache_write_cost=0.0,
            cache_read_cost=0.0,
            total_cost=0.0,
            cache_savings=0.0,
            no_cache_baseline=0.0,
            context_window=128000,
            pressure_level="CRITICAL",
            pressure_ratio=0.9375,
            max_safe_loops=0,
        )
        msg = format_overflow_warning(cost)
        assert msg is not None
        assert "93.8%" in msg

    def test_overflow_returns_warning_with_amount(self):
        cost = CostBreakdown(
            model_id="gpt-4o",
            display_name="GPT-4o",
            total_input_tokens=150000,
            total_output_tokens=500,
            thinking_tokens=0,
            cacheable_tokens=0,
            dynamic_tokens=0,
            input_cost=0.0,
            output_cost=0.0,
            cache_write_cost=0.0,
            cache_read_cost=0.0,
            total_cost=0.0,
            cache_savings=0.0,
            no_cache_baseline=0.0,
            context_window=128000,
            pressure_level="OVERFLOW",
            pressure_ratio=1.1719,
            max_safe_loops=0,
        )
        msg = format_overflow_warning(cost)
        assert msg is not None
        assert "OVERFLOW" in msg
        assert "22,000" in msg

    def test_overflow_with_zero_context_window(self):
        cost = CostBreakdown(
            model_id="test",
            display_name="Test",
            total_input_tokens=100,
            total_output_tokens=0,
            thinking_tokens=0,
            cacheable_tokens=0,
            dynamic_tokens=0,
            input_cost=0.0,
            output_cost=0.0,
            cache_write_cost=0.0,
            cache_read_cost=0.0,
            total_cost=0.0,
            cache_savings=0.0,
            no_cache_baseline=0.0,
            context_window=0,
            pressure_level="OVERFLOW",
            pressure_ratio=float("inf"),
            max_safe_loops=0,
        )
        msg = format_overflow_warning(cost)
        assert msg is not None
        assert "OVERFLOW" in msg


class TestRenderOverflowWarning:
    def test_safe_does_nothing(self, cost_breakdown_fixed):
        buf = StringIO()
        console = Console(file=buf)
        render_overflow_warning(cost_breakdown_fixed, console=console)
        assert buf.getvalue() == ""

    def test_elevated_does_nothing(self):
        cost = CostBreakdown(
            model_id="gpt-4o",
            display_name="GPT-4o",
            total_input_tokens=30000,
            total_output_tokens=500,
            thinking_tokens=0,
            cacheable_tokens=0,
            dynamic_tokens=0,
            input_cost=0.0,
            output_cost=0.0,
            cache_write_cost=0.0,
            cache_read_cost=0.0,
            total_cost=0.0,
            cache_savings=0.0,
            no_cache_baseline=0.0,
            context_window=128000,
            pressure_level="ELEVATED",
            pressure_ratio=0.2344,
            max_safe_loops=10,
        )
        buf = StringIO()
        console = Console(file=buf)
        render_overflow_warning(cost, console=console)
        assert buf.getvalue() == ""

    def test_critical_prints_warning(self):
        cost = CostBreakdown(
            model_id="gpt-4o",
            display_name="GPT-4o",
            total_input_tokens=120000,
            total_output_tokens=500,
            thinking_tokens=0,
            cacheable_tokens=0,
            dynamic_tokens=0,
            input_cost=0.0,
            output_cost=0.0,
            cache_write_cost=0.0,
            cache_read_cost=0.0,
            total_cost=0.0,
            cache_savings=0.0,
            no_cache_baseline=0.0,
            context_window=128000,
            pressure_level="CRITICAL",
            pressure_ratio=0.9375,
            max_safe_loops=0,
        )
        buf = StringIO()
        console = Console(file=buf)
        render_overflow_warning(cost, console=console)
        assert buf.getvalue().strip() != ""

    def test_overflow_prints_warning(self):
        cost = CostBreakdown(
            model_id="gpt-4o",
            display_name="GPT-4o",
            total_input_tokens=150000,
            total_output_tokens=500,
            thinking_tokens=0,
            cacheable_tokens=0,
            dynamic_tokens=0,
            input_cost=0.0,
            output_cost=0.0,
            cache_write_cost=0.0,
            cache_read_cost=0.0,
            total_cost=0.0,
            cache_savings=0.0,
            no_cache_baseline=0.0,
            context_window=128000,
            pressure_level="OVERFLOW",
            pressure_ratio=1.1719,
            max_safe_loops=0,
        )
        buf = StringIO()
        console = Console(file=buf)
        render_overflow_warning(cost, console=console)
        assert buf.getvalue().strip() != ""


class TestPickBestValue:
    def test_selects_lowest_cost_non_overflow(self, comparison_result):
        best = _pick_best_value(comparison_result.rows)
        assert best is not None
        assert best.model_id == "gpt-4o-mini"

    def test_all_overflow_returns_first(self):
        rows = [
            ComparisonRow(
                model_id="a",
                display_name="A",
                provider="p",
                input_tokens=0,
                output_tokens=0,
                thinking_tokens=0,
                billed_output_tokens=0,
                context_ratio=0.0,
                pressure_level="OVERFLOW",
                total_cost=0.1,
            ),
            ComparisonRow(
                model_id="b",
                display_name="B",
                provider="p",
                input_tokens=0,
                output_tokens=0,
                thinking_tokens=0,
                billed_output_tokens=0,
                context_ratio=0.0,
                pressure_level="OVERFLOW",
                total_cost=0.05,
            ),
        ]
        best = _pick_best_value(rows)
        assert best is not None
        assert best.model_id == "a"

    def test_empty_list_returns_none(self):
        assert _pick_best_value([]) is None

    def test_single_row(self):
        rows = [
            ComparisonRow(
                model_id="gpt-4o",
                display_name="GPT-4o",
                provider="openai",
                input_tokens=1000,
                output_tokens=500,
                thinking_tokens=0,
                billed_output_tokens=500,
                context_ratio=0.1,
                pressure_level="SAFE",
                total_cost=0.01,
            ),
        ]
        best = _pick_best_value(rows)
        assert best is not None
        assert best.model_id == "gpt-4o"

    def test_all_safe_picks_lowest_cost(self):
        rows = [
            ComparisonRow(
                model_id="expensive",
                display_name="Expensive",
                provider="p",
                input_tokens=0,
                output_tokens=0,
                thinking_tokens=0,
                billed_output_tokens=0,
                context_ratio=0.0,
                pressure_level="SAFE",
                total_cost=10.0,
            ),
            ComparisonRow(
                model_id="cheap",
                display_name="Cheap",
                provider="p",
                input_tokens=0,
                output_tokens=0,
                thinking_tokens=0,
                billed_output_tokens=0,
                context_ratio=0.0,
                pressure_level="SAFE",
                total_cost=0.5,
            ),
        ]
        best = _pick_best_value(rows)
        assert best is not None
        assert best.model_id == "cheap"

    def test_mixed_overflow_and_critical_picks_non_critical(self):
        rows = [
            ComparisonRow(
                model_id="overflow",
                display_name="Overflow",
                provider="p",
                input_tokens=0,
                output_tokens=0,
                thinking_tokens=0,
                billed_output_tokens=0,
                context_ratio=0.0,
                pressure_level="OVERFLOW",
                total_cost=0.01,
            ),
            ComparisonRow(
                model_id="safe",
                display_name="Safe",
                provider="p",
                input_tokens=0,
                output_tokens=0,
                thinking_tokens=0,
                billed_output_tokens=0,
                context_ratio=0.0,
                pressure_level="SAFE",
                total_cost=1.0,
            ),
        ]
        best = _pick_best_value(rows)
        assert best is not None
        assert best.model_id == "safe"


class TestRenderComparison:
    def test_no_crash_with_empty_rows(self):
        comparison = ComparisonResult(directory="/test", output_estimate=500, rows=[])
        console = Console(file=StringIO())
        render_comparison(comparison, console=console)

    def test_no_crash_with_rows(self, comparison_result):
        console = Console(file=StringIO())
        render_comparison(comparison_result, console=console)

    def test_output_not_empty(self, comparison_result):
        buf = StringIO()
        console = Console(file=buf)
        render_comparison(comparison_result, console=console)
        assert buf.getvalue().strip() != ""

    def test_single_row_no_crash(self):
        comparison = ComparisonResult(
            directory="/test",
            output_estimate=500,
            rows=[
                ComparisonRow(
                    model_id="gpt-4o",
                    display_name="GPT-4o",
                    provider="openai",
                    input_tokens=1000,
                    output_tokens=500,
                    thinking_tokens=0,
                    billed_output_tokens=500,
                    context_ratio=0.1,
                    pressure_level="SAFE",
                    total_cost=0.01,
                ),
            ],
        )
        console = Console(file=StringIO())
        render_comparison(comparison, console=console)


class TestRenderSummary:
    def test_no_crash(
        self, scan_result_minimal, simulation_result_fixed, cost_breakdown_fixed
    ):
        buf = StringIO()
        console = Console(file=buf)
        render_summary(
            scan_result_minimal,
            simulation_result_fixed,
            cost_breakdown_fixed,
            console=console,
        )

    def test_output_not_empty(
        self, scan_result_minimal, simulation_result_fixed, cost_breakdown_fixed
    ):
        buf = StringIO()
        console = Console(file=buf)
        render_summary(
            scan_result_minimal,
            simulation_result_fixed,
            cost_breakdown_fixed,
            console=console,
        )
        assert buf.getvalue().strip() != ""

    def test_with_assembled_context_no_crash(
        self, scan_result_minimal, simulation_result_fixed, cost_breakdown_fixed
    ):
        from vibecost.types.simulation import AssembledContext

        assembled = AssembledContext(
            system_prompt_tokens=100,
            file_context_tokens=500,
            overhead_tokens=50,
            total_tokens=650,
        )
        buf = StringIO()
        console = Console(file=buf)
        render_summary(
            scan_result_minimal,
            simulation_result_fixed,
            cost_breakdown_fixed,
            assembled=assembled,
            console=console,
        )
        assert buf.getvalue().strip() != ""

    def test_overflow_does_not_crash(self):
        cost = CostBreakdown(
            model_id="gpt-4o",
            display_name="GPT-4o",
            total_input_tokens=150000,
            total_output_tokens=500,
            thinking_tokens=0,
            cacheable_tokens=0,
            dynamic_tokens=0,
            input_cost=0.0,
            output_cost=0.0,
            cache_write_cost=0.0,
            cache_read_cost=0.0,
            total_cost=0.0,
            cache_savings=0.0,
            no_cache_baseline=0.0,
            context_window=128000,
            pressure_level="OVERFLOW",
            pressure_ratio=1.2,
            max_safe_loops=0,
        )
        sr = ScanResult(
            directory="/",
            total_files=0,
            skipped_binary=0,
            skipped_ignored=0,
            total_size_bytes=0,
            total_char_count=0,
            total_tokens=0,
            file_map=FileMap(),
        )
        sim = SimulationResult(
            model_id="gpt-4o",
            loops=0,
            base_context_tokens=0,
            total_input_tokens=0,
            total_output_tokens=0,
            total_billed_tokens=0,
            thinking_tokens=0,
        )
        buf = StringIO()
        console = Console(file=buf)
        render_summary(sr, sim, cost, console=console)

    def test_critical_does_not_crash(self):
        cost = CostBreakdown(
            model_id="gpt-4o",
            display_name="GPT-4o",
            total_input_tokens=120000,
            total_output_tokens=500,
            thinking_tokens=0,
            cacheable_tokens=0,
            dynamic_tokens=0,
            input_cost=0.0,
            output_cost=0.0,
            cache_write_cost=0.0,
            cache_read_cost=0.0,
            total_cost=0.0,
            cache_savings=0.0,
            no_cache_baseline=0.0,
            context_window=128000,
            pressure_level="CRITICAL",
            pressure_ratio=0.9375,
            max_safe_loops=0,
        )
        sr = ScanResult(
            directory="/",
            total_files=0,
            skipped_binary=0,
            skipped_ignored=0,
            total_size_bytes=0,
            total_char_count=0,
            total_tokens=0,
            file_map=FileMap(),
        )
        sim = SimulationResult(
            model_id="gpt-4o",
            loops=0,
            base_context_tokens=0,
            total_input_tokens=0,
            total_output_tokens=0,
            total_billed_tokens=0,
            thinking_tokens=0,
        )
        buf = StringIO()
        console = Console(file=buf)
        render_summary(sr, sim, cost, console=console)
