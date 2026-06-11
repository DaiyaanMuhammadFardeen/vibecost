"""Shared fixtures for vibecost tests."""

from __future__ import annotations

import pytest

from vibecost.config.models import load_model
from vibecost.types.cost import CostBreakdown, ComparisonResult, ComparisonRow
from vibecost.types.model import Model
from vibecost.types.scan import (
    ContentProfile,
    FileEntry,
    FileMap,
    ScanResult,
)
from vibecost.types.simulation import SimParams, SimulationResult, LoopResult


@pytest.fixture
def scan_result_minimal() -> ScanResult:
    """A minimal ScanResult with 2 file entries (no profiles)."""
    fm = FileMap()
    fm.add_file(
        FileEntry(
            path="/project/main.py",
            relative_path="main.py",
            size_bytes=200,
            char_count=180,
            tokens=45,
            content_type=".py",
        )
    )
    fm.add_file(
        FileEntry(
            path="/project/utils.py",
            relative_path="utils.py",
            size_bytes=300,
            char_count=270,
            tokens=68,
            content_type=".py",
        )
    )
    return ScanResult(
        directory="/project",
        total_files=fm.total_files,
        skipped_binary=0,
        skipped_ignored=0,
        total_size_bytes=fm.total_size_bytes,
        total_char_count=fm.total_char_count,
        total_tokens=fm.total_tokens,
        file_map=fm,
    )


@pytest.fixture
def scan_result_with_profiles() -> ScanResult:
    """A ScanResult with 3 files, each with a ContentProfile."""
    fm = FileMap()

    profile_a = ContentProfile(
        english_chars=50, code_chars=130, cjk_chars=0, json_chars=0,
        other_chars=0, total_chars=180,
        english_ratio=50 / 180, code_ratio=130 / 180,
    )
    fm.add_file(
        FileEntry(
            path="/project/app.py",
            relative_path="app.py",
            size_bytes=210,
            char_count=180,
            tokens=48,
            content_type=".py",
            profile=profile_a,
        )
    )

    profile_b = ContentProfile(
        english_chars=200, code_chars=50, cjk_chars=0, json_chars=0,
        other_chars=0, total_chars=250,
        english_ratio=200 / 250, code_ratio=50 / 250,
    )
    fm.add_file(
        FileEntry(
            path="/project/README.md",
            relative_path="README.md",
            size_bytes=280,
            char_count=250,
            tokens=62,
            content_type=".md",
            profile=profile_b,
        )
    )

    profile_c = ContentProfile(
        english_chars=10, code_chars=10, cjk_chars=0, json_chars=80,
        other_chars=0, total_chars=100,
        english_ratio=0.1, code_ratio=0.1, json_ratio=0.8,
    )
    fm.add_file(
        FileEntry(
            path="/project/config.json",
            relative_path="config.json",
            size_bytes=120,
            char_count=100,
            tokens=28,
            content_type=".json",
            profile=profile_c,
        )
    )

    return ScanResult(
        directory="/project",
        total_files=fm.total_files,
        skipped_binary=0,
        skipped_ignored=0,
        total_size_bytes=fm.total_size_bytes,
        total_char_count=fm.total_char_count,
        total_tokens=fm.total_tokens,
        file_map=fm,
    )


@pytest.fixture
def model_gpt4o() -> Model:
    """Real GPT-4o Model from the data file."""
    return load_model("gpt-4o")


@pytest.fixture
def model_claude() -> Model:
    """Real Claude Sonnet 4.5 Model from the data file."""
    return load_model("claude-sonnet-4-5")


@pytest.fixture
def model_o1() -> Model:
    """Real o1 reasoning Model from the data file."""
    return load_model("o1")


@pytest.fixture
def model_no_cache() -> Model:
    """A model without prompt caching support (Llama 3.3)."""
    return load_model("llama-3-3-70b")


@pytest.fixture
def sim_params_simple() -> SimParams:
    """Simple 1-loop simulation with known values."""
    return SimParams(
        model_id="gpt-4o",
        base_tokens=1000,
        output_estimate=500,
        loops=1,
        is_reasoning=False,
        context_window=128000,
    )


@pytest.fixture
def sim_params_multi() -> SimParams:
    """3-loop simulation with known values for quadratic growth."""
    return SimParams(
        model_id="gpt-4o",
        base_tokens=1000,
        output_estimate=500,
        loops=3,
        is_reasoning=False,
        context_window=128000,
    )


@pytest.fixture
def sim_params_reasoning() -> SimParams:
    """Simulation with reasoning model parameters."""
    return SimParams(
        model_id="o1",
        base_tokens=2000,
        output_estimate=800,
        loops=3,
        thinking_ratio=2.0,
        max_thinking_tokens=32768,
        is_reasoning=True,
        context_window=200000,
    )


@pytest.fixture
def simulation_result_simple(
    sim_params_simple: SimParams,
) -> SimulationResult:
    """A SimulationResult for 1 loop from known SimParams."""
    from vibecost.simulation.agent_loop import simulate_agent_loops
    return simulate_agent_loops(sim_params_simple)


@pytest.fixture
def simulation_result_multi(
    sim_params_multi: SimParams,
) -> SimulationResult:
    """A SimulationResult for 3 loops from known SimParams."""
    from vibecost.simulation.agent_loop import simulate_agent_loops
    return simulate_agent_loops(sim_params_multi)


@pytest.fixture
def cost_breakdown_simple(
    simulation_result_simple: SimulationResult,
    model_gpt4o: Model,
) -> CostBreakdown:
    """A CostBreakdown for the simple 1-loop simulation."""
    from vibecost.costs.calculator import compute_costs
    return compute_costs(simulation_result_simple, model_gpt4o)


@pytest.fixture
def cost_breakdown_multi(
    simulation_result_multi: SimulationResult,
    model_gpt4o: Model,
) -> CostBreakdown:
    """A CostBreakdown for the 3-loop simulation."""
    from vibecost.costs.calculator import compute_costs
    return compute_costs(simulation_result_multi, model_gpt4o)


# -----------------------------------------------------------------------
# Fixtures for prompt prediction and renderer tests
# -----------------------------------------------------------------------


@pytest.fixture(scope="session")
def temp_scan_dir(tmp_path_factory):
    """Create a temp directory with sample files for content-preview tests."""
    base = tmp_path_factory.mktemp("vibecost-scan")
    src = base / "src"
    docs = base / "docs"
    src.mkdir()
    docs.mkdir()
    (src / "__init__.py").write_text("")
    (src / "main.py").write_text(
        "def main():\n"
        "    print('hello world')\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    (src / "api.py").write_text(
        "from flask import Flask\n"
        "app = Flask(__name__)\n"
        "\n"
        "def handler():\n"
        "    return {'status': 'ok'}\n"
    )
    (docs / "readme.md").write_text(
        "# Project Documentation\n"
        "\n"
        "Welcome to the documentation for this project.\n"
        "It contains all the information you need.\n"
    )
    return base


@pytest.fixture(scope="session")
def scan_result_with_real_files(temp_scan_dir):
    """ScanResult with files that actually exist on disk (for content preview)."""
    file_map = FileMap()
    for fpath in sorted(temp_scan_dir.rglob("*")):
        if fpath.is_file():
            rel = str(fpath.relative_to(temp_scan_dir))
            text = fpath.read_text()
            tokens = max(1, len(text) // 4)
            file_map.add_file(FileEntry(
                path=str(fpath),
                relative_path=rel,
                size_bytes=fpath.stat().st_size,
                char_count=len(text),
                tokens=tokens,
                content_type=fpath.suffix,
                is_binary=False,
            ))
    return ScanResult(
        directory=str(temp_scan_dir),
        total_files=file_map.total_files,
        skipped_binary=file_map.skipped_binary,
        skipped_ignored=file_map.skipped_ignored,
        total_size_bytes=file_map.total_size_bytes,
        total_char_count=file_map.total_char_count,
        total_tokens=file_map.total_tokens,
        file_map=file_map,
    )


@pytest.fixture
def cost_breakdown_fixed() -> CostBreakdown:
    """A CostBreakdown with known fixed values."""
    return CostBreakdown(
        model_id="gpt-4o",
        display_name="GPT-4o",
        total_input_tokens=1000,
        total_output_tokens=500,
        thinking_tokens=0,
        cacheable_tokens=500,
        dynamic_tokens=500,
        input_cost=0.0025,
        output_cost=0.0050,
        cache_write_cost=0.0,
        cache_read_cost=0.0,
        total_cost=0.0075,
        cache_savings=0.0,
        no_cache_baseline=0.0075,
        context_window=128000,
        pressure_level="SAFE",
        pressure_ratio=0.0078,
        max_safe_loops=10,
    )


@pytest.fixture
def simulation_result_fixed() -> SimulationResult:
    """A SimulationResult with known fixed values."""
    return SimulationResult(
        model_id="gpt-4o",
        loops=3,
        base_context_tokens=800,
        total_input_tokens=3000,
        total_output_tokens=1500,
        total_billed_tokens=1500,
        thinking_tokens=0,
        loop_breakdown=[],
        max_safe_loops=10,
    )


@pytest.fixture
def comparison_result() -> ComparisonResult:
    """A ComparisonResult with 3 rows (one overflow, two safe)."""
    return ComparisonResult(
        directory="/tmp/test",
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
            ComparisonRow(
                model_id="claude-opus-4",
                display_name="Claude Opus 4",
                provider="anthropic",
                input_tokens=1000,
                output_tokens=500,
                thinking_tokens=0,
                billed_output_tokens=500,
                context_ratio=0.12,
                pressure_level="OVERFLOW",
                total_cost=0.03,
            ),
            ComparisonRow(
                model_id="gpt-4o-mini",
                display_name="GPT-4o Mini",
                provider="openai",
                input_tokens=1000,
                output_tokens=500,
                thinking_tokens=0,
                billed_output_tokens=500,
                context_ratio=0.05,
                pressure_level="SAFE",
                total_cost=0.003,
            ),
        ],
    )
