"""Tests for vibecost.simulation.context_assembler."""

from __future__ import annotations

import pytest

from vibecost.types.scan import ScanResult, FileMap, FileEntry, ContentProfile
from vibecost.simulation.context_assembler import (
    assemble_context,
    _get_chat_overhead,
    _aggregate_content_profile,
)


class TestGetChatOverhead:
    def test_no_model_fallback(self):
        overhead = _get_chat_overhead(None, num_files=3)
        assert overhead == 3 * 8 + 8  # 32

    def test_openai_overhead(self, model_gpt4o):
        overhead = _get_chat_overhead(model_gpt4o, num_files=2)
        # priming=2 + per_message=4*(1+2) + per_tool_call=7*2
        assert overhead == 2 + 12 + 14  # 28

    def test_anthropic_overhead(self, model_claude):
        overhead = _get_chat_overhead(model_claude, num_files=2)
        # per_message=3*(1+2) + per_tool_use_block=8*2 + cache_control=4 + thinking_prefix=1
        assert overhead == 9 + 16 + 4 + 1  # 30

    def test_zero_files(self, model_gpt4o):
        overhead = _get_chat_overhead(model_gpt4o, num_files=0)
        # priming=2 + per_message=4*(1+0)
        assert overhead == 2 + 4  # 6


class TestAggregateContentProfile:
    def test_empty_scan(self):
        fm = FileMap()
        sr = ScanResult(
            directory="/", total_files=0, skipped_binary=0,
            skipped_ignored=0, total_size_bytes=0, total_char_count=0,
            total_tokens=0, file_map=fm,
        )
        profile = _aggregate_content_profile(sr)
        assert profile.total_chars == 0
        assert profile.english_ratio == 0.0
        assert profile.code_ratio == 0.0

    def test_three_files_mixed(self, scan_result_with_profiles):
        profile = _aggregate_content_profile(scan_result_with_profiles)
        expected_total = 180 + 250 + 100  # 530
        assert profile.total_chars == expected_total
        assert profile.english_chars == 50 + 200 + 10
        assert profile.code_chars == 130 + 50 + 10
        assert profile.json_chars == 80
        assert profile.english_ratio == pytest.approx(260 / 530)
        assert profile.code_ratio == pytest.approx(190 / 530)

    def test_entries_without_profile_skipped(self):
        """Entries with profile=None should be skipped in aggregation."""
        fm = FileMap()
        fm.add_file(FileEntry(
            path="/a.py", relative_path="a.py", size_bytes=100,
            char_count=50, tokens=10, content_type=".py", profile=None,
        ))
        fm.add_file(FileEntry(
            path="/b.py", relative_path="b.py", size_bytes=100,
            char_count=50, tokens=10, content_type=".py",
            profile=ContentProfile(english_chars=20, code_chars=30, total_chars=50),
        ))
        sr = ScanResult(
            directory="/", total_files=2, skipped_binary=0,
            skipped_ignored=0, total_size_bytes=200, total_char_count=100,
            total_tokens=20, file_map=fm,
        )
        profile = _aggregate_content_profile(sr)
        assert profile.total_chars == 50
        assert profile.english_chars == 20
        assert profile.code_chars == 30


class TestAssembleContext:
    def test_empty_scan_result(self):
        fm = FileMap()
        sr = ScanResult(
            directory="/empty", total_files=0, skipped_binary=0,
            skipped_ignored=0, total_size_bytes=0, total_char_count=0,
            total_tokens=0, file_map=fm,
        )
        ctx = assemble_context(sr)
        assert ctx.system_prompt_text == "You are a helpful AI assistant."
        assert ctx.system_prompt_tokens > 0
        assert ctx.file_context_tokens == 0
        assert ctx.conversation_tokens == 0
        assert ctx.tool_result_tokens == 0
        # overhead for 0 files, no model: 0*8 + 8 = 8
        assert ctx.overhead_tokens == 8
        assert ctx.total_tokens == ctx.system_prompt_tokens + 8

    def test_with_few_files(self, scan_result_minimal):
        ctx = assemble_context(scan_result_minimal)
        assert ctx.system_prompt_text == "You are a helpful AI assistant."
        assert ctx.file_context_tokens > 0
        # 2 files, no model => overhead = 2*8 + 8 = 24
        assert ctx.overhead_tokens == 2 * 8 + 8
        assert ctx.total_tokens == (
            ctx.system_prompt_tokens
            + ctx.file_context_tokens
            + ctx.overhead_tokens
        )

    def test_system_prompt_counted_correctly(self):
        fm = FileMap()
        sr = ScanResult(
            directory="/", total_files=0, skipped_binary=0,
            skipped_ignored=0, total_size_bytes=0, total_char_count=0,
            total_tokens=0, file_map=fm,
        )
        custom_prompt = "You are a code review assistant."
        ctx = assemble_context(sr, system_prompt=custom_prompt)
        assert ctx.system_prompt_text == custom_prompt
        # The token count should be different from the default
        assert ctx.system_prompt_tokens > 0

    def test_openai_overhead_in_total(self, scan_result_minimal, model_gpt4o):
        """With GPT-4o, overhead is calculated using OpenAI chat format."""
        ctx = assemble_context(scan_result_minimal, model=model_gpt4o)
        expected_overhead = 2 + 4 * (1 + 2) + 7 * 2  # 28
        assert ctx.overhead_tokens == expected_overhead
        assert ctx.total_tokens == (
            ctx.system_prompt_tokens
            + ctx.file_context_tokens
            + ctx.overhead_tokens
        )

    def test_anthropic_overhead_in_total(self, scan_result_minimal, model_claude):
        ctx = assemble_context(scan_result_minimal, model=model_claude)
        expected_overhead = 3 * (1 + 2) + 8 * 2 + 4 + 1  # 30
        assert ctx.overhead_tokens == expected_overhead

    def test_content_profile_aggregated(self, scan_result_with_profiles):
        ctx = assemble_context(scan_result_with_profiles)
        assert ctx.content_profile is not None
        assert ctx.content_profile.total_chars == 530
        assert ctx.content_profile.english_ratio == pytest.approx(260 / 530)

    def test_content_profile_empty_scan(self):
        fm = FileMap()
        sr = ScanResult(
            directory="/", total_files=0, skipped_binary=0,
            skipped_ignored=0, total_size_bytes=0, total_char_count=0,
            total_tokens=0, file_map=fm,
        )
        ctx = assemble_context(sr)
        assert ctx.content_profile is not None
        assert ctx.content_profile.total_chars == 0
