"""Tests for vibecost.prompt.mcp_tools."""

from __future__ import annotations

import pytest

from vibecost.prompt.mcp_tools import (
    BUILTIN_MCP_TOOLS,
    load_mcp_tools,
    predict_tool_calls,
)
from vibecost.types.prompt import MCPToolDef, PredictedCall


class TestBuiltinMCPTools:
    EXPECTED_TOOLS = {
        "think",
        "edit_file",
        "write_file",
        "read_file",
        "grep_search",
        "glob_list",
        "execute_command",
    }

    def test_has_all_expected_tools(self):
        assert set(BUILTIN_MCP_TOOLS.keys()) == self.EXPECTED_TOOLS

    def test_all_are_mcp_tool_def_instances(self):
        for tool in BUILTIN_MCP_TOOLS.values():
            assert isinstance(tool, MCPToolDef)

    def test_all_have_non_empty_descriptions(self):
        for name, tool in BUILTIN_MCP_TOOLS.items():
            assert tool.description, f"Tool '{name}' has empty description"

    def test_think_tool_has_thought_param(self):
        tool = BUILTIN_MCP_TOOLS["think"]
        assert any(p.name == "thought" for p in tool.parameters)

    def test_edit_file_has_required_params(self):
        tool = BUILTIN_MCP_TOOLS["edit_file"]
        param_names = {p.name for p in tool.parameters}
        assert "file_path" in param_names
        assert "old_string" in param_names
        assert "new_string" in param_names

    def test_read_file_has_file_path_param(self):
        tool = BUILTIN_MCP_TOOLS["read_file"]
        param_names = {p.name for p in tool.parameters}
        assert "file_path" in param_names

    def test_write_file_has_content_param(self):
        tool = BUILTIN_MCP_TOOLS["write_file"]
        param_names = {p.name for p in tool.parameters}
        assert "content" in param_names
        assert "file_path" in param_names

    def test_grep_search_has_pattern_param(self):
        tool = BUILTIN_MCP_TOOLS["grep_search"]
        param_names = {p.name for p in tool.parameters}
        assert "pattern" in param_names

    def test_execute_command_has_command_param(self):
        tool = BUILTIN_MCP_TOOLS["execute_command"]
        param_names = {p.name for p in tool.parameters}
        assert "command" in param_names

    def test_all_is_builtin_flag(self):
        for tool in BUILTIN_MCP_TOOLS.values():
            assert tool.is_builtin is True


class TestLoadMCPTools:
    def test_returns_builtins_when_no_path(self):
        tools = load_mcp_tools()
        assert tools == BUILTIN_MCP_TOOLS

    def test_returns_builtins_when_none(self):
        tools = load_mcp_tools(tools_path=None)
        assert tools == BUILTIN_MCP_TOOLS

    def test_returns_builtins_when_path_not_found(self):
        tools = load_mcp_tools(tools_path="/nonexistent/tools.json")
        assert set(tools.keys()) == set(BUILTIN_MCP_TOOLS.keys())

    def test_returns_builtins_for_invalid_extension(self):
        tools = load_mcp_tools(tools_path="/tmp/tools.txt")
        assert set(tools.keys()) == set(BUILTIN_MCP_TOOLS.keys())

    def test_builtins_are_not_mutable(self):
        tools = load_mcp_tools()
        tools["custom"] = MCPToolDef(name="custom", description="custom")
        assert "custom" not in BUILTIN_MCP_TOOLS


class TestPredictToolCalls:
    def test_always_includes_think(self):
        calls = predict_tool_calls("hello world", [], BUILTIN_MCP_TOOLS)
        assert any(c.tool_name == "think" for c in calls)

    def test_empty_query_returns_think_only(self):
        calls = predict_tool_calls("", [], BUILTIN_MCP_TOOLS)
        assert len(calls) == 1
        assert calls[0].tool_name == "think"

    def test_read_keyword_adds_read_file(self):
        calls = predict_tool_calls("read the code", [], BUILTIN_MCP_TOOLS)
        assert any(c.tool_name == "read_file" for c in calls)

    def test_view_keyword_adds_read_file(self):
        calls = predict_tool_calls("view this file", [], BUILTIN_MCP_TOOLS)
        assert any(c.tool_name == "read_file" for c in calls)

    def test_edit_keyword_adds_edit_file(self):
        calls = predict_tool_calls("edit the main.py file", [], BUILTIN_MCP_TOOLS)
        assert any(c.tool_name == "edit_file" for c in calls)

    def test_fix_keyword_adds_edit_file(self):
        calls = predict_tool_calls("fix the bug", [], BUILTIN_MCP_TOOLS)
        assert any(c.tool_name == "edit_file" for c in calls)

    def test_create_keyword_adds_write_file(self):
        calls = predict_tool_calls("create a new module", [], BUILTIN_MCP_TOOLS)
        assert any(c.tool_name == "write_file" for c in calls)

    def test_generate_keyword_adds_write_file(self):
        calls = predict_tool_calls("generate a script", [], BUILTIN_MCP_TOOLS)
        assert any(c.tool_name == "write_file" for c in calls)

    def test_search_keyword_adds_grep_search(self):
        calls = predict_tool_calls("search for bugs", [], BUILTIN_MCP_TOOLS)
        assert any(c.tool_name == "grep_search" for c in calls)

    def test_find_keyword_adds_grep_search(self):
        calls = predict_tool_calls("find the function", [], BUILTIN_MCP_TOOLS)
        assert any(c.tool_name == "grep_search" for c in calls)

    def test_look_for_phrase_adds_grep_search(self):
        calls = predict_tool_calls("look for the error", [], BUILTIN_MCP_TOOLS)
        assert any(c.tool_name == "grep_search" for c in calls)

    def test_run_keyword_adds_execute_command(self):
        calls = predict_tool_calls("run the tests", [], BUILTIN_MCP_TOOLS)
        assert any(c.tool_name == "execute_command" for c in calls)

    def test_execute_keyword_adds_execute_command(self):
        calls = predict_tool_calls("execute the build", [], BUILTIN_MCP_TOOLS)
        assert any(c.tool_name == "execute_command" for c in calls)

    def test_edit_with_read_calls_includes_read_file(self):
        read_calls = [
            PredictedCall(
                tool_name="read_file",
                arguments={"file_path": "main.py"},
                result_tokens=512,
            )
        ]
        calls = predict_tool_calls("edit main.py", read_calls, BUILTIN_MCP_TOOLS)
        assert any(c.tool_name == "read_file" for c in calls)
        assert any(c.tool_name == "edit_file" for c in calls)

    def test_multiple_tool_types_returned(self):
        calls = predict_tool_calls(
            "read edit create search run", [], BUILTIN_MCP_TOOLS
        )
        tool_names = {c.tool_name for c in calls}
        assert "think" in tool_names
        assert "read_file" in tool_names
        assert "edit_file" in tool_names
        assert "write_file" in tool_names
        assert "grep_search" in tool_names
        assert "execute_command" in tool_names

    def test_think_only_appears_once(self):
        calls = predict_tool_calls("read edit create search run", [], BUILTIN_MCP_TOOLS)
        think_count = sum(1 for c in calls if c.tool_name == "think")
        assert think_count == 1

    def test_result_tokens_are_positive(self):
        calls = predict_tool_calls("read the code", [], BUILTIN_MCP_TOOLS)
        for c in calls:
            assert c.result_tokens > 0

    def test_think_is_first_in_list(self):
        calls = predict_tool_calls("read the code", [], BUILTIN_MCP_TOOLS)
        assert calls[0].tool_name == "think"

    def test_read_file_has_empty_args_when_no_read_calls(self):
        calls = predict_tool_calls("read the code", [], BUILTIN_MCP_TOOLS)
        read_call = next(c for c in calls if c.tool_name == "read_file")
        assert read_call.arguments == {}
