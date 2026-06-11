"""Built-in MCP tool definitions and tool-call prediction for AI coding agents."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from vibecost.types.prompt import MCPToolDef, MCPToolParam, PredictedCall

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Built-in MCP tool definitions
# ---------------------------------------------------------------------------

BUILTIN_MCP_TOOLS: dict[str, MCPToolDef] = {
    "read_file": MCPToolDef(
        name="read_file",
        description="Read contents of a file",
        parameters=[
            MCPToolParam(name="file_path", type="string",
                         description="Path to file to read", required=True),
            MCPToolParam(name="offset", type="number",
                         description="Line offset to start reading from"),
            MCPToolParam(name="limit", type="number",
                         description="Max lines to read"),
        ],
        is_builtin=True,
    ),
    "grep_search": MCPToolDef(
        name="grep_search",
        description="Search for a pattern across files",
        parameters=[
            MCPToolParam(name="pattern", type="string",
                         description="Regex pattern to search for", required=True),
            MCPToolParam(name="include", type="string",
                         description="File glob pattern to filter"),
        ],
        is_builtin=True,
    ),
    "glob_list": MCPToolDef(
        name="glob_list",
        description="List files matching a glob pattern",
        parameters=[
            MCPToolParam(name="pattern", type="string",
                         description="Glob pattern to match", required=True),
        ],
        is_builtin=True,
    ),
    "edit_file": MCPToolDef(
        name="edit_file",
        description="Edit a file with exact string replacement",
        parameters=[
            MCPToolParam(name="file_path", type="string",
                         description="Path to the file to edit", required=True),
            MCPToolParam(name="old_string", type="string",
                         description="Text to replace", required=True),
            MCPToolParam(name="new_string", type="string",
                         description="Replacement text", required=True),
        ],
        is_builtin=True,
    ),
    "write_file": MCPToolDef(
        name="write_file",
        description="Write or create a file",
        parameters=[
            MCPToolParam(name="file_path", type="string",
                         description="Path to write to", required=True),
            MCPToolParam(name="content", type="string",
                         description="File content", required=True),
        ],
        is_builtin=True,
    ),
    "execute_command": MCPToolDef(
        name="execute_command",
        description="Execute a shell command",
        parameters=[
            MCPToolParam(name="command", type="string",
                         description="Command to run", required=True),
            MCPToolParam(name="description", type="string",
                         description="What the command does"),
        ],
        is_builtin=True,
    ),
    "think": MCPToolDef(
        name="think",
        description="Reason about the problem step by step",
        parameters=[
            MCPToolParam(name="thought", type="string",
                         description="Step-by-step reasoning", required=True),
        ],
        is_builtin=True,
    ),
}


def _parse_tool_def_from_dict(data: dict[str, Any]) -> MCPToolDef | None:
    """Parse an MCPToolDef from a dictionary (JSON or Python dict)."""
    try:
        name = data.get("name", "")
        if not name or not isinstance(name, str):
            logger.warning("MCP tool definition missing 'name' field")
            return None

        description = data.get("description", "")
        if not isinstance(description, str):
            description = str(description)

        params_raw = data.get("parameters", [])
        parameters: list[MCPToolParam] = []
        if isinstance(params_raw, list):
            for p in params_raw:
                if not isinstance(p, dict):
                    continue
                param = MCPToolParam(
                    name=str(p.get("name", "")),
                    type=str(p.get("type", "string")),
                    description=str(p.get("description", "")),
                    required=bool(p.get("required", False)),
                )
                parameters.append(param)

        is_builtin = bool(data.get("is_builtin", False))
        return MCPToolDef(
            name=name,
            description=description,
            parameters=parameters,
            is_builtin=is_builtin,
        )
    except Exception as exc:
        logger.warning("Failed to parse MCP tool definition: %s", exc)
        return None


def _load_tools_from_json(path: str) -> dict[str, MCPToolDef]:
    """Load user-defined MCP tools from a JSON file.

    Expected format:
    {
      "tools": [
        {
          "name": "...",
          "description": "...",
          "parameters": [...],
          "is_builtin": false
        }
      ]
    }
    """
    tools: dict[str, MCPToolDef] = {}
    try:
        with open(path, "r") as f:
            data = json.load(f)

        raw_tools = data
        if isinstance(raw_tools, dict) and "tools" in raw_tools:
            raw_tools = raw_tools["tools"]

        if isinstance(raw_tools, list):
            for item in raw_tools:
                if not isinstance(item, dict):
                    continue
                parsed = _parse_tool_def_from_dict(item)
                if parsed is not None:
                    tools[parsed.name] = parsed
        elif isinstance(raw_tools, dict):
            # Single tool definition
            parsed = _parse_tool_def_from_dict(raw_tools)
            if parsed is not None:
                tools[parsed.name] = parsed
        else:
            logger.warning("Unexpected JSON structure in %s; expected a list or dict", path)
    except FileNotFoundError:
        logger.warning("MCP tools file not found: %s", path)
    except json.JSONDecodeError as exc:
        logger.warning("Invalid JSON in MCP tools file %s: %s", path, exc)
    except Exception as exc:
        logger.warning("Error loading MCP tools from %s: %s", path, exc)
    return tools


def _load_tools_from_python(path: str) -> dict[str, MCPToolDef]:
    """Load user-defined MCP tools from a Python file.

    The file should define a variable ``MCP_TOOLS`` containing a
    ``dict[str, MCPToolDef]``.
    """
    tools: dict[str, MCPToolDef] = {}
    try:
        import importlib.util  # pylint: disable=import-outside-toplevel

        spec = importlib.util.spec_from_file_location("user_mcp_tools", path)
        if spec is None or spec.loader is None:
            logger.warning("Could not load Python module from %s", path)
            return tools

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        raw = getattr(module, "MCP_TOOLS", None)
        if raw is None:
            logger.warning("Python tools file %s does not define 'MCP_TOOLS'", path)
            return tools

        if isinstance(raw, dict):
            for name, obj in raw.items():
                if isinstance(obj, MCPToolDef):
                    tools[name] = obj
                elif isinstance(obj, dict):
                    parsed = _parse_tool_def_from_dict(obj)
                    if parsed is not None:
                        tools[parsed.name] = parsed
                else:
                    logger.warning("Skipping invalid tool entry '%s' in %s", name, path)
        else:
            logger.warning("MCP_TOOLS in %s is not a dict", path)
    except Exception as exc:
        logger.warning("Error loading MCP tools from Python file %s: %s", path, exc)
    return tools


def load_mcp_tools(tools_path: str | None = None) -> dict[str, MCPToolDef]:
    """Load MCP tool definitions.

    Always loads built-in tools.  If *tools_path* is provided, attempts to
    load additional user-defined tools from that file (supports ``.json``
    and ``.py`` extensions).  User-defined tools with the same name as a
    built-in tool will override it.

    Returns
    -------
    dict[str, MCPToolDef]
        Merged tool definitions keyed by tool name.
    """
    tools = dict(BUILTIN_MCP_TOOLS)  # shallow copy

    if tools_path is not None:
        if not os.path.isfile(tools_path):
            logger.warning("MCP tools path does not exist: %s", tools_path)
        else:
            ext = os.path.splitext(tools_path)[1].lower()
            if ext == ".json":
                user_tools = _load_tools_from_json(tools_path)
            elif ext == ".py":
                user_tools = _load_tools_from_python(tools_path)
            else:
                logger.warning(
                    "Unsupported MCP tools file extension '%s'; "
                    "expected .json or .py",
                    ext,
                )
                user_tools = {}

            # Merge, allowing user override
            for name, tool_def in user_tools.items():
                tools[name] = tool_def

    return tools


# ---------------------------------------------------------------------------
# Tool-call prediction
# ---------------------------------------------------------------------------

# Keyword-to-tool mapping for ``predict_tool_calls``.
_READ_KEYWORDS = {"read", "view", "show", "see", "open", "display", "look", "cat", "print"}
_EDIT_KEYWORDS = {"edit", "change", "update", "fix", "modify", "refactor", "rewrite"}
_CREATE_KEYWORDS = {"create", "new", "add", "generate", "write", "make", "build"}
_SEARCH_KEYWORDS = {"search", "find", "look for", "grep", "locate", "query"}
_EXEC_KEYWORDS = {"run", "test", "execute", "build", "compile", "deploy", "start"}


def predict_tool_calls(
    query: str,
    predicted_files: list[PredictedCall | Any],
    tools: dict[str, MCPToolDef],
) -> list[PredictedCall]:
    """Predict which tools the AI would call based on the query and files.

    Uses simple keyword heuristics:

    - ``read`` / ``view`` / ``show`` / ``see`` → ``read_file`` for top files
    - ``edit`` / ``change`` / ``update`` / ``fix`` / ``modify`` → ``read_file``
      + ``edit_file``
    - ``create`` / ``new`` / ``add`` → ``write_file``
    - ``search`` / ``find`` / ``look for`` → ``grep_search``
    - ``run`` / ``test`` / ``execute`` → ``execute_command``

    At least one ``think`` call is always included.

    Parameters
    ----------
    query : str
        The user prompt / query.
    predicted_files : list[PredictedCall | Any]
        Previously predicted files (typically ``PredictedFile`` instances
        from ``predict_read_calls``, but can be any object with
        ``tool_name`` and ``arguments``).
    tools : dict[str, MCPToolDef]
        Available MCP tool definitions (from ``load_mcp_tools``).

    Returns
    -------
    list[PredictedCall]
        Ordered list of predicted calls.
    """
    calls: list[PredictedCall] = []
    query_lower = query.lower()

    # Separate previously predicted read_file calls from other predictions
    read_calls: list[PredictedCall] = []
    other_calls: list[PredictedCall] = []
    for item in predicted_files:
        if isinstance(item, PredictedCall):
            if item.tool_name == "read_file":
                read_calls.append(item)
            else:
                other_calls.append(item)

    # --- Read intention ---
    if _has_any_keyword(query_lower, _READ_KEYWORDS):
        # Use the top read_file predictions that were passed in
        if read_calls:
            calls.extend(read_calls)
        # If no read calls were given, create fallback ones
        if not any(c.tool_name == "read_file" for c in calls):
            # We cannot create read_file calls without predicted files,
            # but we indicate by adding a single generic read_file call
            if "read_file" in tools:
                calls.append(
                    PredictedCall(
                        tool_name="read_file",
                        arguments={},
                        result_tokens=1024,
                    )
                )

    if _has_any_keyword(query_lower, _EDIT_KEYWORDS):
        # Add read calls for files to be edited if not already included
        if read_calls and not any(c.tool_name == "read_file" for c in calls):
            calls.extend(read_calls[:3])
        if "edit_file" in tools:
            calls.append(
                PredictedCall(
                    tool_name="edit_file",
                    arguments={},
                    result_tokens=1024,
                )
            )

    if _has_any_keyword(query_lower, _CREATE_KEYWORDS):
        if "write_file" in tools:
            calls.append(
                PredictedCall(
                    tool_name="write_file",
                    arguments={},
                    result_tokens=2048,
                )
            )

    if _has_any_keyword(query_lower, _SEARCH_KEYWORDS):
        if "grep_search" in tools:
            calls.append(
                PredictedCall(
                    tool_name="grep_search",
                    arguments={},
                    result_tokens=4096,
                )
            )

    if _has_any_keyword(query_lower, _EXEC_KEYWORDS):
        if "execute_command" in tools:
            calls.append(
                PredictedCall(
                    tool_name="execute_command",
                    arguments={},
                    result_tokens=2048,
                )
            )

    # — Always include at least one "think" call —
    if "think" in tools and not any(c.tool_name == "think" for c in calls):
        calls.insert(
            0,
            PredictedCall(
                tool_name="think",
                arguments={"thought": "reasoning step"},
                result_tokens=1024,
            ),
        )

    return calls


def _has_any_keyword(text: str, keywords: set[str]) -> bool:
    """Check if *text* contains any of the *keywords* as a word.

    Supports multi-word keywords (e.g. "look for").
    """
    for kw in keywords:
        if " " in kw:
            # Multi-word keyword – check as a phrase
            if kw in text:
                return True
        else:
            # Single word – check word boundary
            if re.search(rf"\b{re.escape(kw)}\b", text):
                return True
    return False
