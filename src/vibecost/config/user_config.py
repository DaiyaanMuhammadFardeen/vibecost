"""User-level configuration persisted via ``platformdirs``."""

from __future__ import annotations

import json
import os
from typing import Any

from platformdirs import user_config_dir

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

CONFIG_DIR = user_config_dir("vibecost", ensure_exists=True)
"""Platform-appropriate user config directory (``~/.config/vibecost`` on Linux)."""

CONFIG_FILE = os.path.join(CONFIG_DIR, "config.json")
"""Path to the user configuration JSON file."""

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: dict[str, Any] = {
    "default_model": "gpt-4o",
    "default_loops": 1,
    "default_output_estimate": 2000,
    "default_thinking": "standard",
    "max_kb": 512,
    "max_files": 0,
    "ignore_patterns": [],
    "providers": [],
    "cost_limit": 0,
    "system_prompt_path": "",
    "mcp_tools_path": "",
}

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_user_config() -> dict[str, Any]:
    """Load the user configuration, merged with defaults.

    If the config file does **not** exist the defaults are returned.
    Values from the file take precedence over ``DEFAULT_CONFIG``.
    """
    config: dict[str, Any] = dict(DEFAULT_CONFIG)  # shallow copy

    if os.path.isfile(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as fh:
                user: dict[str, Any] = json.load(fh)
            config.update(user)
        except (json.JSONDecodeError, OSError):
            pass  # silently fall back to defaults on corrupt / unreadable file

    return config


def save_user_config(config: dict[str, Any]) -> None:
    """Persist *config* as JSON to the user config file."""
    with open(CONFIG_FILE, "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)
