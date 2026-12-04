# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""JSON response envelope for the CLI/MCP transports — a uniform success/error
shape so the agent never parses ad-hoc text."""

from __future__ import annotations

from typing import Any


def ok(command: str, result: Any) -> dict[str, Any]:
    """A success envelope: ``{"ok": True, "command", "result"}``."""
    return {"ok": True, "command": command, "result": result}


def error(
    command: str,
    message: str,
    *,
    error_code: str = "error",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """An agent-readable error with a stable code and optional factual details."""
    envelope: dict[str, Any] = {
        "ok": False,
        "command": command,
        "error": message,
        "error_code": error_code,
    }
    if details is not None:
        envelope["details"] = details
    return envelope
