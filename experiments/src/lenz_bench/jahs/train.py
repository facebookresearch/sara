# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Agent-facing JSON CLI for virtual full-training evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

from lenz_bench.jahs.training_protocol import request, SOCKET_MARKER


def run_command(
    command: str,
    config_json: str | None,
    working_directory: Path,
) -> dict[str, object]:
    """Parse one CLI command and forward it to the private training server."""
    marker = working_directory / SOCKET_MARKER
    if not marker.exists():
        return {"error": "training server is unavailable"}
    config: dict[str, object] | None = None
    if command in ("quote", "launch"):
        if config_json is None:
            return {"error": f"{command} requires a JSON config"}
        try:
            decoded = json.loads(config_json)
        except json.JSONDecodeError:
            return {"error": "config must be valid JSON"}
        if not isinstance(decoded, dict):
            return {"error": "config must be a JSON object"}
        config = cast(dict[str, object], decoded)
    socket_path = working_directory / marker.read_text().strip()
    return request(socket_path, command, config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("describe", "quote", "launch", "status", "wait"),
    )
    parser.add_argument("config", nargs="?")
    args = parser.parse_args()
    result = run_command(args.command, args.config, Path.cwd())
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
