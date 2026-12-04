# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under CC BY-NC 4.0. See the LICENSE file
# in the root directory of this source tree.

# pyre-strict
"""Stdlib-only request transport for the agent-facing training CLI."""

from __future__ import annotations

import json
import socket
from collections.abc import Mapping
from pathlib import Path
from typing import cast

SOCKET_MARKER = ".training_socket"
SOCKET_NAME = ".training.sock"
_REQUEST_TIMEOUT_SECONDS = 180.0


def request(
    socket_path: Path,
    command: str,
    config: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Send one scheduler command to the private per-run server."""
    payload: dict[str, object] = {"command": command}
    if config is not None:
        payload["config"] = dict(config)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(_REQUEST_TIMEOUT_SECONDS)
        client.connect(str(socket_path))
        with client.makefile("rwb") as stream:
            stream.write(json.dumps(payload).encode() + b"\n")
            stream.flush()
            response = stream.readline()
    if not response:
        raise RuntimeError("training server closed without a response")
    decoded = json.loads(response)
    if not isinstance(decoded, dict):
        raise RuntimeError("training server returned a non-object response")
    return cast(dict[str, object], decoded)
