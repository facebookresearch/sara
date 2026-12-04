# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under CC BY-NC 4.0. See the LICENSE file
# in the root directory of this source tree.

# pyre-strict
"""Stdlib-only transport shared by the oracle CLI and warm server."""

from __future__ import annotations

import json
import socket
from collections.abc import Mapping
from pathlib import Path
from typing import cast

SOCKET_MARKER = ".oracle_socket"
SOCKET_NAME = ".oracle.sock"
_REQUEST_TIMEOUT_SECONDS = 180.0


def request(socket_path: Path, config: Mapping[str, float]) -> dict[str, object]:
    """Evaluate one config through a running per-run oracle."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(_REQUEST_TIMEOUT_SECONDS)
        client.connect(str(socket_path))
        with client.makefile("rwb") as stream:
            stream.write(json.dumps({"config": dict(config)}).encode() + b"\n")
            stream.flush()
            response = stream.readline()
    if not response:
        raise RuntimeError("oracle closed the connection without a response")
    decoded = json.loads(response)
    if not isinstance(decoded, dict):
        raise RuntimeError("oracle returned a non-object response")
    result = cast(dict[str, object], decoded)
    if result.get("error") in ("evaluation failed", "invalid request"):
        raise RuntimeError("oracle evaluation failed")
    return result
