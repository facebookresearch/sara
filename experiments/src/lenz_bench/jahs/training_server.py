# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Private socket server owning one virtual-time training study."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from lenz_bench.jahs.training import TrainingStudy, TrainingStudyError

_CONNECTION_TIMEOUT_SECONDS = 180.0
_MAX_REQUEST_BYTES = 64 * 1024
_SHUTDOWN_TIMEOUT_SECONDS = 6.0


class _Session:
    def __init__(self, study: TrainingStudy) -> None:
        self._study = study

    def dispatch(
        self, command: str, config: Mapping[str, object] | None
    ) -> dict[str, object]:
        if command == "describe":
            return self._study.describe()
        if command == "status":
            return self._study.status()
        if command == "wait":
            return self._study.wait()
        if command not in ("quote", "launch"):
            return {"error": "invalid command"}
        if config is None:
            return {"error": f"{command} requires a config object"}
        try:
            if command == "quote":
                return self._study.quote(config)
            return self._study.launch(config)
        except (
            KeyError,
            OverflowError,
            TrainingStudyError,
            TypeError,
            ValueError,
        ) as error:
            return {"error": str(error)}
        except RuntimeError:
            return {"error": "training evaluation failed"}


class _Server:
    def __init__(self, socket_path: Path, session: _Session) -> None:
        self._socket_path = socket_path
        self._session = session
        self._stopping = threading.Event()
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._thread = threading.Thread(
            target=self._run,
            name="lenz-training",
            daemon=True,
        )

    def start(self) -> None:
        try:
            if self._socket_path.exists():
                self._socket_path.unlink()
            self._listener.bind(str(self._socket_path))
            self._listener.listen()
            self._listener.settimeout(0.1)
            self._thread.start()
        except BaseException:
            self._listener.close()
            self._socket_path.unlink(missing_ok=True)
            raise

    def close(self) -> None:
        self._stopping.set()
        self._listener.close()
        self._thread.join(timeout=_SHUTDOWN_TIMEOUT_SECONDS)
        self._socket_path.unlink(missing_ok=True)

    def _run(self) -> None:
        while not self._stopping.is_set():
            try:
                connection, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                if self._stopping.is_set():
                    return
                raise
            with connection:
                connection.settimeout(_CONNECTION_TIMEOUT_SECONDS)
                self._handle(connection)

    def _handle(self, connection: socket.socket) -> None:
        try:
            with connection.makefile("rwb") as stream:
                line = stream.readline(_MAX_REQUEST_BYTES + 1)
                response = self._decode_and_dispatch(line)
                stream.write(json.dumps(response).encode() + b"\n")
                stream.flush()
        except OSError:
            return

    def _decode_and_dispatch(self, line: bytes) -> dict[str, object]:
        if not line or len(line) > _MAX_REQUEST_BYTES or not line.endswith(b"\n"):
            return {"error": "invalid request"}
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            return {"error": "invalid request"}
        if not isinstance(payload, dict) or not isinstance(payload.get("command"), str):
            return {"error": "invalid request"}
        raw_config = payload.get("config")
        if raw_config is not None and not isinstance(raw_config, dict):
            return {"error": "invalid request"}
        config = cast(dict[str, object] | None, raw_config)
        return self._session.dispatch(payload["command"], config)


@contextmanager
def serve_training(*, socket_path: Path, study: TrainingStudy) -> Iterator[None]:
    """Serve public training commands until the surrounding run finishes."""
    server = _Server(socket_path, _Session(study))
    server.start()
    try:
        yield
    finally:
        server.close()
