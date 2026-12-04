# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""A per-run oracle that retains one fitted benchmark problem."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import cast, Protocol

from lenz_bench.encoding import Encoding
from lenz_bench.oracle_budget import reserve
from lenz_bench.oracle_ledger import append_evaluation

_CONNECTION_TIMEOUT_SECONDS = 5.0
_MAX_REQUEST_BYTES = 64 * 1024
_SHUTDOWN_TIMEOUT_SECONDS = 6.0


class OracleProblem(Protocol):
    def evaluate(
        self,
        config: Mapping[str, float],
        encoding: Encoding,
        seed: int | None = None,
    ) -> dict[str, float]: ...


@dataclass
class _Session:
    problem: OracleProblem
    encoding: Encoding
    seed: int | None
    budget: int
    count_path: Path
    evaluation_log_path: Path

    def evaluate(self, config: Mapping[str, float]) -> dict[str, object]:
        evaluation_id = reserve(self.count_path, self.budget)
        if evaluation_id is None:
            return {"error": "budget exhausted"}
        try:
            result = dict(self.problem.evaluate(config, self.encoding, seed=self.seed))
        except Exception:
            append_evaluation(self.evaluation_log_path, evaluation_id, config, None)
            raise
        append_evaluation(self.evaluation_log_path, evaluation_id, config, result)
        return result


class _Server:
    def __init__(self, socket_path: Path, session: _Session) -> None:
        self._socket_path = socket_path
        self._session = session
        self._stopping = threading.Event()
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._thread = threading.Thread(
            target=self._run,
            name="lenz-oracle",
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
            if self._socket_path.exists():
                self._socket_path.unlink()
            raise

    def close(self) -> None:
        self._stopping.set()
        self._listener.close()
        self._thread.join(timeout=_SHUTDOWN_TIMEOUT_SECONDS)
        if self._socket_path.exists():
            self._socket_path.unlink()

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
        with connection.makefile("rwb") as stream:
            try:
                line = stream.readline(_MAX_REQUEST_BYTES + 1)
                if not line:
                    return
                try:
                    if len(line) > _MAX_REQUEST_BYTES or not line.endswith(b"\n"):
                        raise ValueError("request is too large or incomplete")
                    payload = json.loads(line)
                    if not isinstance(payload, dict) or not isinstance(
                        payload.get("config"), dict
                    ):
                        raise ValueError("request must contain a config object")
                    config = cast(dict[str, float], payload["config"])
                except Exception:
                    response = {"error": "invalid request"}
                else:
                    try:
                        response = self._session.evaluate(config)
                    except Exception:
                        response = {"error": "evaluation failed"}
                stream.write(json.dumps(response).encode() + b"\n")
                stream.flush()
            except OSError:
                return


@contextmanager
def serve(
    *,
    socket_path: Path,
    count_path: Path,
    evaluation_log_path: Path | None = None,
    problem: OracleProblem,
    encoding: Encoding,
    seed: int | None,
    budget: int,
) -> Iterator[None]:
    """Serve evaluations until the surrounding SARA run finishes."""
    server = _Server(
        socket_path,
        _Session(
            problem=problem,
            encoding=encoding,
            seed=seed,
            budget=budget,
            count_path=count_path,
            evaluation_log_path=(
                evaluation_log_path
                if evaluation_log_path is not None
                else count_path.with_suffix(".evaluations.jsonl")
            ),
        ),
    )
    server.start()
    try:
        yield
    finally:
        server.close()
