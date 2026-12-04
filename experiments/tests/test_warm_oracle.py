# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Tests for the persistent oracle used during one SARA run."""

from __future__ import annotations

import json
import socket
import tempfile
import unittest
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from lenz_bench import oracle
from lenz_bench.encoding import Encoding
from lenz_bench.oracle_protocol import request, SOCKET_MARKER, SOCKET_NAME
from lenz_bench.warm_oracle import serve


class _RecordingProblem:
    def __init__(self) -> None:
        self.calls: list[tuple[dict[str, float], Encoding, int | None]] = []

    def evaluate(
        self,
        config: Mapping[str, float],
        encoding: Encoding,
        seed: int | None = None,
    ) -> dict[str, float]:
        copied = dict(config)
        self.calls.append((copied, encoding, seed))
        return {"y": copied["x"] * 2.0}


class WarmOracleTest(unittest.TestCase):
    def test_reuses_problem_and_enforces_budget(self) -> None:
        problem = _RecordingProblem()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            socket_path = root / "oracle.sock"
            count_path = root / "token.count"
            evaluation_log_path = root / "token.evaluations.jsonl"

            with serve(
                socket_path=socket_path,
                count_path=count_path,
                evaluation_log_path=evaluation_log_path,
                problem=problem,
                encoding=Encoding.UNIT,
                seed=7,
                budget=2,
            ):
                self.assertEqual(request(socket_path, {"x": 1.5}), {"y": 3.0})
                self.assertEqual(request(socket_path, {"x": 2.0}), {"y": 4.0})
                self.assertEqual(
                    request(socket_path, {"x": 3.0}),
                    {"error": "budget exhausted"},
                )

            self.assertEqual(
                problem.calls,
                [
                    ({"x": 1.5}, Encoding.UNIT, 7),
                    ({"x": 2.0}, Encoding.UNIT, 7),
                ],
            )
            self.assertEqual(count_path.read_text(), "2")
            self.assertEqual(
                [
                    json.loads(line)
                    for line in evaluation_log_path.read_text().splitlines()
                ],
                [
                    {
                        "i": 0,
                        "status": "ok",
                        "config": {"x": 1.5},
                        "result": {"y": 3.0},
                    },
                    {
                        "i": 1,
                        "status": "ok",
                        "config": {"x": 2.0},
                        "result": {"y": 4.0},
                    },
                ],
            )
            self.assertFalse(socket_path.exists())

    def test_restores_budget_after_restart(self) -> None:
        problem = _RecordingProblem()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            socket_path = root / "oracle.sock"
            count_path = root / "token.count"
            count_path.write_text("1")

            with serve(
                socket_path=socket_path,
                count_path=count_path,
                problem=problem,
                encoding=Encoding.NATIVE,
                seed=None,
                budget=1,
            ):
                self.assertEqual(
                    request(socket_path, {"x": 1.0}),
                    {"error": "budget exhausted"},
                )

            self.assertEqual(problem.calls, [])

    def test_parallel_requests_share_one_budget(self) -> None:
        problem = _RecordingProblem()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            socket_path = root / "oracle.sock"
            count_path = root / "token.count"

            with serve(
                socket_path=socket_path,
                count_path=count_path,
                problem=problem,
                encoding=Encoding.UNIT,
                seed=None,
                budget=2,
            ):
                with ThreadPoolExecutor(max_workers=4) as pool:
                    results = list(
                        pool.map(
                            lambda value: request(socket_path, {"x": value}),
                            [1.0, 2.0, 3.0, 4.0],
                        )
                    )

            self.assertEqual(
                sum(result == {"error": "budget exhausted"} for result in results),
                2,
            )
            self.assertEqual(len(problem.calls), 2)
            self.assertEqual(count_path.read_text(), "2")

    def test_invalid_request_is_generic_and_does_not_consume_budget(self) -> None:
        problem = _RecordingProblem()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            socket_path = root / "oracle.sock"
            count_path = root / "token.count"

            with serve(
                socket_path=socket_path,
                count_path=count_path,
                problem=problem,
                encoding=Encoding.UNIT,
                seed=None,
                budget=1,
            ):
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.connect(str(socket_path))
                    with client.makefile("rwb") as stream:
                        stream.write(b"not-json\n")
                        stream.flush()
                        invalid = json.loads(stream.readline())
                valid = request(socket_path, {"x": 2.0})

            self.assertEqual(invalid, {"error": "invalid request"})
            self.assertEqual(valid, {"y": 4.0})
            self.assertEqual(len(problem.calls), 1)
            self.assertEqual(count_path.read_text(), "1")

    def test_oracle_dispatch_uses_relative_sandbox_socket(self) -> None:
        problem = _RecordingProblem()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            socket_path = root / SOCKET_NAME
            (root / ".token").write_text("opaque-token")
            (root / SOCKET_MARKER).write_text(SOCKET_NAME)

            with serve(
                socket_path=socket_path,
                count_path=root / "token.count",
                problem=problem,
                encoding=Encoding.UNIT,
                seed=3,
                budget=1,
            ):
                result = oracle.evaluate_config(
                    {"x": 2.5},
                    token_argument="opaque-token",
                    working_directory=root,
                )

            self.assertEqual(result, {"y": 5.0})
            self.assertEqual(problem.calls, [({"x": 2.5}, Encoding.UNIT, 3)])

    def test_different_explicit_token_uses_cold_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".token").write_text("sandbox-token")
            (root / SOCKET_MARKER).write_text(SOCKET_NAME)
            with patch.object(
                oracle,
                "_evaluate",
                return_value={"y": 9.0},
            ) as cold:
                result = oracle.evaluate_config(
                    {"x": 1.0},
                    token_argument="other-token",
                    working_directory=root,
                )

        self.assertEqual(result, {"y": 9.0})
        cold.assert_called_once_with("other-token", {"x": 1.0})


if __name__ == "__main__":
    unittest.main()
