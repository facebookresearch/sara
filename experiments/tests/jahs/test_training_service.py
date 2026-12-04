# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Tests for the agent-facing training socket and CLI dispatch."""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import unittest
from collections.abc import Mapping
from pathlib import Path

from lenz_bench.jahs.train import run_command
from lenz_bench.jahs.training import (
    CostVisibility,
    TrainingResult,
    TrainingSpec,
    TrainingStudy,
)
from lenz_bench.jahs.training_protocol import request, SOCKET_MARKER, SOCKET_NAME
from lenz_bench.jahs.training_server import serve_training


class _Evaluator:
    def evaluate(self, config: Mapping[str, object], epoch: int) -> TrainingResult:
        value = float(config["x"])
        return TrainingResult(
            duration_seconds=5.0,
            metrics={
                "training_time_seconds": 5.0,
                "validation_accuracy": 70.0 + value,
            },
        )

    def close(self) -> None:
        pass


class _BlockingEvaluator(_Evaluator):
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def evaluate(self, config: Mapping[str, object], epoch: int) -> TrainingResult:
        self.started.set()
        if not self.release.wait(timeout=5.0):
            raise RuntimeError("test evaluator was not released")
        return super().evaluate(config, epoch)


class TrainingServiceTest(unittest.TestCase):
    def test_socket_exposes_only_public_study_commands(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            socket_path = Path(directory) / SOCKET_NAME
            study = TrainingStudy(
                _Evaluator(),
                TrainingSpec(
                    workers=1,
                    deadline_seconds=20.0,
                    max_launches=2,
                    cost_visibility=CostVisibility.HIDDEN,
                ),
            )
            with serve_training(socket_path=socket_path, study=study):
                described = request(socket_path, "describe")
                launched = request(socket_path, "launch", {"x": 2})
                completed = request(socket_path, "wait")
                status = request(socket_path, "status")
                quote = request(socket_path, "quote", {"x": 2})
                forbidden = request(socket_path, "history")

        self.assertEqual("hidden", described["cost_visibility"])
        self.assertEqual("run_0000", launched["run_id"])
        self.assertNotIn("metrics", launched)
        self.assertEqual(
            72.0,
            completed["completed"][0]["metrics"]["validation_accuracy"],
        )
        self.assertEqual(15.0, completed["time_remaining_seconds"])
        self.assertEqual({"error": "invalid command"}, forbidden)
        self.assertIn("error", quote)
        for response in (described, launched, completed, status, quote):
            for hidden_metric in (
                "training_accuracy",
                "inference_latency_seconds",
                "flops_millions_per_example",
                "model_size_mb",
                "test_accuracy",
            ):
                self.assertNotIn(hidden_metric, json.dumps(response))

    def test_cli_reads_relative_socket_marker_and_returns_errors_as_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            socket_path = root / SOCKET_NAME
            (root / SOCKET_MARKER).write_text(SOCKET_NAME)
            study = TrainingStudy(
                _Evaluator(),
                TrainingSpec(
                    workers=1,
                    deadline_seconds=20.0,
                    max_launches=2,
                    cost_visibility=CostVisibility.HIDDEN,
                ),
            )
            with serve_training(socket_path=socket_path, study=study):
                launched = run_command("launch", '{"x": 3}', root)
                busy = run_command("launch", '{"x": 4}', root)

        self.assertEqual("run_0000", launched["run_id"])
        self.assertIn("workers are busy", busy["error"])

    def test_invalid_config_does_not_kill_server(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            socket_path = Path(directory) / SOCKET_NAME
            study = TrainingStudy(
                _Evaluator(),
                TrainingSpec(
                    workers=1,
                    deadline_seconds=20.0,
                    max_launches=1,
                    cost_visibility=CostVisibility.HIDDEN,
                ),
            )
            with serve_training(socket_path=socket_path, study=study):
                invalid = request(socket_path, "launch", {"wrong": 1})
                status = request(socket_path, "status")

        self.assertIn("error", invalid)
        self.assertEqual(0, status["launches"])

    def test_client_disconnect_while_responding_does_not_kill_server(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            socket_path = Path(directory) / SOCKET_NAME
            evaluator = _BlockingEvaluator()
            study = TrainingStudy(
                evaluator,
                TrainingSpec(
                    workers=1,
                    deadline_seconds=20.0,
                    max_launches=1,
                    cost_visibility=CostVisibility.HIDDEN,
                ),
            )
            with serve_training(socket_path=socket_path, study=study):
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.connect(str(socket_path))
                    client.sendall(b'{"command":"launch","config":{"x":1}}\n')
                    self.assertTrue(evaluator.started.wait(timeout=5.0))
                    client.shutdown(socket.SHUT_RDWR)
                evaluator.release.set()

                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.settimeout(2.0)
                    client.connect(str(socket_path))
                    client.sendall(b'{"command":"status"}\n')
                    with client.makefile("rb") as stream:
                        response = stream.readline()

        self.assertEqual(1, json.loads(response)["launches"])
