# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Persistent client for the external JAHS-Bench-201 Python environment."""

from __future__ import annotations

import atexit
import json
import os
import select
import subprocess
import threading
from collections.abc import Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Any

from lenz_bench.paths import bench_root

_PROTOCOL_VERSION = 2
# Defaults live under $LENZ_BENCH_ROOT; override with LENZ_JAHS_PYTHON/LENZ_JAHS_DATA.
_DEFAULT_PYTHON = "jahs_bench_201/venv/bin/python"
_DEFAULT_DATA_DIR = "jahs_bench_201/data"

ALL_METRICS: tuple[str, ...] = (
    "FLOPS",
    "latency",
    "runtime",
    "size_MB",
    "test-acc",
    "train-acc",
    "valid-acc",
)


class JahsWorkerError(RuntimeError):
    """The external JAHS worker failed to start or evaluate a configuration."""


class _TransportError(RuntimeError):
    pass


class JahsClient:
    """Lazily start one task-specific JAHS worker and reuse it for all queries."""

    def __init__(
        self,
        *,
        task: str,
        metrics: Sequence[str] = ("valid-acc",),
        python_executable: str | None = None,
        data_dir: Path | None = None,
        worker_source: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        requested_metrics = tuple(metrics)
        if not requested_metrics:
            raise ValueError("at least one JAHS metric is required")
        unknown = sorted(set(requested_metrics) - set(ALL_METRICS))
        if unknown:
            raise ValueError(f"unknown JAHS metrics: {unknown}")
        self.task = task
        self.metrics = requested_metrics
        self.python_executable = os.path.expanduser(
            python_executable
            or os.environ.get("LENZ_JAHS_PYTHON", str(bench_root() / _DEFAULT_PYTHON))
        )
        configured_data = data_dir or Path(
            os.environ.get("LENZ_JAHS_DATA", str(bench_root() / _DEFAULT_DATA_DIR))
        )
        self.data_dir = configured_data.expanduser()
        self.worker_source = worker_source
        self.timeout_seconds = timeout_seconds
        self._process: subprocess.Popen[str] | None = None
        self._next_request_id = 0
        self._lock = threading.Lock()
        atexit.register(self.close)

    @property
    def worker_pid(self) -> int | None:
        """Return the live worker PID, primarily for diagnostics."""
        process = self._process
        return None if process is None or process.poll() is not None else process.pid

    def evaluate(
        self, config: Mapping[str, object], epoch: int = 200
    ) -> dict[str, float]:
        """Predict selected metrics, retrying once after a transport failure."""
        if epoch <= 0 or epoch > 200:
            raise ValueError(f"epoch must be in [1, 200], got {epoch}")
        with self._lock:
            last_error: _TransportError | None = None
            for _ in range(2):
                try:
                    return self._evaluate_once(config, epoch)
                except _TransportError as error:
                    last_error = error
                    self._stop_process()
            raise JahsWorkerError(
                f"JAHS worker transport failed for {self.task}: {last_error}"
            ) from last_error

    def close(self) -> None:
        """Stop the worker if it was started; repeated calls are harmless."""
        with self._lock:
            self._stop_process()

    def _evaluate_once(
        self, config: Mapping[str, object], epoch: int
    ) -> dict[str, float]:
        process = self._get_process()
        request_id = self._next_request_id
        self._next_request_id += 1
        self._send(
            process,
            {"id": request_id, "config": dict(config), "epoch": epoch},
        )
        response = self._read_message(process)
        if response.get("id") != request_id:
            raise _TransportError(
                f"expected response {request_id}, got {response.get('id')}"
            )
        error = response.get("error")
        if error is not None:
            raise JahsWorkerError(f"JAHS evaluation failed for {self.task}: {error}")
        raw_metrics = response.get("metrics")
        if not isinstance(raw_metrics, dict):
            raise _TransportError(f"worker returned invalid metrics: {raw_metrics!r}")
        values: dict[str, float] = {}
        for metric in self.metrics:
            value = raw_metrics.get(metric)
            if not isinstance(value, (int, float)):
                raise _TransportError(
                    f"worker returned non-numeric {metric!r}: {value!r}"
                )
            values[metric] = float(value)
        return values

    def _get_process(self) -> subprocess.Popen[str]:
        process = self._process
        if process is not None and process.poll() is None:
            return process
        source = (
            self.worker_source
            or resources.files("lenz_bench.jahs")
            .joinpath("worker_main.txt")
            .read_text()
        )
        environment = os.environ.copy()
        environment.pop("PYTHONHOME", None)
        environment.pop("PYTHONPATH", None)
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            environment.setdefault(name, "1")
        try:
            process = subprocess.Popen(
                [
                    self.python_executable,
                    "-c",
                    source,
                    "--task",
                    self.task,
                    "--data-dir",
                    str(self.data_dir),
                    "--metrics",
                    json.dumps(self.metrics),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=environment,
            )
        except OSError as error:
            raise _TransportError(
                f"could not start {self.python_executable!r}: {error}"
            ) from error
        self._process = process
        ready = self._read_message(process)
        if (
            ready.get("protocol") != _PROTOCOL_VERSION
            or ready.get("ready") is not True
            or ready.get("task") != self.task
            or ready.get("metrics") != list(self.metrics)
        ):
            error = ready.get("error", ready)
            raise _TransportError(f"worker did not become ready: {error}")
        return process

    def _send(self, process: subprocess.Popen[str], payload: Mapping[str, Any]) -> None:
        stdin = process.stdin
        if stdin is None:
            raise _TransportError("worker stdin is unavailable")
        try:
            stdin.write(json.dumps(payload) + "\n")
            stdin.flush()
        except OSError as error:
            raise _TransportError(f"could not write to worker: {error}") from error

    def _read_message(self, process: subprocess.Popen[str]) -> dict[str, Any]:
        stdout = process.stdout
        if stdout is None:
            raise _TransportError("worker stdout is unavailable")
        ready, _, _ = select.select([stdout], [], [], self.timeout_seconds)
        if not ready:
            raise _TransportError(
                f"worker timed out after {self.timeout_seconds:g} seconds"
            )
        line = stdout.readline()
        if not line:
            return_code = process.poll()
            detail = "" if return_code is None else f" (exit code {return_code})"
            raise _TransportError(f"worker exited without a response{detail}")
        try:
            message = json.loads(line)
        except json.JSONDecodeError as error:
            raise _TransportError(f"worker returned invalid JSON: {line!r}") from error
        if not isinstance(message, dict):
            raise _TransportError(f"worker returned a non-object message: {message!r}")
        return message

    def _stop_process(self) -> None:
        process = self._process
        self._process = None
        if process is None:
            return
        if process.poll() is None:
            try:
                self._send(process, {"command": "shutdown"})
                process.wait(timeout=2.0)
            except (subprocess.TimeoutExpired, _TransportError):
                process.terminate()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2.0)
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()
