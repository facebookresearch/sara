# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""JAHS adapter for full epoch-200 training evaluations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

from lenz_bench.jahs.client import ALL_METRICS, JahsClient
from lenz_bench.jahs.config import official_config
from lenz_bench.jahs.training import TrainingResult

PUBLIC_METRICS: dict[str, str] = {
    "FLOPS": "flops_millions_per_example",
    "latency": "inference_latency_seconds",
    "runtime": "training_time_seconds",
    "size_MB": "model_size_mb",
    "test-acc": "test_accuracy",
    "train-acc": "training_accuracy",
    "valid-acc": "validation_accuracy",
}


class JahsMetricClient(Protocol):
    def evaluate(
        self, config: Mapping[str, object], epoch: int = 200
    ) -> dict[str, float]: ...

    def close(self) -> None: ...


class JahsTrainingEvaluator:
    """Translate the numeric search space and return the selected JAHS signals."""

    def __init__(
        self,
        *,
        task: str,
        client: JahsMetricClient | None = None,
        python_executable: str | None = None,
        data_dir: Path | None = None,
        metrics: Sequence[str] = ALL_METRICS,
    ) -> None:
        requested_metrics = tuple(metrics)
        if "runtime" not in requested_metrics:
            raise ValueError("full-training evaluators must request runtime")
        unknown = sorted(set(requested_metrics) - set(PUBLIC_METRICS))
        if unknown:
            raise ValueError(f"unknown JAHS metrics: {unknown}")
        self._metrics = requested_metrics
        self._client = client or JahsClient(
            task=task,
            metrics=requested_metrics,
            python_executable=python_executable,
            data_dir=data_dir,
        )

    def evaluate(self, config: Mapping[str, object], epoch: int) -> TrainingResult:
        raw = self._client.evaluate(official_config(config), epoch=epoch)
        metrics = {
            public_name: float(raw[official_name])
            for official_name, public_name in PUBLIC_METRICS.items()
            if official_name in self._metrics
        }
        return TrainingResult(
            duration_seconds=metrics["training_time_seconds"],
            metrics=metrics,
        )

    def close(self) -> None:
        self._client.close()
