# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Optimizer-neutral asynchronous scheduling under a training deadline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast, Protocol

from lenz_bench.jahs.training import TrainingRecord, TrainingStudy


@dataclass(frozen=True)
class ScheduledCandidate:
    """One optimizer proposal and the token used to report its outcome."""

    token: int
    config: dict[str, object]


class ScheduledOptimizer(Protocol):
    """Optimizer lifecycle needed by the virtual training scheduler."""

    def suggest(self, *, virtual_time_seconds: float) -> ScheduledCandidate: ...

    def complete(self, token: int, metrics: Mapping[str, float]) -> None: ...

    def abandon(self, token: int) -> None: ...


def _fill_workers(
    study: TrainingStudy,
    optimizer: ScheduledOptimizer,
    pending: dict[str, int],
) -> None:
    status = study.status()
    while (
        not cast(bool, status["deadline_reached"])
        and cast(int, status["workers_available"]) > 0
        and cast(int, status["launches_remaining"]) > 0
    ):
        candidate = optimizer.suggest(
            virtual_time_seconds=cast(float, status["virtual_time_seconds"])
        )
        launched = study.launch(candidate.config)
        pending[cast(str, launched["run_id"])] = candidate.token
        status = study.status()


def _consume_completions(
    response: dict[str, object],
    optimizer: ScheduledOptimizer,
    pending: dict[str, int],
    abandoned: set[str],
) -> None:
    completions = cast(list[dict[str, object]], response["completed"])
    for completion in completions:
        run_id = cast(str, completion["run_id"])
        token = pending.pop(run_id)
        if completion["status"] == "completed":
            metrics = cast(dict[str, float], completion["metrics"])
            optimizer.complete(token, metrics)
        elif run_id not in abandoned:
            optimizer.abandon(token)


def _abandon_late_runs(
    response: dict[str, object],
    optimizer: ScheduledOptimizer,
    pending: Mapping[str, int],
    abandoned: set[str],
) -> None:
    for run_id in cast(list[str], response["late_running_run_ids"]):
        if run_id in abandoned:
            continue
        optimizer.abandon(pending[run_id])
        abandoned.add(run_id)


def run_scheduled_optimization(
    study: TrainingStudy, optimizer: ScheduledOptimizer
) -> tuple[TrainingRecord, ...]:
    """Keep workers occupied, stop proposals at deadline, and drain late jobs."""
    pending: dict[str, int] = {}
    abandoned: set[str] = set()
    _fill_workers(study, optimizer, pending)
    while pending:
        response = study.wait()
        _consume_completions(response, optimizer, pending, abandoned)
        if cast(bool, response["deadline_reached"]):
            _abandon_late_runs(response, optimizer, pending, abandoned)
        else:
            _fill_workers(study, optimizer, pending)
    return study.history()
