# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Virtual-time scheduling for full training evaluations.

The scheduler is the authority for worker capacity, simulated wall-clock time,
cost disclosure, and completed results. Evaluations are sealed when launched;
only ``wait`` can reveal their metrics to the optimizer.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol


class CostVisibility(str, Enum):
    """Whether predicted training cost is available before launch."""

    KNOWN = "known"
    HIDDEN = "hidden"
    SURROGATE = "surrogate"


class TrainingStudyError(RuntimeError):
    """A command is invalid for the current study state."""


@dataclass(frozen=True)
class TrainingSpec:
    """Resources and disclosure policy for one virtual training study."""

    workers: int
    deadline_seconds: float
    max_launches: int
    target_epoch: int = 200
    cost_visibility: CostVisibility = CostVisibility.HIDDEN

    def __post_init__(self) -> None:
        if self.workers <= 0:
            raise ValueError("workers must be positive")
        if not math.isfinite(self.deadline_seconds) or self.deadline_seconds <= 0:
            raise ValueError("deadline_seconds must be finite and positive")
        if self.max_launches <= 0:
            raise ValueError("max_launches must be positive")
        if self.target_epoch <= 0:
            raise ValueError("target_epoch must be positive")


@dataclass(frozen=True)
class TrainingResult:
    """One sealed evaluator prediction and its simulated duration."""

    duration_seconds: float
    metrics: dict[str, float]


class TrainingEvaluator(Protocol):
    """Produces a full-training result for one configuration."""

    def evaluate(self, config: Mapping[str, object], epoch: int) -> TrainingResult: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class TrainingRecord:
    """Authoritative private record of one launched training run."""

    run_id: str
    config: dict[str, object]
    worker_id: int
    started_at_seconds: float
    scheduled_completion_at_seconds: float
    training_time_seconds: float
    status: str
    completed_at_seconds: float | None
    metrics: dict[str, float]


@dataclass
class _Run:
    run_id: str
    config: dict[str, object]
    worker_id: int
    started_at_seconds: float
    scheduled_completion_at_seconds: float
    result: TrainingResult
    status: str = "running"
    completed_at_seconds: float | None = None


@dataclass
class TrainingStudy:
    """Schedule full evaluations on virtual workers without real sleeping."""

    evaluator: TrainingEvaluator
    spec: TrainingSpec
    ledger_path: Path | None = None
    _virtual_time_seconds: float = field(default=0.0, init=False)
    _runs: list[_Run] = field(default_factory=list, init=False)
    _quote_cache: dict[str, TrainingResult] = field(default_factory=dict, init=False)
    _real_start_seconds: float = field(default_factory=time.monotonic, init=False)
    _events: list[dict[str, object]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._append_event(
            {
                "event": "study_start",
                "workers": self.spec.workers,
                "deadline_seconds": self.spec.deadline_seconds,
                "max_launches": self.spec.max_launches,
                "target_epoch": self.spec.target_epoch,
                "cost_visibility": self.spec.cost_visibility.value,
            }
        )

    def describe(self) -> dict[str, object]:
        """Return the public resource contract and current virtual clock."""
        return {
            "workers": self.spec.workers,
            "deadline_seconds": self.spec.deadline_seconds,
            "max_launches": self.spec.max_launches,
            "target_epoch": self.spec.target_epoch,
            "cost_visibility": self.spec.cost_visibility.value,
            "runtime_quote_available": self.spec.cost_visibility
            is CostVisibility.KNOWN,
            "virtual_time_seconds": self._virtual_time_seconds,
        }

    def quote(self, config: Mapping[str, object]) -> dict[str, float]:
        """Return the predicted full-training cost when the arm permits it."""
        if self.spec.cost_visibility is not CostVisibility.KNOWN:
            raise TrainingStudyError("runtime quotes are not available in this study")
        result = self._evaluate(config)
        return {"predicted_training_time_seconds": result.duration_seconds}

    def launch(self, config: Mapping[str, object]) -> dict[str, object]:
        """Seal one result and occupy the lowest-numbered free worker."""
        if self._virtual_time_seconds >= self.spec.deadline_seconds:
            raise TrainingStudyError("the training deadline has been reached")
        if len(self._runs) >= self.spec.max_launches:
            raise TrainingStudyError("the training launch budget is exhausted")
        worker_id = self._free_worker()
        if worker_id is None:
            raise TrainingStudyError("all training workers are busy; call wait")

        copied = dict(config)
        result = self._evaluate(copied)
        run = _Run(
            run_id=f"run_{len(self._runs):04d}",
            config=copied,
            worker_id=worker_id,
            started_at_seconds=self._virtual_time_seconds,
            scheduled_completion_at_seconds=(
                self._virtual_time_seconds + result.duration_seconds
            ),
            result=result,
        )
        self._append_event(
            {
                "event": "launch",
                "run_id": run.run_id,
                "worker_id": worker_id,
                "config": copied,
                "started_at_seconds": run.started_at_seconds,
                "scheduled_completion_at_seconds": (
                    run.scheduled_completion_at_seconds
                ),
                "sealed_training_time_seconds": result.duration_seconds,
                "sealed_metrics": result.metrics,
            }
        )
        self._runs.append(run)
        public: dict[str, object] = {
            "run_id": run.run_id,
            "worker_id": worker_id,
            "status": "running",
            "started_at_seconds": run.started_at_seconds,
        }
        if self.spec.cost_visibility is CostVisibility.KNOWN:
            public.update(
                {
                    "predicted_training_time_seconds": result.duration_seconds,
                    "estimated_completion_time_seconds": (
                        run.scheduled_completion_at_seconds
                    ),
                }
            )
        return public

    def status(self) -> dict[str, object]:
        """Inspect current capacity without advancing virtual time."""
        running = [self._public_running(run) for run in self._running()]
        return {
            "virtual_time_seconds": self._virtual_time_seconds,
            "deadline_seconds": self.spec.deadline_seconds,
            "launches": len(self._runs),
            "launches_remaining": self.spec.max_launches - len(self._runs),
            "workers": self.spec.workers,
            "workers_available": self.spec.workers - len(running),
            "running": running,
            "completed_run_ids": [
                run.run_id for run in self._runs if run.status == "completed"
            ],
            "completed": [
                self._public_completion(run)
                for run in self._runs
                if run.status in ("completed", "late")
            ],
            "expired_run_ids": [
                run.run_id for run in self._runs if run.status == "expired"
            ],
            "late_run_ids": [run.run_id for run in self._runs if run.status == "late"],
            "deadline_reached": (
                self._virtual_time_seconds >= self.spec.deadline_seconds
            ),
        }

    def wait(self) -> dict[str, object]:
        """Jump to the next completion or the deadline and reveal completions."""
        running = self._running()
        if not running:
            return self._wait_response([])

        next_completion = min(run.scheduled_completion_at_seconds for run in running)
        if self._virtual_time_seconds < self.spec.deadline_seconds:
            self._virtual_time_seconds = min(
                next_completion,
                self.spec.deadline_seconds,
            )
        else:
            self._virtual_time_seconds = next_completion
        completed = self._complete_ready_runs()
        return self._wait_response(completed)

    def history(self) -> tuple[TrainingRecord, ...]:
        """Return private authoritative records, including expired sealed results."""
        return tuple(
            TrainingRecord(
                run_id=run.run_id,
                config=dict(run.config),
                worker_id=run.worker_id,
                started_at_seconds=run.started_at_seconds,
                scheduled_completion_at_seconds=(run.scheduled_completion_at_seconds),
                training_time_seconds=run.result.duration_seconds,
                status=run.status,
                completed_at_seconds=run.completed_at_seconds,
                metrics=dict(run.result.metrics),
            )
            for run in self._runs
        )

    def close(self) -> None:
        """Release the shared evaluator process."""
        self.evaluator.close()

    def write_ledger(self, path: Path | None = None) -> Path:
        """Persist sealed events after the agent can no longer access the study."""
        destination = path or self.ledger_path
        if destination is None:
            raise ValueError("no ledger destination was configured")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            "".join(json.dumps(event, sort_keys=True) + "\n" for event in self._events)
        )
        return destination

    def _evaluate(self, config: Mapping[str, object]) -> TrainingResult:
        key = json.dumps(dict(config), sort_keys=True, separators=(",", ":"))
        cached = self._quote_cache.get(key)
        if cached is not None:
            return cached
        raw_result = self.evaluator.evaluate(config, self.spec.target_epoch)
        result = TrainingResult(
            duration_seconds=float(raw_result.duration_seconds),
            metrics={name: float(value) for name, value in raw_result.metrics.items()},
        )
        self._validate_result(result)
        self._quote_cache[key] = result
        return result

    def _validate_result(self, result: TrainingResult) -> None:
        duration = result.duration_seconds
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("training duration must be finite and positive")
        if not result.metrics:
            raise ValueError("training evaluation returned no metrics")
        for name, value in result.metrics.items():
            if not math.isfinite(value):
                raise ValueError(f"training metric {name!r} must be finite")
        reported_duration = result.metrics.get("training_time_seconds")
        if reported_duration is not None and reported_duration != duration:
            raise ValueError(
                "training_time_seconds must equal the scheduled training duration"
            )

    def _running(self) -> list[_Run]:
        return [run for run in self._runs if run.status == "running"]

    def _free_worker(self) -> int | None:
        occupied = {run.worker_id for run in self._running()}
        return next(
            (worker for worker in range(self.spec.workers) if worker not in occupied),
            None,
        )

    def _public_running(self, run: _Run) -> dict[str, object]:
        public: dict[str, object] = {
            "run_id": run.run_id,
            "worker_id": run.worker_id,
            "status": run.status,
            "started_at_seconds": run.started_at_seconds,
        }
        if self.spec.cost_visibility is CostVisibility.KNOWN:
            public.update(
                {
                    "predicted_training_time_seconds": run.result.duration_seconds,
                    "estimated_completion_time_seconds": (
                        run.scheduled_completion_at_seconds
                    ),
                }
            )
        return public

    def _complete_ready_runs(self) -> list[_Run]:
        completed = sorted(
            (
                run
                for run in self._running()
                if run.scheduled_completion_at_seconds <= self._virtual_time_seconds
            ),
            key=lambda run: (run.worker_id, run.run_id),
        )
        statuses = {
            run.run_id: (
                "completed"
                if run.scheduled_completion_at_seconds <= self.spec.deadline_seconds
                else "late"
            )
            for run in completed
        }
        events = [
            {
                "event": "complete",
                "status": statuses[run.run_id],
                "run_id": run.run_id,
                "worker_id": run.worker_id,
                "config": run.config,
                "started_at_seconds": run.started_at_seconds,
                "completed_at_seconds": run.scheduled_completion_at_seconds,
                "training_time_seconds": run.result.duration_seconds,
                "metrics": run.result.metrics,
            }
            for run in completed
        ]
        self._append_events(events)
        for run in completed:
            run.status = statuses[run.run_id]
            run.completed_at_seconds = run.scheduled_completion_at_seconds
        return completed

    def _wait_response(self, completed: list[_Run]) -> dict[str, object]:
        return {
            "virtual_time_seconds": self._virtual_time_seconds,
            "time_remaining_seconds": max(
                0.0,
                self.spec.deadline_seconds - self._virtual_time_seconds,
            ),
            "deadline_reached": (
                self._virtual_time_seconds >= self.spec.deadline_seconds
            ),
            "completed": [self._public_completion(run) for run in completed],
            "late_running_run_ids": [
                run.run_id
                for run in self._running()
                if self._virtual_time_seconds >= self.spec.deadline_seconds
            ],
            "workers_available": self.spec.workers - len(self._running()),
            "launches_remaining": self.spec.max_launches - len(self._runs),
        }

    def _public_completion(self, run: _Run) -> dict[str, object]:
        return {
            "run_id": run.run_id,
            "worker_id": run.worker_id,
            "status": run.status,
            "config": dict(run.config),
            "started_at_seconds": run.started_at_seconds,
            "completed_at_seconds": run.completed_at_seconds,
            "training_time_seconds": run.result.duration_seconds,
            "metrics": dict(run.result.metrics),
        }

    def _append_event(self, event: Mapping[str, object]) -> None:
        self._append_events([event])

    def _append_events(self, events: list[Mapping[str, object]]) -> None:
        for event in events:
            self._events.append(
                {
                    **event,
                    "real_elapsed_seconds": time.monotonic() - self._real_start_seconds,
                }
            )
