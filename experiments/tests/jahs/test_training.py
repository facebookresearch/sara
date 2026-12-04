# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Behavioral tests for the virtual-time full-training scheduler."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path

from lenz_bench.jahs.deadline_optimization import (
    run_scheduled_optimization,
    ScheduledCandidate,
)
from lenz_bench.jahs.training import (
    CostVisibility,
    TrainingResult,
    TrainingSpec,
    TrainingStudy,
    TrainingStudyError,
)


class _Evaluator:
    def __init__(self, durations: Mapping[int, float]) -> None:
        self._durations = durations
        self.calls: list[tuple[dict[str, object], int]] = []

    def evaluate(self, config: Mapping[str, object], epoch: int) -> TrainingResult:
        copied = dict(config)
        self.calls.append((copied, epoch))
        value = int(copied["x"])
        duration = self._durations[value]
        return TrainingResult(
            duration_seconds=duration,
            metrics={
                "flops_millions_per_example": float(value + 1),
                "inference_latency_seconds": float(value + 2),
                "training_time_seconds": duration,
                "model_size_mb": float(value + 3),
                "test_accuracy": float(70 + value),
                "training_accuracy": float(80 + value),
                "validation_accuracy": float(75 + value),
            },
        )

    def close(self) -> None:
        pass


class _Optimizer:
    def __init__(self, values: list[int]) -> None:
        self._values = iter(values)
        self.suggested: list[int] = []
        self.suggestion_times: list[float] = []
        self.completed: list[tuple[int, float]] = []
        self.abandoned: list[int] = []

    def suggest(self, *, virtual_time_seconds: float) -> ScheduledCandidate:
        value = next(self._values)
        self.suggested.append(value)
        self.suggestion_times.append(virtual_time_seconds)
        return ScheduledCandidate(token=value, config={"x": value})

    def complete(self, token: int, metrics: Mapping[str, float]) -> None:
        self.completed.append((token, metrics["validation_accuracy"]))

    def abandon(self, token: int) -> None:
        self.abandoned.append(token)


def _spec(
    visibility: CostVisibility,
    *,
    workers: int = 2,
    deadline_seconds: float = 100.0,
    max_launches: int = 8,
) -> TrainingSpec:
    return TrainingSpec(
        workers=workers,
        deadline_seconds=deadline_seconds,
        max_launches=max_launches,
        target_epoch=200,
        cost_visibility=visibility,
    )


class TrainingStudyTest(unittest.TestCase):
    def test_scheduled_optimization_refills_workers_before_deadline(self) -> None:
        study = TrainingStudy(
            _Evaluator({1: 20.0, 2: 50.0, 3: 7.0}),
            _spec(
                CostVisibility.HIDDEN,
                workers=2,
                deadline_seconds=100.0,
                max_launches=3,
            ),
        )
        optimizer = _Optimizer([1, 2, 3])

        records = run_scheduled_optimization(study, optimizer)

        self.assertEqual([1, 2, 3], optimizer.suggested)
        self.assertEqual([0.0, 0.0, 20.0], optimizer.suggestion_times)
        self.assertEqual([(1, 76.0), (3, 78.0), (2, 77.0)], optimizer.completed)
        self.assertEqual([], optimizer.abandoned)
        self.assertEqual(20.0, records[2].started_at_seconds)
        self.assertEqual(
            ["completed", "completed", "completed"],
            [record.status for record in records],
        )

    def test_scheduled_optimization_never_observes_or_replaces_late_runs(self) -> None:
        study = TrainingStudy(
            _Evaluator({1: 100.0, 2: 120.0, 3: 1.0}),
            _spec(
                CostVisibility.HIDDEN,
                workers=2,
                deadline_seconds=100.0,
                max_launches=3,
            ),
        )
        optimizer = _Optimizer([1, 2, 3])

        records = run_scheduled_optimization(study, optimizer)

        self.assertEqual([1, 2], optimizer.suggested)
        self.assertEqual([(1, 76.0)], optimizer.completed)
        self.assertEqual([2], optimizer.abandoned)
        self.assertEqual(["completed", "late"], [record.status for record in records])

    def test_known_cost_quote_is_reused_by_launch(self) -> None:
        evaluator = _Evaluator({1: 30.0})
        study = TrainingStudy(evaluator, _spec(CostVisibility.KNOWN))

        quote = study.quote({"x": 1})
        launched = study.launch({"x": 1})

        self.assertEqual(
            {"predicted_training_time_seconds": 30.0},
            quote,
        )
        self.assertEqual("run_0000", launched["run_id"])
        self.assertEqual(0.0, launched["started_at_seconds"])
        self.assertEqual(30.0, launched["predicted_training_time_seconds"])
        self.assertEqual(30.0, launched["estimated_completion_time_seconds"])
        self.assertEqual([({"x": 1}, 200)], evaluator.calls)

        completed = study.wait()

        self.assertEqual(30.0, completed["virtual_time_seconds"])
        self.assertEqual(70.0, completed["time_remaining_seconds"])
        self.assertEqual(1, len(completed["completed"]))
        self.assertEqual(
            76.0,
            completed["completed"][0]["metrics"]["validation_accuracy"],
        )
        self.assertEqual(
            30.0,
            completed["completed"][0]["metrics"]["training_time_seconds"],
        )

    def test_hidden_cost_reveals_no_duration_until_completion(self) -> None:
        study = TrainingStudy(
            _Evaluator({1: 30.0}),
            _spec(CostVisibility.HIDDEN, workers=1),
        )

        with self.assertRaisesRegex(TrainingStudyError, "not available"):
            study.quote({"x": 1})
        launched = study.launch({"x": 1})
        status = study.status()

        self.assertNotIn("predicted_training_time_seconds", launched)
        self.assertNotIn("estimated_completion_time_seconds", launched)
        self.assertEqual(
            {
                "run_id": "run_0000",
                "worker_id": 0,
                "status": "running",
                "started_at_seconds": 0.0,
            },
            status["running"][0],
        )

        completed = study.wait()["completed"][0]

        self.assertEqual(30.0, completed["training_time_seconds"])
        self.assertEqual(30.0, completed["completed_at_seconds"])
        self.assertEqual(76.0, completed["metrics"]["validation_accuracy"])

    def test_surrogate_cost_hides_exact_duration_until_completion(self) -> None:
        study = TrainingStudy(
            _Evaluator({1: 30.0}),
            _spec(CostVisibility.SURROGATE, workers=1),
        )

        with self.assertRaisesRegex(TrainingStudyError, "not available"):
            study.quote({"x": 1})
        launched = study.launch({"x": 1})

        self.assertNotIn("predicted_training_time_seconds", launched)
        self.assertNotIn("estimated_completion_time_seconds", launched)

        completed = study.wait()["completed"][0]

        self.assertEqual(30.0, completed["training_time_seconds"])
        self.assertEqual(30.0, completed["completed_at_seconds"])
        self.assertEqual(76.0, completed["metrics"]["validation_accuracy"])

    def test_status_recovers_completed_result_without_mutating_history(self) -> None:
        study = TrainingStudy(
            _Evaluator({1: 30.0}),
            _spec(CostVisibility.HIDDEN, workers=1),
        )
        study.launch({"x": 1})
        study.wait()

        recovered = study.status()["completed"][0]
        recovered["config"]["x"] = 999
        recovered["metrics"]["validation_accuracy"] = -1.0

        history = study.history()[0]
        self.assertEqual({"x": 1}, history.config)
        self.assertEqual(76.0, history.metrics["validation_accuracy"])

    def test_wait_advances_to_next_completion_and_frees_that_worker(self) -> None:
        study = TrainingStudy(
            _Evaluator({1: 20.0, 2: 10.0, 3: 7.0}),
            _spec(CostVisibility.HIDDEN),
        )
        first = study.launch({"x": 1})
        second = study.launch({"x": 2})

        with self.assertRaisesRegex(TrainingStudyError, "workers are busy"):
            study.launch({"x": 3})
        event = study.wait()
        third = study.launch({"x": 3})

        self.assertEqual(0, first["worker_id"])
        self.assertEqual(1, second["worker_id"])
        self.assertEqual(["run_0001"], [r["run_id"] for r in event["completed"]])
        self.assertEqual(10.0, event["virtual_time_seconds"])
        self.assertEqual(1, third["worker_id"])
        self.assertEqual(10.0, third["started_at_seconds"])
        self.assertEqual(
            ["run_0002"],
            [r["run_id"] for r in study.wait()["completed"]],
        )
        self.assertEqual(
            ["run_0000"],
            [r["run_id"] for r in study.wait()["completed"]],
        )

    def test_hidden_run_may_start_before_deadline_and_drain_after_it(self) -> None:
        study = TrainingStudy(
            _Evaluator({1: 120.0}),
            _spec(
                CostVisibility.HIDDEN,
                workers=1,
                deadline_seconds=100.0,
            ),
        )

        launched = study.launch({"x": 1})
        deadline = study.wait()

        self.assertEqual("run_0000", launched["run_id"])
        self.assertEqual(100.0, deadline["virtual_time_seconds"])
        self.assertEqual(0.0, deadline["time_remaining_seconds"])
        self.assertTrue(deadline["deadline_reached"])
        self.assertEqual([], deadline["completed"])
        self.assertEqual(["run_0000"], deadline["late_running_run_ids"])
        self.assertNotIn("training_time_seconds", deadline)
        with self.assertRaisesRegex(TrainingStudyError, "deadline"):
            study.launch({"x": 1})

        drained = study.wait()

        self.assertEqual(120.0, drained["virtual_time_seconds"])
        self.assertEqual(0.0, drained["time_remaining_seconds"])
        self.assertEqual("late", drained["completed"][0]["status"])
        self.assertEqual(120.0, drained["completed"][0]["training_time_seconds"])
        self.assertEqual([], drained["late_running_run_ids"])

    def test_completions_at_deadline_count_and_later_runs_are_late(self) -> None:
        study = TrainingStudy(
            _Evaluator({1: 100.0, 2: 120.0}),
            _spec(
                CostVisibility.HIDDEN,
                workers=2,
                deadline_seconds=100.0,
            ),
        )
        study.launch({"x": 1})
        study.launch({"x": 2})

        event = study.wait()
        drained = study.wait()

        self.assertEqual(["run_0000"], [r["run_id"] for r in event["completed"]])
        self.assertEqual(["run_0001"], event["late_running_run_ids"])
        self.assertTrue(event["deadline_reached"])
        self.assertEqual(["run_0001"], [r["run_id"] for r in drained["completed"]])
        self.assertEqual("late", drained["completed"][0]["status"])

    def test_private_ledger_and_history_are_authoritative(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ledger_path = Path(directory) / "schedule.jsonl"
            study = TrainingStudy(
                _Evaluator({1: 12.0}),
                _spec(CostVisibility.HIDDEN, workers=1),
                ledger_path=ledger_path,
            )
            study.launch({"x": 1})
            study.wait()
            self.assertFalse(ledger_path.exists())
            study.write_ledger()

            history = study.history()
            events = [json.loads(line) for line in ledger_path.read_text().splitlines()]

        self.assertEqual(1, len(history))
        self.assertEqual("completed", history[0].status)
        self.assertEqual(12.0, history[0].training_time_seconds)
        self.assertEqual(76.0, history[0].metrics["validation_accuracy"])
        self.assertEqual(
            ["study_start", "launch", "complete"],
            [event["event"] for event in events],
        )
        self.assertEqual(12.0, events[1]["sealed_training_time_seconds"])
        self.assertEqual(76.0, events[2]["metrics"]["validation_accuracy"])
        self.assertIn("real_elapsed_seconds", events[0])
