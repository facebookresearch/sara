# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for lenz.state persistence and lazy model reconstruction."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from lenz.contract import __version__
from lenz.frame import Frame
from lenz.space import Space
from lenz.state import frame_from_dict, frame_to_dict, load, save
from lenz.types import (
    Choice,
    Constraint,
    FAILED,
    FAILURE_KIND_CRASH,
    FAILURE_KIND_OTHER,
    KernelPolicy,
    Objective,
    OBSERVED,
    OutcomeDataset,
    OutcomeObservation,
    Range,
    Shelf,
    SUBMITTED,
    WITHDRAWN,
)


def _frame() -> Frame:
    space = Space(
        {
            "x": Range(0.0, 1.0),
            "lr": Range(1e-4, 1e-1, log_scale=True),
            "opt": Choice(["sgd", "adam"]),
        }
    )
    frame = Frame(space, Shelf(objectives=[Objective("loss", minimize=True)]))
    for x, lr, opt, loss in [
        (0.1, 1e-3, "sgd", 0.5),
        (0.9, 1e-2, "adam", 0.2),
        (0.5, 1e-1, "sgd", 0.7),
    ]:
        config = {"x": x, "lr": lr, "opt": opt}
        frame.submit(config)
        frame.observe(config, {"loss": loss})
    frame.set_acqf("ucb", beta=1.5)
    frame.set_bounds({"x": [0.0, 0.5]})
    frame.submit({"x": 0.2, "lr": 1e-3, "opt": "sgd"})  # leaves an in-flight trial
    return frame


def _frame_with_initial_datasets() -> Frame:
    return Frame(
        Space({"x": Range(0.0, 1.0)}),
        Shelf(
            objectives=[Objective("loss", minimize=True), Objective("quality")],
            constraints=[Constraint("flops", upper=500_000.0)],
        ),
        initial_datasets={
            "loss": OutcomeDataset(
                observations=[
                    OutcomeObservation(
                        config={"x": 0.25}, value=0.8, source="sample:0"
                    ),
                    OutcomeObservation(
                        config={"x": 0.25}, value=0.9, source="sample:1"
                    ),
                ],
                source="historical-loss:v3",
            ),
            "flops": OutcomeDataset(
                observations=[OutcomeObservation(config={"x": 0.75}, value=450_000.0)],
                source="historical-flops:v1",
            ),
        },
    )


class RoundTripTest(unittest.TestCase):
    def test_snapshot_records_schema_and_lenz_versions(self) -> None:
        snapshot = frame_to_dict(_frame())
        self.assertEqual(snapshot["version"], 8)
        self.assertEqual(snapshot["lenz_version"], __version__)

    def test_failed_trial_round_trips(self) -> None:
        frame = Frame(
            Space({"x": Range(0.0, 1.0)}),
            Shelf(objectives=[Objective("loss", minimize=True)]),
        )
        config = {"x": 0.25}
        frame.submit(config)
        frame.fail(config)

        restored = frame_from_dict(frame_to_dict(frame))

        self.assertEqual(len(restored.trials), 1)
        self.assertEqual(restored.trials[0].status, FAILED)
        self.assertEqual(restored.trials[0].metrics, {})
        self.assertEqual(restored.trials[0].failure_kind, FAILURE_KIND_OTHER)

    def test_crash_failure_round_trips(self) -> None:
        frame = Frame(
            Space({"x": Range(0.0, 1.0)}),
            Shelf(objectives=[Objective("loss", minimize=True)]),
        )
        config = {"x": 0.25}
        frame.submit(config)
        frame.fail(config, kind=FAILURE_KIND_CRASH)

        restored = frame_from_dict(frame_to_dict(frame))

        self.assertEqual(restored.trials[0].failure_kind, FAILURE_KIND_CRASH)

    def test_legacy_failure_defaults_to_other(self) -> None:
        frame = Frame(
            Space({"x": Range(0.0, 1.0)}),
            Shelf(objectives=[Objective("loss", minimize=True)]),
        )
        config = {"x": 0.25}
        frame.submit(config)
        frame.fail(config)
        snapshot = frame_to_dict(frame)
        snapshot["version"] = 6
        del snapshot["trials"][0]["failure_kind"]

        restored = frame_from_dict(snapshot)

        self.assertEqual(restored.trials[0].failure_kind, FAILURE_KIND_OTHER)

    def test_withdrawn_trial_round_trips(self) -> None:
        frame = Frame(
            Space({"x": Range(0.0, 1.0)}),
            Shelf(objectives=[Objective("loss", minimize=True)]),
        )
        submitted = frame.submit({"x": 0.25})
        frame.withdraw(submitted.trial_id)
        observed_config = {"x": 0.75}
        frame.submit(observed_config)
        frame.observe(observed_config, {"loss": 0.2})

        restored = frame_from_dict(frame_to_dict(frame))

        self.assertEqual(len(restored.trials), 2)
        self.assertEqual(restored.trials[0].status, WITHDRAWN)
        self.assertEqual(restored.trials[0].metrics, {})
        self.assertEqual(restored.trials[1].status, OBSERVED)
        self.assertEqual(restored._fittable_count(), 1)
        self.assertIsNone(restored._pending_x())

    def test_kernel_policy_round_trips_exactly(self) -> None:
        kernel = KernelPolicy(
            default={
                "op": "product",
                "terms": [
                    {
                        "kernel": "matern",
                        "nu": 2.5,
                        "dimensions": ["x", "batch_size"],
                    },
                    {"kernel": "rbf", "dimensions": ["learning_rate"]},
                ],
            },
            by_outcome={
                "quality": {
                    "kernel": "matern",
                    "nu": 1.5,
                    "dimensions": ["batch_size"],
                }
            },
        )
        frame = Frame(
            Space(
                {
                    "x": Range(0.0, 1.0),
                    "batch_size": Range(16, 256, type="int"),
                    "learning_rate": Range(1e-5, 1e-1, log_scale=True),
                }
            ),
            Shelf(
                objectives=[Objective("quality")],
                kernel=kernel,
            ),
        )

        snapshot = frame_to_dict(frame)
        restored = frame_from_dict(snapshot)

        self.assertEqual(snapshot["config"]["kernel"], asdict(kernel))
        self.assertEqual(restored.config.kernel, kernel)

    def test_tracked_metrics_round_trip_exactly(self) -> None:
        frame = _frame()
        frame.config.tracked_metrics = ["duration", "memory"]

        snapshot = frame_to_dict(frame)
        restored = frame_from_dict(snapshot)

        self.assertEqual(snapshot["config"]["tracked_metrics"], ["duration", "memory"])
        self.assertEqual(restored.config.tracked_metrics, ["duration", "memory"])

    def test_initial_datasets_round_trip_with_provenance_and_replicates(self) -> None:
        restored = frame_from_dict(frame_to_dict(_frame_with_initial_datasets()))

        self.assertEqual(set(restored.initial_datasets), {"loss", "flops"})
        loss = restored.initial_datasets["loss"]
        self.assertEqual(loss.source, "historical-loss:v3")
        self.assertEqual(
            loss.observations,
            [
                OutcomeObservation(config={"x": 0.25}, value=0.8, source="sample:0"),
                OutcomeObservation(config={"x": 0.25}, value=0.9, source="sample:1"),
            ],
        )
        self.assertEqual(
            restored.initial_datasets["flops"].source,
            "historical-flops:v1",
        )
        self.assertEqual(restored.trials, [])

    def test_v1_snapshot_loads_with_empty_initial_datasets(self) -> None:
        data = frame_to_dict(_frame())
        data["version"] = 1
        data.pop("initial_datasets")

        restored = frame_from_dict(data)

        self.assertEqual(restored.initial_datasets, {})
        self.assertEqual(len(restored.trials), len(_frame().trials))

    def test_v1_and_v2_snapshots_load_without_kernel(self) -> None:
        for version in (1, 2):
            with self.subTest(version=version):
                data = frame_to_dict(_frame())
                data["version"] = version
                data["config"].pop("kernel")

                restored = frame_from_dict(data)

                self.assertIsNone(restored.config.kernel)

    def test_v3_snapshot_loads_without_tracked_metrics(self) -> None:
        data = frame_to_dict(_frame())
        data["version"] = 3
        data["config"].pop("tracked_metrics")

        restored = frame_from_dict(data)

        self.assertEqual(restored.config.tracked_metrics, [])

    def test_v4_single_objective_noisy_logei_migrates_to_lognei(self) -> None:
        data = frame_to_dict(_frame())
        data["version"] = 4
        for legacy in ("noisy_logei", "NOISY_LOGEI"):
            with self.subTest(legacy=legacy):
                data["config"]["acqf"] = legacy
                restored = frame_from_dict(data)
                self.assertEqual(restored.config.acqf, "lognei")

    def test_v4_constrained_policy_migrates_to_resolved_lognei(self) -> None:
        data = frame_to_dict(
            Frame(
                Space({"x": Range(0.0, 1.0)}),
                Shelf(
                    objectives=[Objective("loss", minimize=True)],
                    constraints=[Constraint("cost", upper=1.0)],
                ),
            )
        )
        data["version"] = 4
        data["config"]["acqf"] = "ucb"

        restored = frame_from_dict(data)

        self.assertEqual(restored.config.acqf, "lognei")

    def test_v4_multi_objective_acquisitions_migrate_to_log_names(self) -> None:
        data = frame_to_dict(_frame_with_initial_datasets())
        data["version"] = 4
        for legacy, expected in (
            ("noisy_logei", "lognehvi"),
            ("NOISY_LOGEI", "lognehvi"),
            ("nehvi", "lognehvi"),
            ("ucb", "lognehvi"),
            ("ehvi", "logehvi"),
            ("EHVI", "logehvi"),
            ("qlogehvi", "logehvi"),
        ):
            with self.subTest(legacy=legacy):
                data["config"]["acqf"] = legacy
                restored = frame_from_dict(data)
                self.assertEqual(restored.config.acqf, expected)

    def test_v6_rejects_legacy_acquisition_names(self) -> None:
        data = frame_to_dict(_frame())
        data["config"]["acqf"] = "noisy_logei"

        with self.assertRaisesRegex(ValueError, "single-objective studies"):
            frame_from_dict(data)

    def test_pre_v6_single_objective_pi_migrates_to_qpi(self) -> None:
        for version in (4, 5):
            for legacy in ("pi", "PI"):
                with self.subTest(version=version, legacy=legacy):
                    data = frame_to_dict(_frame())
                    data["version"] = version
                    data["config"]["acqf"] = legacy

                    restored = frame_from_dict(data)

                    self.assertEqual(restored.config.acqf, "qpi")

    def test_v6_rejects_pi_runtime_alias(self) -> None:
        data = frame_to_dict(_frame())
        data["config"]["acqf"] = "pi"

        with self.assertRaisesRegex(ValueError, "single-objective studies"):
            frame_from_dict(data)

    def test_dict_round_trip_preserves_log_and_config(self) -> None:
        original = _frame()
        restored = frame_from_dict(frame_to_dict(original))

        self.assertEqual(len(restored.trials), len(original.trials))
        for a, b in zip(original.trials, restored.trials):
            self.assertEqual(a.trial_id, b.trial_id)
            self.assertEqual(a.config, b.config)
            self.assertEqual(a.status, b.status)
            self.assertEqual(a.metrics, b.metrics)
            self.assertEqual(a.suggested, b.suggested)

        self.assertEqual(restored.config.objective, "loss")
        self.assertTrue(restored.config.minimize)
        self.assertEqual(restored.config.acqf, "ucb")
        self.assertEqual(restored.config.bounds, {"x": [0.0, 0.5]})
        self.assertEqual([e.kind for e in restored.events], ["set_acqf", "set_bounds"])

    def test_constraints_round_trip_to_objects(self) -> None:
        space = Space({"x": Range(0.0, 1.0)})
        frame = Frame(
            space,
            Shelf(
                objectives=[Objective("obj")],
                constraints=[
                    Constraint("latency", upper=100.0),
                    Constraint("acc", lower=0.9),
                ],
            ),
        )
        restored = frame_from_dict(frame_to_dict(frame))
        self.assertEqual(
            restored.config.constraints,
            [Constraint("latency", upper=100.0), Constraint("acc", lower=0.9)],
        )

    def test_reference_point_round_trip(self) -> None:
        frame = Frame(
            Space({"x": Range(0.0, 1.0)}),
            Shelf(
                objectives=[Objective("loss", minimize=True), Objective("cost")],
                reference_point={"loss": 10.0, "cost": 0.0},
            ),
        )
        restored = frame_from_dict(frame_to_dict(frame))
        self.assertEqual(restored.config.reference_point, {"loss": 10.0, "cost": 0.0})

    def test_legacy_scalar_objective_config_loads(self) -> None:
        # pre-collapse snapshots stored objective/minimize scalars and no
        # objectives list; they must still load as a single-objective frame.
        data = frame_to_dict(_frame())
        data["config"].pop("objectives", None)
        data["config"]["objective"] = "loss"
        data["config"]["minimize"] = True
        restored = frame_from_dict(data)
        self.assertEqual(restored.config.objective, "loss")
        self.assertTrue(restored.config.minimize)
        self.assertFalse(restored.config.is_moo)

    def test_snapshot_without_lenz_version_still_loads(self) -> None:
        data = frame_to_dict(_frame())
        data.pop("lenz_version")
        restored = frame_from_dict(data)
        self.assertEqual(restored.config.objective, "loss")

    def test_space_structure_survives(self) -> None:
        restored = frame_from_dict(frame_to_dict(_frame()))
        self.assertEqual(restored.space.names, ["x", "lr", "opt"])
        self.assertEqual(restored.space.cat_dims, [2])

    def test_model_is_not_serialized_and_refits_on_use(self) -> None:
        restored = frame_from_dict(frame_to_dict(_frame()))
        self.assertEqual(restored._fit_calls, 0)  # nothing fit yet
        restored.suggest(num_restarts=2, raw_samples=16)
        self.assertGreater(restored._fit_calls, 0)  # refit lazily


class FileTest(unittest.TestCase):
    def test_save_load_file(self) -> None:
        original = _frame()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "state.json"
            save(original, path)
            self.assertTrue(path.exists())
            restored = load(path)
        self.assertEqual(len(restored.trials), len(original.trials))
        self.assertEqual(restored.config.acqf, "ucb")
        # in-flight (submitted) trial preserved
        self.assertIn(SUBMITTED, [t.status for t in restored.trials])
        self.assertIn(OBSERVED, [t.status for t in restored.trials])
