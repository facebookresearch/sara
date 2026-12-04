# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for lenz.adapters.cli — the process-per-call JSON transport.

Each command loads the state file, mutates, saves; submit records an in-flight
point, observe or fail resolves it by exact config match, and withdraw resolves
it by trial ID. Metrics are reported
in (v1 runs no evaluator)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from lenz.adapters.cli import (
    CommandHandlerResolutionError,
    dispatch,
    resolve_command_handler,
)
from lenz.contract import COMMAND_SPECS, visible_command_specs
from lenz.state import load


_BRANIN_SPACE = json.dumps(
    {
        "x1": {"kind": "range", "lower": -5.0, "upper": 10.0},
        "x2": {"kind": "range", "lower": 0.0, "upper": 15.0},
    }
)
_BRANIN_OBJECTIVES = json.dumps({"branin": "minimize"})


def _create_branin(state: str, *extra: str) -> dict[str, Any]:
    return dispatch(
        [
            "create",
            "--state",
            state,
            "--space",
            _BRANIN_SPACE,
            "--objectives",
            _BRANIN_OBJECTIVES,
            *extra,
        ]
    )


def _record_observation(
    state: str,
    config: dict[str, Any],
    metrics: dict[str, float],
) -> dict[str, Any]:
    dispatch(["submit", "--state", state, "--config", json.dumps(config)])
    return dispatch(
        [
            "observe",
            "--state",
            state,
            "--config",
            json.dumps(config),
            "--metrics",
            json.dumps(metrics),
        ]
    )


def _seeded_state(d: str) -> str:
    state = str(Path(d) / "state.json")
    _create_branin(state)
    for x1, x2, val in [
        (-3.0, 12.0, 0.5),
        (3.0, 2.0, 1.2),
        (9.0, 2.5, 0.9),
        (0.0, 5.0, 30.0),
        (5.0, 10.0, 50.0),
    ]:
        _record_observation(
            state,
            {"x1": x1, "x2": x2},
            {"branin": val},
        )
    return state


class CreateTest(unittest.TestCase):
    def test_submit_wrapper_does_not_change_saved_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = str(Path(directory) / "state.json")
            _create_branin(state)
            before = Path(state).read_bytes()
            result = dispatch(["submit", "--state", state, "--config",
                               json.dumps({"config": {"x1": 1.0, "x2": 2.0},
                                           "acqf": "sobol"})])
            self.assertFalse(result["ok"])
            self.assertEqual(Path(state).read_bytes(), before)

    def test_create_writes_state_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = _create_branin(state)
            self.assertTrue(res["ok"])
            self.assertTrue(Path(state).exists())
            self.assertEqual(res["result"]["acqf"], "lognei")

    def test_create_honors_explicit_acquisition(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = _create_branin(state, "--acqf", "ucb")

            self.assertTrue(res["ok"], res.get("error"))
            self.assertEqual(res["result"]["acqf"], "ucb")
            self.assertEqual(load(state).config.acqf, "ucb")

    def test_create_accepts_qpi_and_rejects_pi_alias(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            qpi_state = str(Path(d) / "qpi.json")
            qpi = _create_branin(qpi_state, "--acqf", "qpi")
            legacy = _create_branin(str(Path(d) / "pi.json"), "--acqf", "pi")

            self.assertTrue(qpi["ok"], qpi.get("error"))
            self.assertEqual(qpi["result"]["acqf"], "qpi")
            self.assertFalse(legacy["ok"])
            self.assertEqual(legacy["error_code"], "invalid_arguments")

    def test_create_rejects_benchmark_argument(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = dispatch(
                [
                    "create",
                    "--state",
                    state,
                    "--space",
                    _BRANIN_SPACE,
                    "--objectives",
                    _BRANIN_OBJECTIVES,
                    "--benchmark",
                    "branin",
                ]
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["error_code"], "invalid_arguments")
            self.assertIn("unrecognized arguments: --benchmark branin", res["error"])

    def test_create_rejects_duplicate_tracked_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = _create_branin(
                state,
                "--tracked-metrics",
                '["duration", "duration"]',
            )

            self.assertFalse(res["ok"])
            self.assertIn("tracked metric names must be unique", res["error"])
            self.assertFalse(Path(state).exists())
            self.assertIn("error", res)


class SeedTest(unittest.TestCase):
    """create resolves the Sobol seed: --seed wins, else $LENZ_SEED, else 42."""

    def _create(self, d: str, extra: list[str]) -> dict:
        state = str(Path(d) / "state.json")
        return _create_branin(state, *extra)

    def test_default_seed_is_42(self) -> None:
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("LENZ_SEED", None)
            res = self._create(d, [])
            self.assertEqual(res["result"]["sobol_seed"], 42)

    def test_explicit_seed_wins(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            res = self._create(d, ["--seed", "7"])
            self.assertEqual(res["result"]["sobol_seed"], 7)

    def test_env_seed_used_when_no_flag(self) -> None:
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, {"LENZ_SEED": "9"}),
        ):
            res = self._create(d, [])
            self.assertEqual(res["result"]["sobol_seed"], 9)

    def test_flag_overrides_env(self) -> None:
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, {"LENZ_SEED": "9"}),
        ):
            res = self._create(d, ["--seed", "3"])
            self.assertEqual(res["result"]["sobol_seed"], 3)


class CreateFromSpaceTest(unittest.TestCase):
    _SPACE = json.dumps(
        {
            "x1": {"kind": "range", "lower": 1.0, "upper": 5.0},
            "x2": {"kind": "range", "lower": 4, "upper": 100, "step": 4, "type": "int"},
            "c1": {"kind": "choice", "values": ["white", "black", "green"]},
        }
    )

    def test_create_from_space_echoes_normalized_space(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = dispatch(
                [
                    "create",
                    "--state",
                    state,
                    "--space",
                    self._SPACE,
                    "--objectives",
                    json.dumps({"reward": "maximize"}),
                ]
            )
            self.assertTrue(res["ok"], res.get("error"))
            self.assertEqual(res["result"]["objective"], "reward")
            self.assertFalse(res["result"]["minimize"])
            self.assertEqual(res["result"]["acqf"], "lognei")
            # the explicit, normalized space comes back for verification
            space = res["result"]["space"]
            self.assertEqual(set(space), {"x1", "x2", "c1"})
            self.assertEqual(space["x2"]["type"], "int")
            self.assertEqual(space["c1"]["values"], ["white", "black", "green"])

    def test_create_from_space_multi_objective(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = dispatch(
                [
                    "create",
                    "--state",
                    state,
                    "--space",
                    self._SPACE,
                    "--objectives",
                    json.dumps({"loss": "minimize", "cost": "minimize"}),
                    "--constraints",
                    json.dumps([{"metric": "cost", "upper": 50.0}]),
                ]
            )
            self.assertTrue(res["ok"], res.get("error"))
            self.assertTrue(res["result"]["is_moo"])
            self.assertEqual(res["result"]["acqf"], "lognehvi")
            self.assertEqual(len(res["result"]["constraints"]), 1)

    def test_create_rejects_legacy_acquisition_name(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = dispatch(
                [
                    "create",
                    "--state",
                    state,
                    "--space",
                    self._SPACE,
                    "--objectives",
                    json.dumps({"reward": "maximize"}),
                    "--acqf",
                    "noisy_logei",
                ]
            )

            self.assertFalse(res["ok"])
            self.assertEqual(res["error_code"], "invalid_arguments")
            self.assertFalse(Path(state).exists())

    def test_create_multi_objective_with_reference_point(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = dispatch(
                [
                    "create",
                    "--state",
                    state,
                    "--space",
                    self._SPACE,
                    "--objectives",
                    json.dumps({"loss": "minimize", "cost": "minimize"}),
                    "--reference-point",
                    json.dumps({"loss": 10.0, "cost": 100.0}),
                ]
            )
            self.assertTrue(res["ok"], res.get("error"))
            self.assertEqual(
                res["result"]["reference_point"], {"loss": 10.0, "cost": 100.0}
            )

    def test_create_single_objective_with_reference_point_errors(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = dispatch(
                [
                    "create",
                    "--state",
                    state,
                    "--space",
                    self._SPACE,
                    "--objectives",
                    json.dumps({"loss": "minimize"}),
                    "--reference-point",
                    json.dumps({"loss": 10.0}),
                ]
            )
            self.assertFalse(res["ok"])
            self.assertIn("only meaningful for multi-objective", res["error"])

    def test_create_wrong_shaped_constraints_returns_error_envelope(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = dispatch(
                [
                    "create",
                    "--state",
                    state,
                    "--space",
                    self._SPACE,
                    "--objectives",
                    json.dumps({"loss": "minimize"}),
                    "--constraints",
                    "[1]",
                ]
            )

            self.assertFalse(res["ok"])
            self.assertEqual(res["error_code"], "invalid_value")
            self.assertFalse(Path(state).exists())

    def test_create_space_without_objectives_errors(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = dispatch(["create", "--state", state, "--space", self._SPACE])
            self.assertFalse(res["ok"])
            self.assertIn("objectives", res["error"])

    def test_create_persists_tracked_metrics_and_kernel_policy(self) -> None:
        policy = {
            "default": {
                "kernel": "matern",
                "nu": 2.5,
                "dimensions": ["x1", "x2"],
            },
            "by_outcome": {
                "duration": {
                    "kernel": "rbf",
                    "dimensions": ["x2"],
                }
            },
        }
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = dispatch(
                [
                    "create",
                    "--state",
                    state,
                    "--space",
                    self._SPACE,
                    "--objectives",
                    json.dumps({"reward": "maximize"}),
                    "--tracked-metrics",
                    json.dumps(["duration", "memory"]),
                    "--kernel",
                    json.dumps(policy),
                ]
            )

            self.assertTrue(res["ok"], res.get("error"))
            frame = load(state)
            self.assertEqual(frame.config.tracked_metrics, ["duration", "memory"])
            self.assertEqual(frame.kernel_status()["default"], policy["default"])
            self.assertEqual(
                frame.kernel_status(outcome="duration"),
                {
                    "outcome": "duration",
                    "source": "override",
                    "kernel": policy["by_outcome"]["duration"],
                },
            )

    def test_create_accepts_kernel_expression_as_default(self) -> None:
        expression = {"kernel": "rbf", "dimensions": ["x1"]}
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = dispatch(
                [
                    "create",
                    "--state",
                    state,
                    "--space",
                    self._SPACE,
                    "--objectives",
                    json.dumps({"reward": "maximize"}),
                    "--kernel",
                    json.dumps(expression),
                ]
            )

            self.assertTrue(res["ok"], res.get("error"))
            self.assertEqual(load(state).kernel_status()["default"], expression)

    def test_create_bad_direction_errors(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            res = dispatch(
                [
                    "create",
                    "--state",
                    state,
                    "--space",
                    self._SPACE,
                    "--objectives",
                    json.dumps({"y": "smaller"}),  # not minimize/maximize
                ]
            )
            self.assertFalse(res["ok"])
            self.assertIn("minimize", res["error"])


class InitialDatasetCreateTest(unittest.TestCase):
    _SPACE = CreateFromSpaceTest._SPACE

    def _write_dataset(
        self,
        directory: str,
        filename: str,
        metric: object,
        observations: list[dict[str, object]],
        *,
        source: str | None = None,
    ) -> str:
        path = Path(directory) / filename
        payload: dict[str, object] = {
            "version": 1,
            "metric": metric,
            "observations": observations,
        }
        if source is not None:
            payload["source"] = source
        path.write_text(json.dumps(payload) + "\n")
        return str(path)

    def _create(
        self,
        directory: str,
        dataset_paths: list[str],
        *,
        objectives: dict[str, str] | None = None,
        constraints: list[dict[str, object]] | None = None,
    ) -> tuple[dict[str, Any], str]:
        state = str(Path(directory) / "state.json")
        argv = [
            "create",
            "--state",
            state,
            "--space",
            self._SPACE,
            "--objectives",
            json.dumps(objectives or {"loss": "minimize"}),
            "--constraints",
            json.dumps(constraints or []),
        ]
        for path in dataset_paths:
            argv.extend(["--initial-dataset", path])
        return dispatch(argv), state

    def test_repeatable_initial_dataset_loads_objectives_and_constraints(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            config_a = {"x1": 2.0, "x2": 8, "c1": "white"}
            config_b = {"x1": 4.0, "x2": 12, "c1": "black"}
            loss_path = self._write_dataset(
                d,
                "loss.json",
                "loss",
                [
                    {"config": config_a, "value": 0.8, "source": "sample:0"},
                    {"config": config_a, "value": 0.9, "source": "sample:1"},
                ],
                source="historical-loss:v3",
            )
            quality_path = self._write_dataset(
                d,
                "quality.json",
                "quality",
                [{"config": config_b, "value": 0.7}],
            )
            flops_path = self._write_dataset(
                d,
                "flops.json",
                "flops",
                [{"config": config_b, "value": 450_000.0}],
                source="historical-flops:v1",
            )

            res, state_path = self._create(
                d,
                [loss_path, quality_path, flops_path],
                objectives={"loss": "minimize", "quality": "maximize"},
                constraints=[{"metric": "flops", "upper": 500_000.0}],
            )

            self.assertTrue(res["ok"], res.get("error"))
            frame = load(state_path)
            self.assertEqual(set(frame.initial_datasets), {"loss", "quality", "flops"})
            self.assertEqual(len(frame.initial_datasets["loss"].observations), 2)
            self.assertEqual(
                frame.initial_datasets["loss"].observations[1].source, "sample:1"
            )
            self.assertEqual(
                frame.initial_datasets["flops"].source,
                "historical-flops:v1",
            )

    def test_initial_datasets_do_not_create_observed_trials(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dataset = self._write_dataset(
                d,
                "loss.json",
                "loss",
                [
                    {
                        "config": {"x1": 2.0, "x2": 8, "c1": "green"},
                        "value": 0.8,
                    }
                ],
            )
            created, state_path = self._create(d, [dataset])

            self.assertTrue(created["ok"], created.get("error"))
            status = dispatch(["status", "--state", state_path])
            self.assertEqual(status["result"]["trials"], 0)
            self.assertEqual(status["result"]["observed"], 0)
            self.assertEqual(dispatch(["trials", "--state", state_path])["result"], [])

    def test_tracked_metric_initial_dataset_is_eligible_and_fit_ready(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dataset = self._write_dataset(
                d,
                "duration.json",
                "duration",
                [
                    {
                        "config": {"x1": 2.0, "x2": 8, "c1": "white"},
                        "value": 12.0,
                    },
                    {
                        "config": {"x1": 4.0, "x2": 12, "c1": "black"},
                        "value": 20.0,
                    },
                ],
            )
            state = str(Path(d) / "state.json")
            created = dispatch(
                [
                    "create",
                    "--state",
                    state,
                    "--space",
                    self._SPACE,
                    "--objectives",
                    json.dumps({"loss": "minimize"}),
                    "--tracked-metrics",
                    json.dumps(["duration"]),
                    "--initial-dataset",
                    dataset,
                ]
            )

            self.assertTrue(created["ok"], created.get("error"))
            self.assertEqual(set(load(state).initial_datasets), {"duration"})
            status = dispatch(
                [
                    "status",
                    "--state",
                    state,
                    "--kernel",
                    "--outcomes",
                    "--trials",
                    "--outcome",
                    "duration",
                ]
            )
            self.assertTrue(status["ok"], status.get("error"))
            self.assertEqual(set(status["result"]), {"kernel", "outcomes", "trials"})
            self.assertEqual(
                status["result"]["kernel"],
                {
                    "outcome": "duration",
                    "source": "botorch_default",
                    "kernel": None,
                },
            )
            self.assertEqual(
                status["result"]["outcomes"]["duration"],
                {
                    "roles": ["tracked"],
                    "observations": 2,
                    "fit_ready": True,
                    "kernel_source": "botorch_default",
                },
            )
            self.assertEqual(
                status["result"]["trials"],
                {
                    "total": 0,
                    "observed": 0,
                    "submitted": 0,
                    "failed": 0,
                    "withdrawn": 0,
                },
            )

    def test_predict_uses_constraint_dataset_without_objective_trials(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            observations = [
                {
                    "config": {"x1": x, "x2": 8, "c1": "white"},
                    "value": x * 100.0,
                }
                for x in [1.0, 2.0, 3.0, 4.0]
            ]
            dataset = self._write_dataset(
                d, "flops.json", "flops", observations, source="flops:v1"
            )
            created, state_path = self._create(
                d,
                [dataset],
                constraints=[{"metric": "flops", "upper": 250.0}],
            )
            self.assertTrue(created["ok"], created.get("error"))

            predicted = dispatch(
                [
                    "predict",
                    "--state",
                    state_path,
                    "--configs",
                    json.dumps([{"x1": 2.5, "x2": 8, "c1": "white"}]),
                ]
            )

            self.assertTrue(predicted["ok"], predicted.get("error"))
            self.assertEqual(set(predicted["result"][0]["mean"]), {"flops"})
            self.assertIsNotNone(predicted["result"][0]["prob_feasible"])

    def test_dataset_file_requires_one_string_metric(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dataset = self._write_dataset(
                d,
                "multiple.json",
                ["loss", "flops"],
                [
                    {
                        "config": {"x1": 2.0, "x2": 8, "c1": "white"},
                        "value": 0.8,
                    }
                ],
            )

            res, _ = self._create(d, [dataset])

            self.assertFalse(res["ok"])
            self.assertIn("multiple.json", res["error"])
            self.assertIn("metric", res["error"])
            self.assertIn("string", res["error"])

    def test_undeclared_dataset_metric_has_file_context(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dataset = self._write_dataset(
                d,
                "latency.json",
                "latency",
                [
                    {
                        "config": {"x1": 2.0, "x2": 8, "c1": "white"},
                        "value": 12.0,
                    }
                ],
            )

            res, _ = self._create(d, [dataset])

            self.assertFalse(res["ok"])
            self.assertIn("latency.json", res["error"])
            self.assertIn("latency", res["error"])
            self.assertIn("declared", res["error"])

    def test_nonfinite_value_has_metric_and_observation_context(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dataset = self._write_dataset(
                d,
                "loss.json",
                "loss",
                [
                    {
                        "config": {"x1": 2.0, "x2": 8, "c1": "white"},
                        "value": float("nan"),
                    }
                ],
            )

            res, _ = self._create(d, [dataset])

            self.assertFalse(res["ok"])
            self.assertIn("loss.json", res["error"])
            self.assertIn("loss", res["error"])
            self.assertIn("observations[0].value", res["error"])
            self.assertIn("finite", res["error"])

    def test_invalid_config_has_parameter_and_observation_context(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dataset = self._write_dataset(
                d,
                "loss.json",
                "loss",
                [
                    {
                        "config": {"x1": 2.0, "c1": "white"},
                        "value": 0.8,
                    }
                ],
            )

            res, _ = self._create(d, [dataset])

            self.assertFalse(res["ok"])
            self.assertIn("loss.json", res["error"])
            self.assertIn("observations[0].config", res["error"])
            self.assertIn("x2", res["error"])


class SubmitTest(unittest.TestCase):
    def test_submit_rejects_metrics_without_mutating_state(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            _create_branin(state)
            res = dispatch(
                [
                    "submit",
                    "--state",
                    state,
                    "--config",
                    json.dumps({"x1": 1.0, "x2": 2.0}),
                    "--metrics",
                    json.dumps({"branin": 3.0}),
                ]
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["error_code"], "invalid_arguments")
            self.assertEqual(load(state).trials, [])

    def test_submit_without_metrics_is_in_flight(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            _create_branin(state)
            res = dispatch(
                [
                    "submit",
                    "--state",
                    state,
                    "--config",
                    json.dumps({"x1": 1.0, "x2": 2.0}),
                ]
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["result"]["status"], "submitted")
            self.assertNotIn("source", res["result"])


class FailTest(unittest.TestCase):
    def test_fail_resolves_exact_submitted_config(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            config = {"x1": 1.0, "x2": 2.0}
            _create_branin(state)
            submitted = dispatch(
                [
                    "submit",
                    "--state",
                    state,
                    "--config",
                    json.dumps(config),
                ]
            )

            failed = dispatch(
                ["fail", "--state", state, "--config", json.dumps(config)]
            )

            self.assertTrue(failed["ok"], failed.get("error"))
            self.assertEqual(
                failed["result"]["trial_id"], submitted["result"]["trial_id"]
            )
            self.assertEqual(failed["result"]["config"], config)
            self.assertEqual(failed["result"]["status"], "failed")
            self.assertEqual(failed["result"]["metrics"], {})
            self.assertNotIn("source", failed["result"])
            self.assertEqual(failed["result"]["failure_kind"], "other")
            status = dispatch(["status", "--state", state, "--trials"])
            self.assertEqual(
                status["result"]["trials"],
                {
                    "total": 1,
                    "observed": 0,
                    "submitted": 0,
                    "failed": 1,
                    "withdrawn": 0,
                },
            )

    def test_fail_can_mark_configuration_dependent_crash(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            config = {"x1": 1.0, "x2": 2.0}
            _create_branin(state)
            dispatch(
                [
                    "submit",
                    "--state",
                    state,
                    "--config",
                    json.dumps(config),
                ]
            )

            failed = dispatch(
                [
                    "fail",
                    "--state",
                    state,
                    "--config",
                    json.dumps(config),
                    "--kind",
                    "crash",
                ]
            )

            self.assertTrue(failed["ok"], failed.get("error"))
            self.assertEqual(failed["result"]["failure_kind"], "crash")
            self.assertEqual(load(state).trials[0].failure_kind, "crash")

    def test_fail_rejects_nonmatching_config_without_resolving_trial(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            submitted_config = {"x1": 1.0, "x2": 2.0}
            _create_branin(state)
            dispatch(
                [
                    "submit",
                    "--state",
                    state,
                    "--config",
                    json.dumps(submitted_config),
                ]
            )

            failed = dispatch(
                [
                    "fail",
                    "--state",
                    state,
                    "--config",
                    json.dumps({"x1": 2.0, "x2": 3.0}),
                ]
            )

            self.assertFalse(failed["ok"])
            self.assertEqual(failed["error_code"], "invalid_value")
            self.assertEqual(load(state).trials[0].status, "submitted")


class WithdrawTest(unittest.TestCase):
    def test_withdraw_resolves_submitted_trial_id_and_persists(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            config = {"x1": 1.0, "x2": 2.0}
            _create_branin(state)
            submitted = dispatch(
                [
                    "submit",
                    "--state",
                    state,
                    "--config",
                    json.dumps(config),
                ]
            )

            withdrawn = dispatch(
                [
                    "withdraw",
                    "--state",
                    state,
                    "--trial-id",
                    submitted["result"]["trial_id"],
                ]
            )

            self.assertTrue(withdrawn["ok"], withdrawn.get("error"))
            self.assertEqual(withdrawn["result"]["status"], "withdrawn")
            self.assertEqual(withdrawn["result"]["config"], config)
            self.assertEqual(withdrawn["result"]["metrics"], {})
            self.assertNotIn("source", withdrawn["result"])
            self.assertEqual(load(state).trials[0].status, "withdrawn")
            status = dispatch(["status", "--state", state, "--trials"])
            self.assertEqual(
                status["result"]["trials"],
                {
                    "total": 1,
                    "observed": 0,
                    "submitted": 0,
                    "failed": 0,
                    "withdrawn": 1,
                },
            )

    def test_withdraw_rejects_unknown_or_terminal_trial_id(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            config = {"x1": 1.0, "x2": 2.0}
            _create_branin(state)
            submitted = dispatch(
                ["submit", "--state", state, "--config", json.dumps(config)]
            )

            unknown = dispatch(
                ["withdraw", "--state", state, "--trial-id", "trial_missing"]
            )
            first = dispatch(
                [
                    "withdraw",
                    "--state",
                    state,
                    "--trial-id",
                    submitted["result"]["trial_id"],
                ]
            )
            repeated = dispatch(
                [
                    "withdraw",
                    "--state",
                    state,
                    "--trial-id",
                    submitted["result"]["trial_id"],
                ]
            )

            self.assertFalse(unknown["ok"])
            self.assertEqual(unknown["error_code"], "invalid_value")
            self.assertTrue(first["ok"], first.get("error"))
            self.assertFalse(repeated["ok"])
            self.assertEqual(repeated["error_code"], "invalid_value")
            self.assertEqual(load(state).trials[0].status, "withdrawn")

    def test_withdraw_requires_trial_id(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "study.json")
            result = dispatch(["withdraw", "--state", state])

        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "invalid_arguments")
        self.assertIn("--trial-id", result["error"])


class SuggestSubmitObserveTest(unittest.TestCase):
    def test_suggest_is_pure_then_submit_then_observe(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            res = dispatch(["suggest", "--state", state])
            self.assertTrue(res["ok"])
            suggestion = res["result"][0]
            self.assertIsNone(suggestion["trial_id"])  # suggest records nothing
            cfg = suggestion["config"]
            self.assertGreaterEqual(cfg["x1"], -5.0)
            self.assertLessEqual(cfg["x1"], 10.0)

            res = dispatch(["submit", "--state", state, "--config", json.dumps(cfg)])
            self.assertTrue(res["ok"])
            self.assertEqual(res["result"]["status"], "submitted")

            res = dispatch(
                [
                    "observe",
                    "--state",
                    state,
                    "--config",
                    json.dumps(cfg),
                    "--metrics",
                    json.dumps({"branin": 0.4}),
                ]
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["result"]["status"], "observed")

    def test_observe_unsubmitted_returns_error_envelope(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)  # all observed, nothing in flight
            res = dispatch(
                [
                    "observe",
                    "--state",
                    state,
                    "--config",
                    json.dumps({"x1": 1.0, "x2": 2.0}),
                    "--metrics",
                    json.dumps({"branin": 0.4}),
                ]
            )
            self.assertFalse(res["ok"])
            self.assertIn("error", res)

    def test_suggest_without_data_returns_sobol(self) -> None:
        # warm-up: no observations yet → Sobol space-filling point, not an error
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            _create_branin(state)
            res = dispatch(["suggest", "--state", state])
            self.assertTrue(res["ok"])
            self.assertEqual(res["result"][0]["acqf"], "sobol")

    def test_suggest_acqf_override_is_not_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)

            res = dispatch(
                ["suggest", "--state", state, "--acqf", "ucb", "--beta", "0"]
            )
            status = dispatch(["status", "--state", state])

            self.assertTrue(res["ok"], res.get("error"))
            self.assertEqual(res["result"][0]["acqf"], "ucb")
            self.assertEqual(status["result"]["acqf"], "lognei")

    def test_suggest_around_accepts_acqf_override(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)

            res = dispatch(["suggest", "--state", state, "--around", "--acqf", "sobol"])

            self.assertTrue(res["ok"], res.get("error"))
            self.assertEqual(res["result"][0]["acqf"], "sobol")

    def test_suggest_beta_requires_ucb_override(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)

            res = dispatch(
                [
                    "suggest",
                    "--state",
                    state,
                    "--acqf",
                    "lognei",
                    "--beta",
                    "1",
                ]
            )

            self.assertFalse(res["ok"])
            self.assertIn("requires --acqf ucb", res["error"])

    def test_suggest_with_bounds_restricts_and_stays_pure(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            res = dispatch(
                ["suggest", "--state", state, "--bounds", json.dumps({"x1": [-5, 0]})]
            )
            self.assertTrue(res["ok"])
            self.assertLessEqual(res["result"][0]["config"]["x1"], 0.0 + 1e-6)
            # ephemeral: the persistent search box is untouched
            status = dispatch(["status", "--state", state])
            self.assertEqual(status["result"]["bounds"], {})

    def test_suggest_bounds_outside_domain_returns_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            res = dispatch(
                ["suggest", "--state", state, "--bounds", json.dumps({"x1": [-50, 0]})]
            )
            self.assertFalse(res["ok"])

    def test_suggest_around_spec_fixes_a_dim(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)  # branin space x1,x2; minimize
            res = dispatch(
                [
                    "suggest",
                    "--state",
                    state,
                    "--around",
                    json.dumps({"x1": {"fix": 2.0}, "x2": 0.2}),
                ]
            )
            self.assertTrue(res["ok"], res.get("error"))
            self.assertAlmostEqual(res["result"][0]["config"]["x1"], 2.0)

    def test_suggest_around_incumbent_restricts(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            inc = dispatch(["incumbent", "--state", state])["result"]["config"]
            res = dispatch(["suggest", "--state", state, "--around", "--radius", "0.1"])
            self.assertTrue(res["ok"])
            cfg = res["result"][0]["config"]
            # x1 domain width 15 → half-box 1.5; x2 width 15 → 1.5
            self.assertLessEqual(abs(cfg["x1"] - inc["x1"]), 1.5 + 1e-6)
            self.assertLessEqual(abs(cfg["x2"] - inc["x2"]), 1.5 + 1e-6)


class IncumbentStatusTest(unittest.TestCase):
    def test_incumbent_is_best_observed(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            res = dispatch(["incumbent", "--state", state])
            self.assertTrue(res["ok"], res.get("error"))
            self.assertAlmostEqual(res["result"]["metrics"]["branin"], 0.5)

    def test_incumbent_in_bounds_restricts_to_active_box(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)  # minimize; all-time best 0.5 at x1=-3
            dispatch(
                [
                    "set-bounds",
                    "--state",
                    state,
                    "--bounds",
                    json.dumps({"x1": [2, 10]}),
                ]
            )
            all_time = dispatch(["incumbent", "--state", state])
            self.assertAlmostEqual(all_time["result"]["metrics"]["branin"], 0.5)
            boxed = dispatch(["incumbent", "--state", state, "--in-bounds"])
            self.assertTrue(boxed["ok"])
            self.assertAlmostEqual(boxed["result"]["metrics"]["branin"], 0.9)
            self.assertGreaterEqual(boxed["result"]["config"]["x1"], 2.0)

    def test_status_reports_trial_counts(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            res = dispatch(["status", "--state", state])
            self.assertTrue(res["ok"])
            self.assertEqual(res["result"]["observed"], 5)


class MutatorCommandTest(unittest.TestCase):
    def test_set_acqf_persists(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            res = dispatch(
                ["set-acqf", "--state", state, "--acqf", "ucb", "--beta", "1.0"]
            )
            self.assertTrue(res["ok"])
            status = dispatch(["status", "--state", state])
            self.assertEqual(status["result"]["acqf"], "ucb")

    def test_set_acqf_sobol_makes_suggest_explore(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)  # 5 observed, past warm-up
            dispatch(["set-acqf", "--state", state, "--acqf", "sobol"])
            res = dispatch(["suggest", "--state", state])
            self.assertTrue(res["ok"])
            self.assertEqual(res["result"][0]["acqf"], "sobol")


class TrackedMetricsKernelCommandTest(unittest.TestCase):
    def _create_with_duration(self, directory: str, *, kernel: object = None) -> str:
        state = str(Path(directory) / "state.json")
        argv = [
            "create",
            "--state",
            state,
            "--space",
            _BRANIN_SPACE,
            "--objectives",
            _BRANIN_OBJECTIVES,
            "--tracked-metrics",
            json.dumps(["duration"]),
        ]
        if kernel is not None:
            argv.extend(["--kernel", json.dumps(kernel)])
        created = dispatch(argv)
        self.assertTrue(created["ok"], created.get("error"))
        return state

    def test_set_tracked_metrics_is_idempotent_and_persists(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            _create_branin(state)

            first = dispatch(
                [
                    "set-tracked-metrics",
                    "--state",
                    state,
                    "--metrics",
                    json.dumps(["duration", "memory"]),
                ]
            )
            second = dispatch(
                [
                    "set-tracked-metrics",
                    "--state",
                    state,
                    "--metrics",
                    json.dumps(["duration", "memory"]),
                ]
            )

            self.assertTrue(first["ok"], first.get("error"))
            self.assertTrue(first["result"]["changed"])
            self.assertFalse(second["result"]["changed"])
            self.assertEqual(load(state).config.tracked_metrics, ["duration", "memory"])

    def test_set_kernel_scoped_override_and_removal_persist(self) -> None:
        default = {
            "kernel": "matern",
            "nu": 2.5,
            "dimensions": ["x1", "x2"],
        }
        override = {"kernel": "rbf", "dimensions": ["x1"]}
        with tempfile.TemporaryDirectory() as d:
            state = self._create_with_duration(d, kernel=default)
            set_result = dispatch(
                [
                    "set-kernel",
                    "--state",
                    state,
                    "--outcome",
                    "duration",
                    "--kernel",
                    json.dumps(override),
                ]
            )

            self.assertTrue(set_result["ok"], set_result.get("error"))
            self.assertTrue(set_result["result"]["changed"])
            self.assertTrue(set_result["result"]["saved"])
            self.assertEqual(
                load(state).kernel_status(outcome="duration"),
                {
                    "outcome": "duration",
                    "source": "override",
                    "kernel": override,
                },
            )

            remove_result = dispatch(
                [
                    "set-kernel",
                    "--state",
                    state,
                    "--outcome",
                    "duration",
                    "--kernel",
                    "null",
                ]
            )

            self.assertTrue(remove_result["ok"], remove_result.get("error"))
            self.assertTrue(remove_result["result"]["changed"])
            self.assertEqual(
                load(state).kernel_status(outcome="duration"),
                {
                    "outcome": "duration",
                    "source": "default",
                    "kernel": default,
                },
            )

    def test_set_kernel_dry_run_does_not_persist(self) -> None:
        expression = {"kernel": "rbf", "dimensions": ["x1"]}
        with tempfile.TemporaryDirectory() as d:
            state = self._create_with_duration(d)
            result = dispatch(
                [
                    "set-kernel",
                    "--state",
                    state,
                    "--kernel",
                    json.dumps(expression),
                    "--dry-run",
                ]
            )

            self.assertTrue(result["ok"], result.get("error"))
            self.assertTrue(result["result"]["changed"])
            self.assertFalse(result["result"]["saved"])
            self.assertIsNone(load(state).kernel_status()["default"])

    def test_predict_can_select_only_tracked_metric(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = self._create_with_duration(d)
            for config, branin, duration in [
                ({"x1": -3.0, "x2": 12.0}, 0.5, 8.0),
                ({"x1": 3.0, "x2": 2.0}, 1.2, 20.0),
            ]:
                observed = _record_observation(
                    state,
                    config,
                    {"branin": branin, "duration": duration},
                )
                self.assertTrue(observed["ok"], observed.get("error"))

            predicted = dispatch(
                [
                    "predict",
                    "--state",
                    state,
                    "--configs",
                    json.dumps([{"x1": 0.0, "x2": 5.0}]),
                    "--metrics",
                    json.dumps(["duration"]),
                ]
            )

            self.assertTrue(predicted["ok"], predicted.get("error"))
            self.assertEqual(set(predicted["result"][0]["mean"]), {"duration"})
            self.assertEqual(set(predicted["result"][0]["variance"]), {"duration"})

    def test_invalid_kernel_has_stable_error_code(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = self._create_with_duration(d)
            result = dispatch(
                [
                    "set-kernel",
                    "--state",
                    state,
                    "--kernel",
                    json.dumps(
                        {"kernel": "matern", "dimensions": ["unknown_dimension"]}
                    ),
                ]
            )

            self.assertFalse(result["ok"])
            self.assertEqual(result["error_code"], "invalid_value")
            self.assertIn("unknown dimensions", result["error"])
            self.assertIsNone(load(state).kernel_status()["default"])


def _seeded_multi_state(d: str) -> str:
    """A branin study seeded with TWO metrics per trial (branin + cost), ready to
    promote to multi-objective."""
    state = str(Path(d) / "state.json")
    _create_branin(state)
    for x1, x2, branin, cost in [
        (-3.0, 12.0, 0.5, 9.0),
        (3.0, 2.0, 1.2, 2.0),
        (9.0, 2.5, 0.9, 7.0),
        (0.0, 5.0, 30.0, 1.0),
        (5.0, 10.0, 5.0, 5.0),
    ]:
        _record_observation(
            state,
            {"x1": x1, "x2": x2},
            {"branin": branin, "cost": cost},
        )
    return state


class SetObjectivesTest(unittest.TestCase):
    def test_set_objectives_enters_moo(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_multi_state(d)
            res = dispatch(
                [
                    "set-objectives",
                    "--state",
                    state,
                    "--objectives",
                    json.dumps({"branin": "minimize", "cost": "minimize"}),
                ]
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["result"]["is_moo"])
            self.assertEqual(len(res["result"]["objectives"]), 2)

    def test_set_and_clear_reference_point(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_multi_state(d)
            dispatch(
                [
                    "set-objectives",
                    "--state",
                    state,
                    "--objectives",
                    json.dumps({"branin": "minimize", "cost": "minimize"}),
                ]
            )
            set_result = dispatch(
                [
                    "set-reference-point",
                    "--state",
                    state,
                    "--reference-point",
                    json.dumps({"branin": 100.0, "cost": 20.0}),
                ]
            )
            self.assertTrue(set_result["ok"], set_result.get("error"))
            self.assertEqual(
                set_result["result"]["reference_point"],
                {"branin": 100.0, "cost": 20.0},
            )
            clear_result = dispatch(
                [
                    "set-reference-point",
                    "--state",
                    state,
                    "--reference-point",
                    "null",
                ]
            )
            self.assertTrue(clear_result["ok"], clear_result.get("error"))
            self.assertIsNone(clear_result["result"]["reference_point"])

    def test_pareto_returns_front(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_multi_state(d)
            dispatch(
                [
                    "set-objectives",
                    "--state",
                    state,
                    "--objectives",
                    json.dumps({"branin": "minimize", "cost": "minimize"}),
                ]
            )
            res = dispatch(["pareto", "--state", state])
            self.assertTrue(res["ok"])
            self.assertIsInstance(res["result"], list)
            self.assertGreater(len(res["result"]), 0)
            for t in res["result"]:
                self.assertIn("metrics", t)


class SetConstraintsTest(unittest.TestCase):
    def test_set_constraints_persists(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_multi_state(d)
            res = dispatch(
                [
                    "set-constraints",
                    "--state",
                    state,
                    "--constraints",
                    json.dumps([{"metric": "cost", "upper": 6.0}]),
                ]
            )
            self.assertTrue(res["ok"])
            self.assertEqual(len(res["result"]["constraints"]), 1)


class ScoreTest(unittest.TestCase):
    def test_predict_accepts_one_config_and_preserves_array_result(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            res = dispatch(
                [
                    "predict",
                    "--state",
                    state,
                    "--config",
                    json.dumps({"x1": -3.0, "x2": 12.0}),
                ]
            )

            self.assertTrue(res["ok"], res.get("error"))
            self.assertEqual(len(res["result"]), 1)
            self.assertIn("branin", res["result"][0]["mean"])

    def test_score_accepts_one_config_and_preserves_array_result(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            res = dispatch(
                [
                    "score",
                    "--state",
                    state,
                    "--config",
                    json.dumps({"x1": -3.0, "x2": 12.0}),
                    "--acqf",
                    "logei",
                ]
            )

            self.assertTrue(res["ok"], res.get("error"))
            self.assertEqual(len(res["result"]), 1)
            self.assertIn("logei", res["result"][0])

    def test_score_returns_acqf_values(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            res = dispatch(
                [
                    "score",
                    "--state",
                    state,
                    "--configs",
                    json.dumps([{"x1": -3.0, "x2": 12.0}, {"x1": 3.0, "x2": 2.0}]),
                    "--acqf",
                    "logei,ucb,qpi",
                ]
            )
            self.assertTrue(res["ok"])
            self.assertEqual(len(res["result"]), 2)
            self.assertIn("logei", res["result"][0])
            self.assertIn("ucb", res["result"][0])
            self.assertGreaterEqual(res["result"][0]["qpi"], 0.0)
            self.assertLessEqual(res["result"][0]["qpi"], 1.0)

    def test_query_inputs_reject_wrong_json_shapes(self) -> None:
        cases = (
            ("--config", "[]", "--config must be a JSON object"),
            (
                "--configs",
                "{}",
                "--configs must be a non-empty JSON array of configuration objects",
            ),
            ("--configs", "[1]", "--configs[0] must be a JSON object"),
        )
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            for command in ("predict", "score"):
                for flag, value, expected in cases:
                    with self.subTest(command=command, flag=flag, value=value):
                        res = dispatch([command, "--state", state, flag, value])

                        self.assertFalse(res["ok"])
                        self.assertEqual(res["error_code"], "invalid_value")
                        self.assertIn(expected, res["error"])


class TrialsTest(unittest.TestCase):
    def test_trials_dumps_full_log(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)  # 5 observed trials
            res = dispatch(["trials", "--state", state])
            self.assertTrue(res["ok"])
            self.assertEqual(len(res["result"]), 5)
            self.assertIn("config", res["result"][0])
            self.assertIn("metrics", res["result"][0])
            self.assertIn("status", res["result"][0])


class DiagnosticsTest(unittest.TestCase):
    def test_diagnostics_returns_report(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            res = dispatch(["diagnostics", "--state", state])
            self.assertTrue(res["ok"])
            self.assertIn("cv_r2", res["result"])
            self.assertIn("sensitivity", res["result"])


class UnknownCommandTest(unittest.TestCase):
    def test_unknown_command_errors(self) -> None:
        res = dispatch(["frobnicate"])
        self.assertFalse(res["ok"])


class ArgumentValidationTest(unittest.TestCase):
    def test_missing_required_argument_surfaces_parser_message(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "study.json")
            res = dispatch(["submit", "--state", state])

        self.assertFalse(res["ok"])
        self.assertEqual(res["error_code"], "invalid_arguments")
        self.assertIn("the following arguments are required: --config", res["error"])

    def test_unrecognized_argument_surfaces_parser_message(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "study.json")
            res = dispatch(
                [
                    "status",
                    "--state",
                    state,
                    "--unknown-option",
                ]
            )

        self.assertFalse(res["ok"])
        self.assertEqual(res["error_code"], "invalid_arguments")
        self.assertIn("unrecognized arguments: --unknown-option", res["error"])


class CommandRegistryDispatchTest(unittest.TestCase):
    def test_every_command_spec_resolves_to_its_named_handler(self) -> None:
        resolved = [resolve_command_handler(spec) for spec in COMMAND_SPECS]

        self.assertEqual(len(COMMAND_SPECS), len(resolved))
        for spec, handler in zip(COMMAND_SPECS, resolved):
            module_name, attribute_name = spec.handler.split(":", 1)
            with self.subTest(command=spec.name):
                self.assertEqual(handler.__module__, module_name)
                self.assertEqual(handler.__name__, attribute_name)

    def test_non_callable_handler_reports_the_invalid_spec(self) -> None:
        spec = replace(
            COMMAND_SPECS[0],
            handler="lenz.adapters.cli:json",
        )

        with self.assertRaises(CommandHandlerResolutionError) as context:
            resolve_command_handler(spec)

        self.assertIn("command 'create'", str(context.exception))
        self.assertIn("is not callable", str(context.exception))

    def test_dispatch_visibility_matches_registry(self) -> None:
        for no_surrogate in (False, True):
            with (
                self.subTest(no_surrogate=no_surrogate),
                patch.dict(os.environ, {}, clear=False),
            ):
                if no_surrogate:
                    os.environ["LENZ_NOSURROGATE"] = "1"
                else:
                    os.environ.pop("LENZ_NOSURROGATE", None)
                result = dispatch(["frobnicate"])

                self.assertEqual(result["error_code"], "unknown_command")
                self.assertEqual(
                    result["details"]["available"],
                    [spec.name for spec in visible_command_specs(no_surrogate)],
                )

    def test_no_surrogate_mode_disables_every_hidden_registry_command(self) -> None:
        visible = {spec.name for spec in visible_command_specs(True)}
        hidden = [spec.name for spec in COMMAND_SPECS if spec.name not in visible]

        with patch.dict(os.environ, {"LENZ_NOSURROGATE": "1"}):
            for command in hidden:
                with self.subTest(command=command):
                    result = dispatch([command])
                    self.assertEqual(result["error_code"], "command_disabled")


class AroundShapeTest(unittest.TestCase):
    def test_ellipsoid_shape_runs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            res = dispatch(
                ["suggest", "--state", state, "--around", "--around-shape", "ellipsoid"]
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(len(res["result"]), 1)

    def test_default_around_shape_is_box(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            res = dispatch(["suggest", "--state", state, "--around"])
            self.assertTrue(res["ok"], res)

    def test_invalid_shape_errors(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = _seeded_state(d)
            res = dispatch(
                ["suggest", "--state", state, "--around", "--around-shape", "blob"]
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["error_code"], "invalid_arguments")
            self.assertIn("invalid choice: 'blob'", res["error"])
