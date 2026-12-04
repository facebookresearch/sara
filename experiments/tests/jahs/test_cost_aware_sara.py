# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Tests for the cost-aware SARA task contract."""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from unittest import mock

from lenz_bench.jahs.run_cost_aware_sara import (
    FeedbackMetrics,
    method_name,
    problem_name,
    render_task,
    run_sara,
    run_stem,
    runtime_history_source,
    TaskContext,
    training_source,
)
from lenz_bench.jahs.training import CostVisibility, TrainingResult, TrainingSpec


class _EmptyEvaluator:
    def evaluate(self, config: Mapping[str, object], epoch: int) -> TrainingResult:
        raise AssertionError(f"unexpected evaluation at epoch {epoch}: {config}")

    def close(self) -> None:
        pass


def _task(
    visibility: CostVisibility,
    task_context: TaskContext = TaskContext.SOURCE,
) -> str:
    return render_task(
        TrainingSpec(
            workers=4,
            deadline_seconds=360_000.0,
            max_launches=80,
            target_epoch=200,
            cost_visibility=visibility,
        ),
        task_context,
    )


# Runtime histories are generated locally from separately downloaded JAHS
# surrogates (not distributed); the content checks run when they are supplied.
_HISTORY = os.environ.get("LENZ_JAHS_RUNTIME_HISTORY")
_NEEDS_HISTORY = unittest.skipUnless(_HISTORY, "LENZ_JAHS_RUNTIME_HISTORY not set")


class CostAwareSaraTaskTest(unittest.TestCase):
    def test_thinking_level_is_forwarded_and_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.par"
            train.write_text("#!/bin/sh\n")
            train.chmod(0o755)
            prompt_dir = root / "prompt"
            prompt_dir.mkdir()
            (prompt_dir / "SYSTEM.md").write_text("system\n")
            (prompt_dir / "LENZ_REFERENCE.md").write_text("reference\n")
            output_dir = root / "runs"
            completed = subprocess.CompletedProcess(args=[], returncode=0)
            history = root / "history"
            history.mkdir()
            (history / "runtime_history_cifar10_128.json").write_text(
                json.dumps({"metric": "training_time_seconds", "observations": []})
            )
            with (
                mock.patch.dict(os.environ, {"LENZ_JAHS_RUNTIME_HISTORY": str(history)}),
                mock.patch(
                    "lenz_bench.jahs.run_cost_aware_sara._root",
                    return_value=root / "sandboxes",
                ),
                mock.patch(
                    "lenz_bench.jahs.run_cost_aware_sara.variant_dir",
                    return_value=output_dir,
                ),
                mock.patch(
                    "lenz_bench.jahs.run_cost_aware_sara.JahsTrainingEvaluator",
                    return_value=_EmptyEvaluator(),
                ) as evaluator,
                mock.patch(
                    "lenz_bench.jahs.run_cost_aware_sara.serve_training",
                    return_value=contextlib.nullcontext(),
                ),
                mock.patch(
                    "lenz_bench.jahs.run_cost_aware_sara.subprocess.run",
                    return_value=completed,
                ) as run,
            ):
                log = run_sara(
                    train_par=train,
                    cost_visibility=CostVisibility.SURROGATE,
                    seed=0,
                    variant="thinking-test",
                    prompt_dir=prompt_dir,
                    timeout_seconds=1.0,
                    thinking="xhigh",
                    feedback_metrics=FeedbackMetrics.OBJECTIVE_RUNTIME,
                )

            command = run.call_args.args[0]
            summary_path = (
                output_dir
                / "summaries"
                / f"{run_stem(CostVisibility.SURROGATE, 0, 'anthropic/claude-opus-4-8', feedback_metrics=FeedbackMetrics.OBJECTIVE_RUNTIME)}.json"
            )
            summary = json.loads(summary_path.read_text())

        self.assertEqual("xhigh", command[command.index("--thinking") + 1])
        self.assertEqual("xhigh", log.thinking)
        self.assertEqual("xhigh", summary["thinking"])
        evaluator.assert_called_once_with(
            task="cifar10", metrics=("runtime", "valid-acc")
        )
        self.assertEqual(["runtime", "valid-acc"], summary["official_metrics"])
        self.assertEqual("objective_runtime", summary["feedback_metrics"])
        self.assertTrue(log.method.endswith("_objective_runtime"))

    def test_restricted_feedback_task_omits_auxiliary_signals(self) -> None:
        task = render_task(
            TrainingSpec(
                workers=4,
                deadline_seconds=172_800.0,
                max_launches=80,
                cost_visibility=CostVisibility.HIDDEN,
            ),
            TaskContext.PARAMETERS_ONLY,
            FeedbackMetrics.OBJECTIVE_RUNTIME,
        )
        self.assertIn("only these two signals", task)
        self.assertIn("validation_accuracy", task)
        self.assertIn("training_time_seconds", task)
        self.assertIn("`./train quote` is unavailable", task)
        for forbidden in (
            "training_accuracy",
            "inference_latency_seconds",
            "flops_millions_per_example",
            "model_size_mb",
            "training_program.py",
            "runtime_history.json",
        ):
            self.assertNotIn(forbidden, task)

    def test_unknown_thinking_level_is_rejected_before_setup(self) -> None:
        with self.assertRaisesRegex(ValueError, "thinking must be one of"):
            run_sara(
                train_par=Path("does-not-exist"),
                cost_visibility=CostVisibility.SURROGATE,
                seed=0,
                variant="test",
                prompt_dir=Path("does-not-exist"),
                timeout_seconds=1.0,
                thinking="maximum",
            )

    @_NEEDS_HISTORY
    def test_supported_tasks_have_distinct_problem_names_and_runtime_data(self) -> None:
        expected_tasks = (
            "cifar10",
            "fashion_mnist",
            "colorectal_histology",
        )

        histories: list[str] = []
        for task in expected_tasks:
            with self.subTest(task=task):
                history = runtime_history_source(task)
                histories.append(history)
                dataset = json.loads(history)
                self.assertEqual(f"jahs_{task}_cost", problem_name(task))
                self.assertEqual(1, dataset["version"])
                self.assertEqual("training_time_seconds", dataset["metric"])
                self.assertEqual(128, len(dataset["observations"]))
                for observation in dataset["observations"]:
                    self.assertTrue(math.isfinite(observation["value"]))
                    self.assertGreater(observation["value"], 0.0)
                    self.assertNotIn("validation_accuracy", observation)

        self.assertEqual(3, len(set(histories)))
        self.assertEqual(
            runtime_history_source("cifar10"),
            runtime_history_source(),
        )

    def test_run_stem_keeps_cifar_default_and_separates_other_tasks(self) -> None:
        self.assertEqual(
            "jahs_cifar10_cost__sara_cost_surrogate__anthropic-claude-opus-4-8__seed3",
            run_stem(
                CostVisibility.SURROGATE,
                3,
                "anthropic/claude-opus-4-8",
            ),
        )
        self.assertEqual(
            "jahs_fashion_mnist_cost__sara_cost_hidden__model__seed7",
            run_stem(CostVisibility.HIDDEN, 7, "model", "fashion_mnist"),
        )
        self.assertEqual(
            "jahs_cifar10_cost__sara_cost_surrogate_parameters_only__"
            "anthropic-claude-opus-4-8__seed3",
            run_stem(
                CostVisibility.SURROGATE,
                3,
                "anthropic/claude-opus-4-8",
                task_context=TaskContext.PARAMETERS_ONLY,
            ),
        )
        self.assertEqual(
            "sara_cost_surrogate_parameters_only",
            method_name(CostVisibility.SURROGATE, TaskContext.PARAMETERS_ONLY),
        )

    def test_unknown_task_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown JAHS task"):
            runtime_history_source("unknown")

    def test_task_is_anonymous_and_lists_all_signals(self) -> None:
        task = _task(CostVisibility.KNOWN)

        self.assertNotIn("JAHS", task)
        self.assertNotIn("CIFAR", task)
        self.assertIn("all 200 epochs", task)
        self.assertIn("4 parallel workers", task)
        self.assertIn("360000-second simulated training deadline", task)
        self.assertIn("explicitly allowed to read", task)
        self.assertIn("verbatim at full precision", task)
        self.assertIn("do not wait for all jobs in a wave", task)
        self.assertIn("immediately launch replacements", task)
        self.assertIn("time_remaining_seconds", task)
        for metric in (
            "validation_accuracy",
            "training_accuracy",
            "training_time_seconds",
            "inference_latency_seconds",
            "flops_millions_per_example",
            "model_size_mb",
        ):
            self.assertIn(metric, task)
        self.assertNotIn("test_accuracy", task)
        self.assertIn("all six signals", task)

        source = training_source()
        self.assertIn("ConvBN3x3", source)
        self.assertIn("cosine annealing", source)
        for forbidden in ("jahs", "cifar", "surrogate", "benchmark"):
            self.assertNotIn(forbidden, source.lower())

    def test_cost_disclosure_changes_only_the_runtime_instruction(self) -> None:
        known = _task(CostVisibility.KNOWN)
        hidden = _task(CostVisibility.HIDDEN)

        self.assertIn("may call `./train quote", known)
        self.assertIn("predicted epoch-200 training time", known)
        self.assertIn("Training time is unknown before launch", hidden)
        self.assertIn("`./train quote` is unavailable", hidden)

    @_NEEDS_HISTORY
    def test_surrogate_cost_uses_runtime_only_initial_data(self) -> None:
        task = _task(CostVisibility.SURROGATE)
        dataset = json.loads(runtime_history_source("cifar10"))
        observations = dataset["observations"]

        self.assertIn("runtime_history.json", task)
        self.assertIn("`training_time_seconds` metric", task)
        self.assertIn("same search space", task)
        self.assertIn("load these observations into your Lenz state", task)
        self.assertNotIn("--tracked-metrics", task)
        self.assertNotIn("--initial-dataset", task)
        self.assertNotIn("lenz predict", task)
        self.assertEqual(1, dataset["version"])
        self.assertEqual("training_time_seconds", dataset["metric"])
        self.assertEqual(128, len(observations))
        for observation in observations:
            self.assertEqual(
                {
                    "Activation",
                    "LearningRate",
                    "N",
                    "Op1",
                    "Op2",
                    "Op3",
                    "Op4",
                    "Op5",
                    "Op6",
                    "Resolution",
                    "TrivialAugment",
                    "W",
                    "WeightDecay",
                },
                set(observation["config"]),
            )
            self.assertTrue(math.isfinite(observation["value"]))
            self.assertGreater(observation["value"], 0.0)
            self.assertNotIn("validation_accuracy", observation)

    def test_parameters_only_context_hides_source_but_keeps_parameter_semantics(
        self,
    ) -> None:
        task = _task(CostVisibility.SURROGATE, TaskContext.PARAMETERS_ONLY)

        self.assertIn("black-box study", task)
        self.assertIn("only model information", task)
        self.assertIn("runtime_history.json", task)
        self.assertNotIn("image-classification", task)
        for semantic_description in (
            "number of repeated cells",
            "base channel width",
            "input-resolution multiplier",
            "ReLU",
            "Hardswish",
            "Mish",
            "SGD",
        ):
            self.assertIn(semantic_description, task)
        self.assertNotIn("training_program.py", task)
