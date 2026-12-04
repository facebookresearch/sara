# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for lenz.frame.Frame — the live session under the
suggest/submit/resolve contract. Plus the on-the-fly mutators, the model
cache (design R3), constraints, and multi-objective."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
from lenz.frame import Frame
from lenz.space import Space
from lenz.types import (
    Choice,
    Config,
    Constraint,
    FAILED,
    FAILURE_KIND_CRASH,
    FAILURE_KIND_OTHER,
    Metrics,
    Objective,
    OBSERVED,
    OutcomeDataset,
    OutcomeObservation,
    Range,
    Shelf,
    SUBMITTED,
    WITHDRAWN,
)


def _space() -> Space:
    return Space({"x": Range(0.0, 1.0), "y": Range(0.0, 1.0)})


def _outcome_dataset(
    points: list[tuple[dict[str, float], float]], source: str = "seed"
) -> OutcomeDataset:
    return OutcomeDataset(
        observations=[
            OutcomeObservation(config=config, value=value, source=f"{source}:{i}")
            for i, (config, value) in enumerate(points)
        ],
        source=source,
    )


def _submit_and_observe(
    frame: Frame,
    config: Config,
    metrics: Metrics,
) -> None:
    frame.submit(config)
    frame.observe(config, metrics)


def _seed(frame: Frame, n: int = 5) -> None:
    pts = [(0.1, 0.1), (0.9, 0.8), (0.3, 0.6), (0.7, 0.2), (0.5, 0.5)][:n]
    for x, y in pts:
        _submit_and_observe(
            frame,
            {"x": x, "y": y},
            {"objective": x + y},
        )


def _stepped_space(step: float | None = None) -> Space:
    # a continuous dim + a discrete (int) dim; the int dim is what bounds overrides
    # used to break on (its grid didn't shrink with the box).
    return Space({"x": Range(0.0, 1.0), "k": Range(0.0, 100.0, step=step, type="int")})


def _seed_stepped(frame: Frame, n: int = 5) -> None:
    pts = [(0.1, 20), (0.9, 80), (0.3, 40), (0.7, 60), (0.5, 20)][:n]
    for x, k in pts:
        _submit_and_observe(
            frame,
            {"x": x, "k": k},
            {"objective": x + k / 100.0},
        )


class SubmitObserveTest(unittest.TestCase):
    def test_invalid_submission_leaves_trials_and_ids_unchanged(self) -> None:
        space = Space({"x": Range(0.0, 1.0), "k": Range(1, 3, type="int"),
                       "kind": Choice(["a", "b"])})
        valid = {"x": 0.5, "k": 2, "kind": "a"}
        invalid = [
            {"config": valid, "acqf": "sobol"},
            {"x": 0.5}, {**valid, "extra": 1},
            {**valid, "x": float("nan")}, {**valid, "x": float("inf")},
            {**valid, "x": 1.1}, {**valid, "x": "0.5"},
            {**valid, "x": True}, {**valid, "k": 1.5},
            {**valid, "kind": "c"}, [valid],
        ]
        for config in invalid:
            with self.subTest(config=config):
                frame = Frame(space)
                with self.assertRaises(ValueError):
                    frame.submit(config)
                self.assertEqual(frame.trials, [])
                self.assertEqual(frame.events, [])
                trial = frame.submit(valid)
                self.assertEqual(trial.trial_id, Frame(space).submit(valid).trial_id)

    def test_submit_accepts_original_domain_outside_active_search_box(self) -> None:
        frame = Frame(_space())
        frame.set_bounds({"x": [0.4, 0.6]})
        self.assertEqual(frame.submit({"x": 0.0, "y": 1.0}).status, SUBMITTED)

    def test_submit_is_in_flight_with_empty_metrics(self) -> None:
        frame = Frame(_space())
        trial = frame.submit({"x": 0.2, "y": 0.3})

        self.assertEqual(trial.status, SUBMITTED)
        self.assertFalse(hasattr(trial, "source"))
        self.assertEqual(trial.metrics, {})
        self.assertEqual(frame._submitted_trials(), [trial])

    def test_observe_resolves_submitted_by_config(self) -> None:
        frame = Frame(_space())
        config = {"x": 0.4, "y": 0.6}
        frame.submit(config)
        trial = frame.observe(config, {"objective": 1.0})
        self.assertEqual(trial.status, OBSERVED)
        self.assertEqual(trial.metrics["objective"], 1.0)
        self.assertEqual(frame._submitted_trials(), [])  # no longer in flight

    def test_observe_unsubmitted_config_raises(self) -> None:
        frame = Frame(_space())
        _seed(frame)  # all OBSERVED (warm) — nothing submitted/in-flight
        with self.assertRaises(ValueError):
            frame.observe({"x": 0.5, "y": 0.5}, {"objective": 1.0})

    def test_observe_error_reports_outstanding_configs(self) -> None:
        frame = Frame(_space())
        frame.submit({"x": 0.1, "y": 0.1})
        with self.assertRaises(ValueError) as cm:
            frame.observe({"x": 0.9, "y": 0.9}, {"objective": 1.0})
        msg = str(cm.exception)
        self.assertIn("observe: config", msg)
        self.assertIn("matches no submitted point", msg)
        self.assertIn("Outstanding submitted configs", msg)

    def test_observe_matches_the_right_submitted_among_many(self) -> None:
        frame = Frame(_space())
        a, b = {"x": 0.2, "y": 0.2}, {"x": 0.8, "y": 0.8}
        frame.submit(a)
        frame.submit(b)
        frame.observe(b, {"objective": 1.6})
        # a is still in flight; b resolved
        flight = frame._submitted_trials()
        self.assertEqual(len(flight), 1)
        self.assertEqual(flight[0].config, a)

    def test_observe_with_renamed_objective_key_raises(self) -> None:
        frame = Frame(_space())
        config = {"x": 0.4, "y": 0.6}
        frame.submit(config)
        with self.assertRaises(ValueError) as cm:
            frame.observe(config, {"log_objective": 1.0})
        self.assertIn("objective", str(cm.exception))
        self.assertIn("log_objective", str(cm.exception))
        self.assertEqual(frame.trials[0].status, SUBMITTED)

    def test_observe_missing_constraint_metric_raises(self) -> None:
        frame = Frame(_space(), Shelf(constraints=[Constraint("latency", upper=1.0)]))
        config = {"x": 0.1, "y": 0.1}
        frame.submit(config)
        with self.assertRaises(ValueError):
            frame.observe(config, {"objective": 0.5})

    def test_fail_resolves_submitted(self) -> None:
        frame = Frame(_space())
        config = {"x": 0.2, "y": 0.3}
        frame.submit(config)

        trial = frame.fail(config)

        self.assertEqual(trial.status, FAILED)
        self.assertEqual(trial.metrics, {})
        self.assertEqual(trial.failure_kind, FAILURE_KIND_OTHER)
        self.assertEqual(frame._submitted_trials(), [])
        self.assertEqual(frame._fittable_count(), 0)

    def test_fail_records_configuration_dependent_crash(self) -> None:
        frame = Frame(_space())
        config = {"x": 0.2, "y": 0.3}
        frame.submit(config)

        trial = frame.fail(config, kind=FAILURE_KIND_CRASH)

        self.assertEqual(trial.failure_kind, FAILURE_KIND_CRASH)
        self.assertEqual(frame._fittable_count(), 0)

    def test_fail_rejects_unknown_failure_kind(self) -> None:
        frame = Frame(_space())
        config = {"x": 0.2, "y": 0.3}
        frame.submit(config)

        with self.assertRaisesRegex(ValueError, "failure kind"):
            frame.fail(config, kind="unknown")

        self.assertEqual(frame.trials[0].status, SUBMITTED)

    def test_fail_unsubmitted_config_has_factual_error(self) -> None:
        frame = Frame(_space())
        outstanding = {"x": 0.1, "y": 0.1}
        frame.submit(outstanding)

        with self.assertRaises(ValueError) as cm:
            frame.fail({"x": 0.9, "y": 0.9})

        message = str(cm.exception)
        self.assertIn("fail: config", message)
        self.assertIn("matches no submitted point", message)
        self.assertIn("Outstanding submitted configs", message)
        self.assertIn(str(outstanding), message)

    def test_withdraw_resolves_trial_id_and_preserves_record(self) -> None:
        frame = Frame(_space())
        config = {"x": 0.2, "y": 0.3}
        submitted = frame.submit(config)

        withdrawn = frame.withdraw(submitted.trial_id)

        self.assertIs(withdrawn, submitted)
        self.assertEqual(withdrawn.status, WITHDRAWN)
        self.assertEqual(withdrawn.config, config)
        self.assertEqual(withdrawn.metrics, {})
        self.assertEqual(frame.trials, [withdrawn])
        self.assertEqual(frame._submitted_trials(), [])
        self.assertIsNone(frame._pending_x())
        self.assertEqual(frame._fittable_count(), 0)

    def test_withdraw_targets_one_of_duplicate_submitted_configs(self) -> None:
        frame = Frame(_space())
        config = {"x": 0.2, "y": 0.3}
        first = frame.submit(config)
        second = frame.submit(config)

        frame.withdraw(first.trial_id)

        self.assertEqual(first.status, WITHDRAWN)
        self.assertEqual(frame._submitted_trials(), [second])

    def test_withdraw_unknown_trial_id_has_factual_error(self) -> None:
        frame = Frame(_space())
        submitted = frame.submit({"x": 0.2, "y": 0.3})

        with self.assertRaisesRegex(
            ValueError, "trial_id 'trial_missing' was not found"
        ):
            frame.withdraw("trial_missing")

        self.assertEqual(submitted.status, SUBMITTED)

    def test_withdraw_rejects_terminal_trials(self) -> None:
        for terminal in (OBSERVED, FAILED, WITHDRAWN):
            with self.subTest(terminal=terminal):
                frame = Frame(_space())
                config = {"x": 0.2, "y": 0.3}
                submitted = frame.submit(config)
                if terminal == OBSERVED:
                    frame.observe(config, {"objective": 0.5})
                elif terminal == FAILED:
                    frame.fail(config)
                else:
                    frame.withdraw(submitted.trial_id)

                with self.assertRaisesRegex(ValueError, "only submitted trials"):
                    frame.withdraw(submitted.trial_id)

                self.assertEqual(submitted.status, terminal)


class InitialDatasetTest(unittest.TestCase):
    def test_initial_dataset_is_not_a_trial_or_incumbent(self) -> None:
        frame = Frame(
            Space({"x": Range(0.0, 1.0)}),
            Shelf(
                objectives=[Objective("loss", minimize=True)],
                constraints=[Constraint("flops", upper=0.5)],
            ),
            initial_datasets={
                "flops": _outcome_dataset([({"x": 0.1}, 0.1), ({"x": 0.9}, 0.9)])
            },
        )

        self.assertEqual(frame.trials, [])
        self.assertEqual(len(frame.initial_datasets["flops"].observations), 2)
        with self.assertRaises(ValueError):
            frame.incumbent()
        self.assertEqual(frame.pareto_front(), [])

    def test_initial_objective_dataset_does_not_advance_sobol(self) -> None:
        space = Space({"x": Range(0.0, 1.0)})
        shelf = Shelf(objectives=[Objective("loss", minimize=True)], n_init=3)
        cold = Frame(space, shelf)
        seeded = Frame(
            space,
            Shelf(objectives=[Objective("loss", minimize=True)], n_init=3),
            initial_datasets={
                "loss": _outcome_dataset(
                    [({"x": 0.2}, 3.0), ({"x": 0.5}, 2.0), ({"x": 0.8}, 1.0)]
                )
            },
        )

        expected = [s.config for s in cold.suggest(q=3)]
        actual = [s.config for s in seeded.suggest(q=3)]
        self.assertEqual(actual, expected)

    def test_duplicate_initial_observations_are_retained(self) -> None:
        frame = Frame(
            Space({"x": Range(0.0, 1.0)}),
            Shelf(objectives=[Objective("loss", minimize=True)]),
            initial_datasets={
                "loss": _outcome_dataset([({"x": 0.4}, 1.0), ({"x": 0.4}, 1.2)])
            },
        )

        values = [o.value for o in frame.initial_datasets["loss"].observations]
        self.assertEqual(values, [1.0, 1.2])

    def test_initial_objectives_are_not_an_empirical_pareto_front(self) -> None:
        observations = [({"x": 0.2}, 1.0), ({"x": 0.8}, 0.5)]
        frame = Frame(
            Space({"x": Range(0.0, 1.0)}),
            Shelf(objectives=[Objective("loss", True), Objective("flops", True)]),
            initial_datasets={
                "loss": _outcome_dataset(observations),
                "flops": _outcome_dataset(observations),
            },
        )

        self.assertEqual(frame.pareto_front(), [])
        with self.assertRaises(ValueError):
            frame.incumbent()

    def test_initial_constraint_data_steers_sobol_without_collapsing_coverage(
        self,
    ) -> None:
        space = Space({"x": Range(0.0, 1.0)})
        config = Shelf(
            objectives=[Objective("loss", minimize=True)],
            constraints=[Constraint("cost", upper=0.45)],
        )
        plain = Frame(space, config)
        steered = Frame(
            space,
            Shelf(
                objectives=[Objective("loss", minimize=True)],
                constraints=[Constraint("cost", upper=0.45)],
            ),
            initial_datasets={
                "cost": _outcome_dataset(
                    [({"x": x}, x) for x in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]]
                )
            },
        )

        plain_x = [float(s.config["x"]) for s in plain.suggest(q=8)]
        steered_x = [float(s.config["x"]) for s in steered.suggest(q=8)]
        self.assertEqual(len(set(steered_x)), 8)
        self.assertGreater(max(steered_x) - min(steered_x), 0.15)
        self.assertLess(sum(steered_x) / len(steered_x), sum(plain_x) / len(plain_x))


class SuggestTest(unittest.TestCase):
    def test_suggest_is_pure_records_nothing(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        before = len(frame.trials)
        suggestion = frame.suggest(num_restarts=2, raw_samples=16)[0]
        self.assertEqual(len(frame.trials), before)  # suggest records nothing
        self.assertIsNone(suggestion.trial_id)
        self.assertEqual(suggestion.acqf, "lognei")
        self.assertGreaterEqual(suggestion.config["x"], 0.0)
        self.assertLessEqual(suggestion.config["x"], 1.0)

    def test_suggest_with_lognei(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        frame.set_acqf("lognei")
        suggestion = frame.suggest(num_restarts=2, raw_samples=16)[0]
        self.assertEqual(suggestion.acqf, "lognei")

    def test_suggest_acqf_override_is_ephemeral(self) -> None:
        frame = Frame(_space())
        _seed(frame)

        suggestion = frame.suggest(
            acqf="ucb", beta=0.0, num_restarts=2, raw_samples=16
        )[0]

        self.assertEqual(suggestion.acqf, "ucb")
        self.assertEqual(frame.config.acqf, "lognei")
        self.assertEqual(frame.config.acqf_params, {})

    def test_suggest_beta_requires_explicit_ucb(self) -> None:
        frame = Frame(_space())
        _seed(frame)

        with self.assertRaisesRegex(ValueError, "requires --acqf ucb"):
            frame.suggest(beta=1.0, num_restarts=2, raw_samples=16)
        with self.assertRaisesRegex(ValueError, "requires --acqf ucb"):
            frame.suggest(acqf="lognei", beta=1.0, num_restarts=2, raw_samples=16)

    def test_suggest_ucb_beta_must_be_finite_and_non_negative(self) -> None:
        frame = Frame(_space())
        _seed(frame)

        for beta in (-1.0, float("inf"), float("nan")):
            with self.subTest(beta=beta):
                with self.assertRaisesRegex(ValueError, "finite and non-negative"):
                    frame.suggest(acqf="ucb", beta=beta, num_restarts=2, raw_samples=16)

    def test_suggest_rejects_invalid_override_before_warmup(self) -> None:
        frame = Frame(
            _space(),
            Shelf(
                objectives=[Objective("first"), Objective("second")],
                acqf="lognehvi",
            ),
        )

        with self.assertRaisesRegex(ValueError, "multi-objective"):
            frame.suggest(acqf="ucb")

    def test_suggest_without_data_returns_sobol(self) -> None:
        # warm-up: below n_init observed, suggest emits Sobol (no model, no raise)
        frame = Frame(_space())
        s = frame.suggest()[0]
        self.assertEqual(s.acqf, "sobol")
        self.assertIsNone(s.trial_id)  # still a pure read
        self.assertEqual(len(frame.trials), 0)
        for name in ("x", "y"):
            self.assertGreaterEqual(s.config[name], 0.0)
            self.assertLessEqual(s.config[name], 1.0)

    def test_sobol_advances_with_committed_trials(self) -> None:
        frame = Frame(_space())  # dim 2 → n_init 2
        c0 = frame.suggest()[0].config
        _submit_and_observe(frame, c0, {"objective": 1.0})  # 1 observed (< n_init)
        c1 = frame.suggest()[0].config
        self.assertEqual(frame.suggest()[0].acqf, "sobol")  # still warming up
        self.assertNotEqual(c0, c1)  # the sequence advanced, no repeat

    def test_sobol_batch_is_distinct(self) -> None:
        frame = Frame(_space())
        configs = [s.config for s in frame.suggest(q=3)]
        self.assertEqual(len({tuple(sorted(c.items())) for c in configs}), 3)

    def test_sobol_is_reproducible_across_frames(self) -> None:
        # fixed seed 42 → two fresh frames propose the identical first point
        a = Frame(_space()).suggest()[0].config
        b = Frame(_space()).suggest()[0].config
        self.assertEqual(a, b)

    def test_suggest_switches_to_model_after_n_init(self) -> None:
        frame = Frame(_space())  # n_init 2
        _seed(frame, 2)
        self.assertEqual(
            frame.suggest(num_restarts=2, raw_samples=16)[0].acqf,
            "lognei",
        )

    def test_n_init_override_extends_warmup(self) -> None:
        frame = Frame(_space(), Shelf(n_init=3))
        _seed(frame, 2)  # 2 observed < 3 → still Sobol
        self.assertEqual(frame.suggest()[0].acqf, "sobol")

    def test_suggest_q_batch_returns_distinct(self) -> None:
        torch.manual_seed(0)
        frame = Frame(_space())
        _seed(frame)
        suggestions = frame.suggest(q=2, num_restarts=2, raw_samples=16)
        self.assertEqual(len(suggestions), 2)
        self.assertNotEqual(suggestions[0].config, suggestions[1].config)

    def test_submitted_points_feed_x_pending(self) -> None:
        # in-flight submits steer the next suggest (they enter X_pending); here we
        # just assert the plumbing: a submit shows up as pending input.
        frame = Frame(_space())
        _seed(frame)
        frame.submit({"x": 0.5, "y": 0.5})
        self.assertIsNotNone(frame._pending_x())
        suggestion = frame.suggest(num_restarts=2, raw_samples=16)[0]
        self.assertIn("x", suggestion.config)


class SobolAroundTest(unittest.TestCase):
    def test_sobol_around_pins_choice_at_incumbent(self) -> None:
        # warm-up (sobol) + scalar --around: the range dim gets a radius box, the
        # choice is pinned at the incumbent — the pin must survive the sobol path.
        frame = Frame(_choice_space())  # n_init 2 → 1 observed stays in warm-up
        _submit_and_observe(
            frame,
            {"x": 0.3, "c": "b"},
            {"objective": 1.0},
        )
        out = frame.suggest_around(radius=0.2, q=3)
        self.assertEqual(len(out), 3)
        for s in out:
            self.assertEqual(s.acqf, "sobol")  # still warming up
            self.assertEqual(s.config["c"], "b")  # choice pinned at the incumbent
            self.assertGreaterEqual(s.config["x"], 0.1)  # inside the radius box
            self.assertLessEqual(s.config["x"], 0.5)

    def test_sobol_around_honors_fix_and_choice_subset(self) -> None:
        frame = Frame(_choice_space())
        _submit_and_observe(
            frame,
            {"x": 0.3, "c": "b"},
            {"objective": 1.0},
        )
        out = frame.suggest_around(spec={"x": {"fix": 0.7}, "c": ["a", "c"]}, q=6)
        for s in out:
            self.assertEqual(s.acqf, "sobol")
            self.assertAlmostEqual(s.config["x"], 0.7)  # pinned value, not the box
            self.assertIn(s.config["c"], ("a", "c"))  # restricted subset, never "b"


class PredictTest(unittest.TestCase):
    def test_sparse_tracked_metric_is_optional_and_predictable(self) -> None:
        frame = Frame(_space(), Shelf(tracked_metrics=["duration"]))
        _submit_and_observe(
            frame,
            {"x": 0.1, "y": 0.2},
            {"objective": 0.3, "duration": 12.0},
        )
        _submit_and_observe(frame, {"x": 0.5, "y": 0.5}, {"objective": 1.0})
        _submit_and_observe(
            frame,
            {"x": 0.9, "y": 0.8},
            {"objective": 1.7, "duration": 20.0},
        )

        prediction = frame.predict([{"x": 0.4, "y": 0.4}], metrics=["duration"])[0]

        self.assertEqual(list(prediction.mean), ["duration"])
        self.assertEqual(list(prediction.variance), ["duration"])

    def test_tracked_metric_does_not_count_toward_or_delay_warmup(self) -> None:
        frame = Frame(_space(), Shelf(tracked_metrics=["duration"], n_init=2))
        _submit_and_observe(frame, {"x": 0.1, "y": 0.2}, {"objective": 0.3})
        _submit_and_observe(frame, {"x": 0.5, "y": 0.5}, {"objective": 1.0})

        self.assertEqual(frame._fittable_count(), 2)
        self.assertEqual(frame._multi_rows(), frame.trials)

    def test_tracking_existing_metric_uses_historical_trial_values(self) -> None:
        frame = Frame(_space())
        _submit_and_observe(
            frame,
            {"x": 0.1, "y": 0.2},
            {"objective": 0.3, "duration": 12.0},
        )
        _submit_and_observe(
            frame,
            {"x": 0.9, "y": 0.8},
            {"objective": 1.7, "duration": 20.0},
        )

        frame.set_tracked_metrics(["duration"])
        prediction = frame.predict([{"x": 0.4, "y": 0.4}], metrics=["duration"])[0]

        self.assertIn("duration", prediction.mean)
        self.assertEqual(frame.events[-1].kind, "set_tracked_metrics")

    def test_tracked_metric_promoted_to_objective_is_modeled_once(self) -> None:
        frame = Frame(_space(), Shelf(tracked_metrics=["duration"]))

        frame.set_objective("duration", minimize=True)

        self.assertEqual(frame._modeled_outcome_names(), ["duration"])

    def test_targeted_predict_rejects_unmodeled_metric(self) -> None:
        frame = Frame(_space())

        with self.assertRaisesRegex(ValueError, "not modeled.*duration"):
            frame.predict([{"x": 0.4, "y": 0.4}], metrics=["duration"])

    def test_targeted_predict_keeps_ready_constraint_feasibility(self) -> None:
        frame = Frame(
            Space({"x": Range(0.0, 1.0)}),
            Shelf(
                objectives=[Objective("loss", minimize=True)],
                constraints=[Constraint("flops", upper=0.45)],
                tracked_metrics=["duration"],
            ),
        )
        for x in [0.0, 0.3, 0.6, 0.9]:
            _submit_and_observe(
                frame,
                {"x": x},
                {"loss": 1.0 - x, "flops": x, "duration": 10.0 + x},
            )

        prediction = frame.predict([{"x": 0.2}], metrics=["duration"])[0]

        self.assertEqual(list(prediction.mean), ["duration"])
        self.assertIsNotNone(prediction.prob_feasible)

    def test_predict_uses_ready_initial_constraint_without_objective(self) -> None:
        frame = Frame(
            Space({"x": Range(0.0, 1.0)}),
            Shelf(
                objectives=[Objective("loss", minimize=True)],
                constraints=[Constraint("flops", upper=0.45)],
            ),
            initial_datasets={
                "flops": _outcome_dataset(
                    [({"x": x}, x) for x in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]]
                )
            },
        )

        predictions = frame.predict([{"x": 0.1}, {"x": 0.9}])

        self.assertEqual(list(predictions[0].mean), ["flops"])
        self.assertEqual(list(predictions[0].variance), ["flops"])
        self.assertGreater(predictions[0].prob_feasible, predictions[1].prob_feasible)

    def test_predict_omits_joint_feasibility_until_all_constraints_ready(self) -> None:
        frame = Frame(
            Space({"x": Range(0.0, 1.0)}),
            Shelf(
                objectives=[Objective("loss", minimize=True)],
                constraints=[
                    Constraint("flops", upper=0.45),
                    Constraint("latency", upper=0.5),
                ],
            ),
            initial_datasets={
                "flops": _outcome_dataset([({"x": x}, x) for x in [0.0, 0.3, 0.6, 0.9]])
            },
        )

        prediction = frame.predict([{"x": 0.4}])[0]

        self.assertEqual(list(prediction.mean), ["flops"])
        self.assertIsNone(prediction.prob_feasible)

    def test_predict_requires_one_ready_outcome(self) -> None:
        frame = Frame(_space())

        with self.assertRaisesRegex(ValueError, "insufficient.*objective"):
            frame.predict([{"x": 0.5, "y": 0.5}])

    def test_predict_returns_objective_mean_and_variance(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        preds = frame.predict([{"x": 0.9, "y": 0.9}, {"x": 0.0, "y": 0.0}])
        self.assertEqual(len(preds), 2)
        self.assertIn("objective", preds[0].mean)
        self.assertIn("objective", preds[0].variance)
        self.assertGreater(preds[0].mean["objective"], preds[1].mean["objective"])

    def test_predict_unconstrained_has_no_prob_feasible(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        preds = frame.predict([{"x": 0.5, "y": 0.5}])
        self.assertIsNone(preds[0].prob_feasible)


class ScoreTest(unittest.TestCase):
    def test_score_returns_value_per_acqf(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        out = frame.score(
            [{"x": 0.9, "y": 0.9}, {"x": 0.0, "y": 0.0}], ["logei", "ucb"]
        )
        self.assertEqual(len(out), 2)
        self.assertIn("logei", out[0])
        self.assertIn("ucb", out[0])
        self.assertIsInstance(out[0]["logei"], float)

    def test_score_defaults_to_current_acqf(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        out = frame.score([{"x": 0.5, "y": 0.5}])
        self.assertEqual(list(out[0]), ["lognei"])  # the default acqf

    def test_score_rejects_moo(self) -> None:
        frame = _moo_study()
        _seed_moo(frame)
        with self.assertRaises(ValueError):
            frame.score([{"x": 0.5, "y": 0.5}])


class IncumbentTest(unittest.TestCase):
    def test_incumbent_is_best_observed_for_maximize(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        self.assertAlmostEqual(frame.incumbent().metrics["objective"], 1.7)

    def test_incumbent_is_best_observed_for_minimize(self) -> None:
        frame = Frame(
            _space(), Shelf(objectives=[Objective("objective", minimize=True)])
        )
        _seed(frame)
        self.assertAlmostEqual(frame.incumbent().metrics["objective"], 0.2)

    def test_incumbent_in_bounds_restricts_to_active_box(self) -> None:
        # maximize objective=x+y; all-time best is (0.9, 0.8)=1.7, outside the box
        frame = Frame(_space())
        _seed(frame)
        frame.set_bounds({"x": [0.0, 0.6], "y": [0.0, 0.6]})
        self.assertEqual(frame.incumbent().config, {"x": 0.9, "y": 0.8})
        boxed = frame.incumbent(within_bounds=True)
        self.assertEqual(boxed.config, {"x": 0.5, "y": 0.5})  # best inside the box

    def test_incumbent_in_bounds_without_override_equals_all_time(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        self.assertEqual(
            frame.incumbent(within_bounds=True).config, frame.incumbent().config
        )

    def test_incumbent_in_bounds_none_inside_raises(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        frame.set_bounds({"x": [0.0, 0.05]})  # no seeded x is <= 0.05
        with self.assertRaises(ValueError):
            frame.incumbent(within_bounds=True)


class MutatorTest(unittest.TestCase):
    def test_set_bounds_restricts_search(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        frame.set_bounds({"x": [0.0, 0.2]})
        self.assertTrue(any(e.kind == "set_bounds" for e in frame.events))
        suggestion = frame.suggest(num_restarts=2, raw_samples=16)[0]
        self.assertLessEqual(suggestion.config["x"], 0.2 + 1e-6)

    def test_set_bounds_rejects_outside_original_domain(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        with self.assertRaises(ValueError):
            frame.set_bounds({"x": [0.0, 2.0]})

    def test_set_bounds_rejects_inverted_interval(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        with self.assertRaises(ValueError):
            frame.set_bounds({"x": [0.6, 0.3]})

    def test_set_acqf_changes_acqf(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        frame.set_acqf("ucb", beta=1.0)
        self.assertEqual(frame.config.acqf, "ucb")
        self.assertEqual(frame.suggest(num_restarts=2, raw_samples=16)[0].acqf, "ucb")

    def test_set_acqf_rejects_multi_objective_name(self) -> None:
        frame = Frame(_space())

        with self.assertRaisesRegex(ValueError, "single-objective studies"):
            frame.set_acqf("lognehvi")

        self.assertEqual(frame.config.acqf, "lognei")

    def test_constrained_study_rejects_unresolved_acquisition_name(self) -> None:
        frame = Frame(
            _space(),
            Shelf(constraints=[Constraint("cost", upper=1.0)]),
        )

        with self.assertRaisesRegex(ValueError, "constrained single-objective"):
            frame.set_acqf("ucb")

        self.assertEqual(frame.config.acqf, "lognei")

    def test_acqf_sobol_explores_despite_having_data(self) -> None:
        # set-acqf sobol → space-filling points even with plenty of observations
        frame = Frame(_space())
        _seed(frame)  # 5 observed, well past warm-up
        frame.set_acqf("sobol")
        s = frame.suggest()[0]
        self.assertEqual(s.acqf, "sobol")

    def test_acqf_sobol_respects_bounds(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        frame.set_acqf("sobol")
        frame.set_bounds({"x": [0.0, 0.2]})
        self.assertLessEqual(frame.suggest()[0].config["x"], 0.2 + 1e-6)

    def test_acqf_sobol_advances_and_can_revert(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        frame.set_acqf("sobol")
        c0 = frame.suggest()[0].config
        _submit_and_observe(frame, c0, {"objective": 1.0})
        c1 = frame.suggest()[0].config
        self.assertNotEqual(c0, c1)  # sequence advanced
        frame.set_acqf("logei")  # back to the model
        self.assertEqual(frame.suggest(num_restarts=2, raw_samples=16)[0].acqf, "logei")

    def test_score_with_sobol_raises(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        with self.assertRaises(ValueError):
            frame.score([{"x": 0.5, "y": 0.5}], acqfs=["sobol"])


class DiscreteBoundsTest(unittest.TestCase):
    """Bounds overrides must compose with stepped/int dims: the discrete grid is
    filtered to the box and the dim's search bounds snap to the kept levels."""

    def test_bounds_on_stepped_dim(self) -> None:
        frame = Frame(_stepped_space())  # k int [0,100], 101-level alternating path
        _seed_stepped(frame)
        s = frame.suggest(bounds={"k": [40, 80]}, num_restarts=2, raw_samples=16)[0]
        self.assertGreaterEqual(s.config["k"], 40)
        self.assertLessEqual(s.config["k"], 80)

    def test_set_bounds_on_stepped_dim(self) -> None:
        frame = Frame(_stepped_space())
        _seed_stepped(frame)
        frame.set_bounds({"k": [40, 80]})
        s = frame.suggest(num_restarts=2, raw_samples=16)[0]
        self.assertTrue(40 <= s.config["k"] <= 80)

    def test_suggest_around_on_stepped_dim(self) -> None:
        # the original failing case: scalar --around on a step-discretized dim
        frame = Frame(_stepped_space())
        _seed_stepped(frame)
        s = frame.suggest_around(radius=0.1, num_restarts=2, raw_samples=16)[0]
        self.assertIn("k", s.config)

    def test_bounds_off_grid_snaps_to_kept_levels(self) -> None:
        frame = Frame(_stepped_space(step=4.0))  # grid 0,4,8,…,100
        _seed_stepped(frame, 4)
        s = frame.suggest(bounds={"k": [10, 30]}, num_restarts=2, raw_samples=16)[0]
        self.assertIn(s.config["k"], [12, 16, 20, 24, 28])  # multiples of 4 in [10,30]

    def test_sobol_warmup_snaps_to_grid(self) -> None:
        # warm-up Sobol points land on the discrete grid, not arbitrary ints
        frame = Frame(_stepped_space(step=4.0))  # k grid 0,4,…,100
        for s in frame.suggest(q=4):  # no data → Sobol warm-up
            self.assertEqual(s.config["k"] % 4, 0)

    def test_bounds_no_grid_point_raises(self) -> None:
        frame = Frame(_stepped_space(step=10.0))  # grid 0,10,20,…
        _seed_stepped(frame, 2)
        with self.assertRaises(ValueError):
            frame.suggest(bounds={"k": [11, 19]}, num_restarts=2, raw_samples=16)


def _log_space() -> Space:
    return Space({"lr": Range(1e-4, 1e-1, log_scale=True), "x": Range(0.0, 1.0)})


def _seed_log(frame: Frame, n: int = 5) -> None:
    pts = [(1e-3, 0.2), (1e-2, 0.8), (3e-4, 0.5), (5e-2, 0.3), (8e-3, 0.6)][:n]
    for lr, x in pts:  # maximize objective=x → incumbent at (lr=1e-2, x=0.8)
        _submit_and_observe(frame, {"lr": lr, "x": x}, {"objective": x})


def _choice_space() -> Space:
    return Space({"c": Choice(["a", "b", "c"]), "x": Range(0.0, 1.0)})


def _seed_choice(frame: Frame, n: int = 5) -> None:
    pts = [("a", 0.2), ("b", 0.8), ("c", 0.5), ("a", 0.3), ("b", 0.6)][:n]
    for c, x in pts:  # maximize objective=x → incumbent at (c="b", x=0.8)
        _submit_and_observe(frame, {"c": c, "x": x}, {"objective": x})


class AroundSpecTest(unittest.TestCase):
    """suggest_around with a per-dim spec: number → radius, {"fix": v} → pin,
    list → choice subset, omitted → pin at incumbent (and scalar pins choices)."""

    def test_omitted_dim_is_pinned_at_incumbent(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        inc = frame.incumbent().config
        s = frame.suggest_around(spec={"x": 0.2}, num_restarts=2, raw_samples=16)[0]
        self.assertAlmostEqual(s.config["y"], inc["y"])  # y omitted → pinned

    def test_fix_at_explicit_value(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        s = frame.suggest_around(
            spec={"x": {"fix": 0.3}, "y": 0.2}, num_restarts=2, raw_samples=16
        )[0]
        self.assertAlmostEqual(s.config["x"], 0.3)  # pinned away from incumbent

    def test_per_dim_radius_box(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        inc = frame.incumbent().config
        s = frame.suggest_around(spec={"x": 0.1}, num_restarts=2, raw_samples=16)[0]
        self.assertLessEqual(abs(s.config["x"] - inc["x"]), 0.1 + 1e-6)

    def test_log_radius_is_log_symmetric(self) -> None:
        import math

        frame = Frame(_log_space())
        _seed_log(frame)
        inc = frame.incumbent().config  # lr = 1e-2
        s = frame.suggest_around(spec={"lr": 0.2}, num_restarts=2, raw_samples=16)[0]
        half = 0.2 * (math.log10(1e-1) - math.log10(1e-4))  # 0.6 decades
        self.assertGreaterEqual(s.config["lr"], inc["lr"] * 10 ** (-half) - 1e-9)
        self.assertLessEqual(s.config["lr"], inc["lr"] * 10 ** (half) + 1e-9)
        self.assertAlmostEqual(s.config["x"], inc["x"])  # x pinned

    def test_choice_subset(self) -> None:
        frame = Frame(_choice_space())
        _seed_choice(frame)
        s = frame.suggest_around(
            spec={"x": 0.1, "c": ["a", "b"]}, num_restarts=2, raw_samples=16
        )[0]
        self.assertIn(s.config["c"], ["a", "b"])

    def test_choice_pinned_when_omitted(self) -> None:
        frame = Frame(_choice_space())
        _seed_choice(frame)
        inc = frame.incumbent().config  # c = "b"
        s = frame.suggest_around(spec={"x": 0.1}, num_restarts=2, raw_samples=16)[0]
        self.assertEqual(s.config["c"], inc["c"])

    def test_fix_choice_at_explicit_value(self) -> None:
        frame = Frame(_choice_space())
        _seed_choice(frame)
        s = frame.suggest_around(
            spec={"c": {"fix": "a"}}, num_restarts=2, raw_samples=16
        )[0]
        self.assertEqual(s.config["c"], "a")

    def test_scalar_radius_pins_choices(self) -> None:
        frame = Frame(_choice_space())
        _seed_choice(frame)
        inc = frame.incumbent().config
        s = frame.suggest_around(radius=0.2, num_restarts=2, raw_samples=16)[0]
        self.assertEqual(s.config["c"], inc["c"])  # scalar mode pins choices

    def test_radius_on_choice_raises(self) -> None:
        frame = Frame(_choice_space())
        _seed_choice(frame)
        with self.assertRaises(ValueError):
            frame.suggest_around(spec={"c": 0.2}, num_restarts=2, raw_samples=16)


class EphemeralBoundsTest(unittest.TestCase):
    """suggest(bounds=…) and suggest_around() restrict the search box for one
    call without mutating the persistent config — suggest stays a pure read."""

    def test_suggest_with_ephemeral_bounds_restricts(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        suggestion = frame.suggest(
            bounds={"x": [0.0, 0.2]}, num_restarts=2, raw_samples=16
        )[0]
        self.assertLessEqual(suggestion.config["x"], 0.2 + 1e-6)

    def test_suggest_ephemeral_bounds_does_not_mutate_config(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        frame.suggest(bounds={"x": [0.0, 0.2]}, num_restarts=2, raw_samples=16)
        self.assertEqual(frame.config.bounds, {})  # persistent box untouched
        self.assertFalse(any(e.kind == "set_bounds" for e in frame.events))

    def test_suggest_ephemeral_bounds_does_not_refit(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        frame.suggest(num_restarts=2, raw_samples=16)
        fits = frame._fit_calls
        frame.suggest(bounds={"x": [0.0, 0.5]}, num_restarts=2, raw_samples=16)
        self.assertEqual(frame._fit_calls, fits)

    def test_suggest_ephemeral_bounds_reject_outside_domain(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        with self.assertRaises(ValueError):
            frame.suggest(bounds={"x": [0.0, 2.0]}, num_restarts=2, raw_samples=16)

    def test_suggest_around_incumbent_restricts(self) -> None:
        frame = Frame(_space())
        _seed(frame)  # maximize → incumbent at (0.9, 0.8)
        inc = frame.incumbent().config
        suggestion = frame.suggest_around(radius=0.1, num_restarts=2, raw_samples=16)[0]
        # within radius*width (=0.1) of the incumbent on each continuous dim
        self.assertLessEqual(abs(suggestion.config["x"] - inc["x"]), 0.1 + 1e-6)
        self.assertLessEqual(abs(suggestion.config["y"] - inc["y"]), 0.1 + 1e-6)

    def test_suggest_around_does_not_mutate_config(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        frame.suggest_around(radius=0.1, num_restarts=2, raw_samples=16)
        self.assertEqual(frame.config.bounds, {})

    def test_suggest_around_forwards_acqf_override(self) -> None:
        frame = Frame(_space())
        _seed(frame)

        suggestion = frame.suggest_around(radius=0.1, acqf="sobol")[0]

        self.assertEqual(suggestion.acqf, "sobol")
        self.assertEqual(frame.config.acqf, "lognei")

    def test_suggest_around_rejects_bad_radius(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        for bad in (0.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                frame.suggest_around(radius=bad, num_restarts=2, raw_samples=16)


class ModelCacheTest(unittest.TestCase):
    def test_acqf_swap_does_not_refit_model(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        frame.suggest(num_restarts=2, raw_samples=16)
        fits = frame._fit_calls
        frame.set_acqf("ucb", beta=1.0)
        frame.suggest(num_restarts=2, raw_samples=16)
        self.assertEqual(frame._fit_calls, fits)

    def test_set_bounds_does_not_refit_model(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        frame.suggest(num_restarts=2, raw_samples=16)
        fits = frame._fit_calls
        frame.set_bounds({"x": [0.0, 0.5]})
        frame.suggest(num_restarts=2, raw_samples=16)
        self.assertEqual(frame._fit_calls, fits)

    def test_new_observation_invalidates_cache(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        frame.suggest(num_restarts=2, raw_samples=16)
        fits = frame._fit_calls
        _submit_and_observe(frame, {"x": 0.4, "y": 0.4}, {"objective": 0.8})
        frame.suggest(num_restarts=2, raw_samples=16)
        self.assertGreater(frame._fit_calls, fits)

    def test_crash_conditions_cached_model_without_refitting(self) -> None:
        frame = Frame(
            _space(), Shelf(objectives=[Objective("objective", minimize=True)])
        )
        _seed(frame)
        bounds = frame._fit_bounds()
        base = frame._fit_outcomes_cached(["objective"], bounds)
        fits = frame._fit_calls
        config = {"x": 0.5, "y": 0.5}
        frame.submit(config)
        frame.fail(config, kind=FAILURE_KIND_CRASH)

        conditioned = frame._fit_outcomes_cached(["objective"], bounds)

        self.assertEqual(frame._fit_calls, fits)
        self.assertEqual(
            conditioned.train_inputs[0].shape[0],
            base.train_inputs[0].shape[0] + 1,
        )

    def test_other_failure_does_not_condition_model(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        bounds = frame._fit_bounds()
        base = frame._fit_outcomes_cached(["objective"], bounds)
        config = {"x": 0.5, "y": 0.5}
        frame.submit(config)
        frame.fail(config)

        after_failure = frame._fit_outcomes_cached(["objective"], bounds)

        self.assertIs(after_failure, base)

    def test_duplicate_crash_configs_create_one_virtual_observation(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        bounds = frame._fit_bounds()
        base = frame._fit_outcomes_cached(["objective"], bounds)
        config = {"x": 0.5, "y": 0.5}
        frame.submit(config)
        frame.submit(config)
        frame.fail(config, kind=FAILURE_KIND_CRASH)
        frame.fail(config, kind=FAILURE_KIND_CRASH)

        conditioned = frame._fit_outcomes_cached(["objective"], bounds)

        self.assertEqual(
            conditioned.train_inputs[0].shape[0],
            base.train_inputs[0].shape[0] + 1,
        )

    def test_crash_conditions_objective_children_only(self) -> None:
        frame = Frame(
            _space(),
            Shelf(
                objectives=[Objective("objective")],
                constraints=[Constraint("memory", upper=10.0)],
                tracked_metrics=["duration"],
            ),
        )
        for x, objective in ((0.1, 1.0), (0.5, 2.0), (0.9, 3.0)):
            _submit_and_observe(
                frame,
                {"x": x, "y": x},
                {
                    "objective": objective,
                    "memory": 5.0 + x,
                    "duration": 1.0 + x,
                },
            )
        config = {"x": 0.3, "y": 0.3}
        frame.submit(config)
        frame.fail(config, kind=FAILURE_KIND_CRASH)

        model = frame._fit_outcomes_cached(
            ["objective", "memory", "duration"], frame._fit_bounds()
        )
        children = getattr(model, "models", None)
        self.assertIsNotNone(children)
        if children is None:
            self.fail("multiple outcomes must return a ModelListGP")

        self.assertEqual(
            [child.train_inputs[0].shape[0] for child in children],
            [4, 3, 3],
        )


class KernelPolicyTest(unittest.TestCase):
    def test_outcome_override_inherits_and_can_be_removed(self) -> None:
        frame = Frame(
            _space(),
            Shelf(constraints=[Constraint("duration", upper=10.0)]),
        )
        default = {
            "kernel": "matern",
            "nu": 2.5,
            "dimensions": ["x", "y"],
        }
        duration = {"kernel": "rbf", "dimensions": ["x"]}

        first = frame.set_kernel(default)
        second = frame.set_kernel(duration, outcome="duration")
        removed = frame.set_kernel(None, outcome="duration")

        self.assertTrue(first["changed"])
        self.assertEqual(second["source"], "override")
        self.assertEqual(second["kernel"], duration)
        self.assertEqual(removed["source"], "default")
        self.assertEqual(removed["kernel"], default)

    def test_repeating_kernel_mutation_is_idempotent(self) -> None:
        frame = Frame(_space())
        expression = {"kernel": "rbf", "dimensions": ["x", "y"]}

        frame.set_kernel(expression)
        event_count = len(frame.events)
        result = frame.set_kernel(expression)

        self.assertFalse(result["changed"])
        self.assertEqual(len(frame.events), event_count)

    def test_subset_kernel_ignores_unreferenced_dimension(self) -> None:
        frame = Frame(_space())
        frame.set_kernel({"kernel": "matern", "nu": 2.5, "dimensions": ["x"]})
        for x, y, objective in [
            (0.1, 0.1, 1.0),
            (0.4, 0.9, 4.0),
            (0.7, 0.2, 7.0),
            (0.9, 0.8, 9.0),
        ]:
            _submit_and_observe(frame, {"x": x, "y": y}, {"objective": objective})

        predictions = frame.predict([{"x": 0.5, "y": 0.0}, {"x": 0.5, "y": 1.0}])

        self.assertAlmostEqual(
            predictions[0].mean["objective"], predictions[1].mean["objective"]
        )
        self.assertAlmostEqual(
            predictions[0].variance["objective"],
            predictions[1].variance["objective"],
        )

    def test_kernel_override_requires_modeled_outcome(self) -> None:
        frame = Frame(_space())

        with self.assertRaisesRegex(ValueError, "not modeled"):
            frame.set_kernel({"kernel": "rbf", "dimensions": ["x"]}, outcome="duration")


def _cstudy(acqf: str = "logei") -> Frame:
    return Frame(
        Space({"x": Range(0.0, 1.0)}),
        Shelf(
            objectives=[Objective("obj")],
            acqf=acqf,
            constraints=[Constraint("c", upper=0.5)],
        ),
    )


def _seed_c(frame: Frame, pts: list[tuple[float, float, float]]) -> None:
    for x, obj, c in pts:
        _submit_and_observe(frame, {"x": x}, {"obj": obj, "c": c})


class ConstraintTest(unittest.TestCase):
    def test_set_constraints_logs_event(self) -> None:
        frame = Frame(
            Space({"x": Range(0.0, 1.0)}), Shelf(objectives=[Objective("obj")])
        )
        frame.set_constraints([Constraint("c", upper=0.5)])
        self.assertTrue(any(e.kind == "set_constraints" for e in frame.events))
        self.assertEqual(len(frame.config.constraints), 1)

    def test_phase1_pof_when_no_feasible_point(self) -> None:
        frame = _cstudy()
        _seed_c(frame, [(0.1, 1.0, 0.9), (0.5, 2.0, 0.8), (0.9, 0.5, 0.7)])
        suggestion = frame.suggest(num_restarts=2, raw_samples=16)[0]
        self.assertGreaterEqual(suggestion.config["x"], 0.0)

    def test_phase2_constrained_nei_when_feasible(self) -> None:
        frame = _cstudy(acqf="lognei")
        _seed_c(
            frame, [(0.1, 1.0, 0.2), (0.5, 2.0, 0.3), (0.9, 0.5, 0.8), (0.3, 1.5, 0.1)]
        )
        suggestion = frame.suggest(num_restarts=2, raw_samples=16)[0]
        self.assertIn("x", suggestion.config)

    def test_incumbent_is_best_feasible(self) -> None:
        frame = _cstudy()
        _seed_c(frame, [(0.1, 5.0, 0.9), (0.5, 3.0, 0.2), (0.9, 4.0, 0.3)])
        self.assertEqual(frame.incumbent().metrics["obj"], 4.0)

    def test_incumbent_raises_when_no_feasible(self) -> None:
        frame = _cstudy()
        _seed_c(frame, [(0.1, 5.0, 0.9), (0.5, 3.0, 0.8)])
        with self.assertRaises(ValueError):
            frame.incumbent()

    def test_predict_reports_prob_feasible(self) -> None:
        # c rises with x; feasible when c <= 0.5, so it crosses feasibility ~x=0.6.
        frame = _cstudy()
        _seed_c(
            frame,
            [
                (0.1, 1.0, 0.1),
                (0.3, 1.0, 0.2),
                (0.5, 1.0, 0.4),
                (0.7, 1.0, 0.6),
                (0.9, 1.0, 0.8),
            ],
        )
        preds = frame.predict([{"x": 0.1}, {"x": 0.9}])
        for p in preds:
            self.assertIsNotNone(p.prob_feasible)
            self.assertGreaterEqual(p.prob_feasible, 0.0)
            self.assertLessEqual(p.prob_feasible, 1.0)
        # the low-c region is more likely feasible than the high-c region
        self.assertGreater(preds[0].prob_feasible, preds[1].prob_feasible)

    def test_predict_prob_feasible_is_deterministic(self) -> None:
        frame = _cstudy()
        _seed_c(frame, [(0.1, 1.0, 0.1), (0.5, 1.0, 0.4), (0.9, 1.0, 0.8)])
        a = frame.predict([{"x": 0.4}])[0].prob_feasible
        b = frame.predict([{"x": 0.4}])[0].prob_feasible
        self.assertEqual(a, b)

    def test_score_constrained_phase2_returns_constrained_ei(self) -> None:
        frame = _cstudy()  # default acqf "logei"; has feasible points below
        _seed_c(frame, [(0.1, 1.0, 0.2), (0.5, 2.0, 0.3), (0.9, 0.5, 0.8)])
        out = frame.score([{"x": 0.3}, {"x": 0.7}])
        self.assertEqual(len(out), 2)
        self.assertEqual(list(out[0]), ["logei"])  # the constrained EI, keyed by acqf
        self.assertIsInstance(out[0]["logei"], float)

    def test_score_constrained_phase1_returns_prob_feasibility(self) -> None:
        frame = _cstudy()  # no feasible point → phase 1
        _seed_c(frame, [(0.1, 1.0, 0.9), (0.5, 2.0, 0.8), (0.9, 0.5, 0.7)])
        out = frame.score([{"x": 0.3}])
        self.assertEqual(list(out[0]), ["prob_feasibility"])

    def test_score_constrained_rejects_extra_acqf(self) -> None:
        frame = _cstudy()
        _seed_c(frame, [(0.1, 1.0, 0.2), (0.5, 2.0, 0.3), (0.9, 0.5, 0.8)])
        with self.assertRaises(ValueError):
            frame.score([{"x": 0.3}], ["logei", "ucb"])


def _moo_study(acqf: str = "lognehvi", minimize: bool = False) -> Frame:
    return Frame(
        Space({"x": Range(0.0, 1.0), "y": Range(0.0, 1.0)}),
        Shelf(
            objectives=[
                Objective("o1", minimize=minimize),
                Objective("o2", minimize=minimize),
            ],
            acqf=acqf,
        ),
    )


def _seed_moo(frame: Frame) -> None:
    pts = [
        ({"x": 0.1, "y": 0.1}, {"o1": 1.0, "o2": 0.0}),
        ({"x": 0.9, "y": 0.9}, {"o1": 0.0, "o2": 1.0}),
        ({"x": 0.5, "y": 0.5}, {"o1": 0.6, "o2": 0.6}),
        ({"x": 0.3, "y": 0.3}, {"o1": 0.2, "o2": 0.2}),
    ]
    for cfg, m in pts:
        _submit_and_observe(frame, cfg, m)


class ObjectiveConfigTest(unittest.TestCase):
    """The Shelf objective contract: one stored notion of 'what we optimize',
    read as a scalar view (``objective`` / ``minimize``) in single-objective mode
    and as a list (``objective_specs`` / ``is_moo``) once there are two or more."""

    def test_default_frame_is_single_objective(self) -> None:
        cfg = Frame(_space()).config
        self.assertFalse(cfg.is_moo)
        self.assertEqual(cfg.objective, "objective")
        self.assertEqual(cfg.objective_specs(), [Objective("objective", False)])

    def test_set_objective_sets_name_and_direction(self) -> None:
        frame = Frame(_space())
        frame.set_objective("loss", minimize=True)
        self.assertEqual(frame.config.objective, "loss")
        self.assertTrue(frame.config.minimize)
        self.assertFalse(frame.config.is_moo)

    def test_set_objectives_single_keeps_scalar_view_coherent(self) -> None:
        frame = Frame(_space())
        frame.set_objectives([Objective("acc", minimize=False)])
        self.assertEqual(frame.config.objective, "acc")
        self.assertFalse(frame.config.minimize)
        self.assertFalse(frame.config.is_moo)

    def test_set_objectives_multi_enters_moo_in_order(self) -> None:
        frame = Frame(_space())
        frame.set_objectives([Objective("o1"), Objective("o2", minimize=True)])
        self.assertTrue(frame.config.is_moo)
        self.assertEqual(
            frame.config.objective_specs(),
            [Objective("o1", False), Objective("o2", True)],
        )

    def test_set_objectives_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            Frame(_space()).set_objectives([])

    def test_set_objective_after_moo_returns_to_single(self) -> None:
        # flipping back to a single objective must clear the multi-objective list,
        # not be silently shadowed by it.
        frame = Frame(_space())
        frame.set_objectives([Objective("o1"), Objective("o2")])
        frame.set_objective("o1", minimize=True)
        self.assertFalse(frame.config.is_moo)
        self.assertEqual(frame.config.objective_specs(), [Objective("o1", True)])


class WarmupDefaultTest(unittest.TestCase):
    """Default Sobol warm-up size is min(dim, 5): one point per dimension, capped
    at five (more init just spends budget the model could use in high dim)."""

    def test_default_n_init_caps_at_five(self) -> None:
        space = Space({f"x{i}": Range(0.0, 1.0) for i in range(7)})
        self.assertEqual(Frame(space)._effective_n_init(), 5)

    def test_default_n_init_uses_dim_when_below_five(self) -> None:
        space = Space({f"x{i}": Range(0.0, 1.0) for i in range(3)})
        self.assertEqual(Frame(space)._effective_n_init(), 3)


class MOOTest(unittest.TestCase):
    def test_set_objectives_enters_moo_mode(self) -> None:
        frame = Frame(Space({"x": Range(0.0, 1.0), "y": Range(0.0, 1.0)}))
        frame.set_objectives([Objective("o1"), Objective("o2")])
        self.assertTrue(frame.config.is_moo)
        self.assertEqual(frame.config.acqf, "lognehvi")
        self.assertTrue(any(e.kind == "set_objectives" for e in frame.events))

    def test_objective_mode_change_preserves_expected_improvement_noise(self) -> None:
        frame = Frame(Space({"x": Range(0.0, 1.0)}))
        frame.set_acqf("logei")

        frame.set_objectives([Objective("o1"), Objective("o2")])

        self.assertEqual(frame.config.acqf, "logehvi")
        self.assertEqual(frame.events[-1].detail["previous_acqf"], "logei")
        self.assertEqual(frame.events[-1].detail["acqf"], "logehvi")

        frame.set_objective("o1")

        self.assertEqual(frame.config.acqf, "logei")

    def test_objective_mode_change_resets_incompatible_policy(self) -> None:
        frame = Frame(Space({"x": Range(0.0, 1.0)}))
        frame.set_acqf("ucb", beta=3.0)

        frame.set_objectives([Objective("o1"), Objective("o2")])

        self.assertEqual(frame.config.acqf, "lognehvi")
        self.assertEqual(frame.config.acqf_params, {})

    def test_multi_objective_mode_rejects_single_objective_name(self) -> None:
        frame = _moo_study()

        with self.assertRaisesRegex(ValueError, "multi-objective studies"):
            frame.set_acqf("lognei")

        self.assertEqual(frame.config.acqf, "lognehvi")

    def test_moo_suggest_returns_in_bounds(self) -> None:
        frame = _moo_study()
        _seed_moo(frame)
        suggestion = frame.suggest(num_restarts=2, raw_samples=16)[0]
        self.assertGreaterEqual(suggestion.config["x"], 0.0)
        self.assertEqual(suggestion.acqf, "lognehvi")

    def test_moo_ehvi_path(self) -> None:
        frame = _moo_study(acqf="logehvi")
        _seed_moo(frame)
        self.assertIn("x", frame.suggest(num_restarts=2, raw_samples=16)[0].config)

    def test_explicit_reference_point_uses_original_metric_units(self) -> None:
        frame = _moo_study(minimize=True)
        _seed_moo(frame)
        frame.set_reference_point({"o1": 2.0, "o2": 3.0})
        with patch("lenz.frame.build_moo_acqf", return_value=object()) as build:
            frame._moo_acqf(frame.config.acqf, None)
        self.assertEqual(build.call_args.kwargs["ref_point"].tolist(), [-2.0, -3.0])

    def test_reference_point_rejected_for_single_objective(self) -> None:
        frame = Frame(_space())
        with self.assertRaisesRegex(ValueError, "only meaningful for multi-objective"):
            frame.set_reference_point({"objective": 0.0})

    def test_reference_point_can_be_cleared(self) -> None:
        frame = _moo_study()
        frame.set_reference_point({"o1": -1.0, "o2": -2.0})
        frame.set_reference_point(None)
        self.assertIsNone(frame.config.reference_point)

    def test_objective_change_rejects_incompatible_reference_point(self) -> None:
        frame = _moo_study()
        frame.set_reference_point({"o1": -1.0, "o2": -2.0})
        with self.assertRaisesRegex(ValueError, "clear it"):
            frame.set_objectives([Objective("o1")])

    def test_pareto_front_excludes_dominated(self) -> None:
        frame = _moo_study()
        _seed_moo(frame)
        objs = sorted((t.metrics["o1"], t.metrics["o2"]) for t in frame.pareto_front())
        self.assertEqual(objs, [(0.0, 1.0), (0.6, 0.6), (1.0, 0.0)])

    def test_pareto_front_respects_minimize(self) -> None:
        frame = _moo_study(minimize=True)
        _seed_moo(frame)
        objs = sorted((t.metrics["o1"], t.metrics["o2"]) for t in frame.pareto_front())
        self.assertEqual(objs, [(0.0, 1.0), (0.2, 0.2), (1.0, 0.0)])

    def test_incumbent_raises_in_moo(self) -> None:
        frame = _moo_study()
        _seed_moo(frame)
        with self.assertRaises(ValueError):
            frame.incumbent()

    def test_predict_returns_all_objectives(self) -> None:
        frame = _moo_study()
        _seed_moo(frame)
        preds = frame.predict([{"x": 0.5, "y": 0.5}])
        self.assertIn("o1", preds[0].mean)
        self.assertIn("o2", preds[0].mean)


class ConstrainedMOOTest(unittest.TestCase):
    def _frame(self) -> Frame:
        return Frame(
            Space({"x": Range(0.0, 1.0), "y": Range(0.0, 1.0)}),
            Shelf(
                objectives=[Objective("o1"), Objective("o2")],
                acqf="lognehvi",
                constraints=[Constraint("c", upper=0.5)],
            ),
        )

    def _seed(self, frame: Frame) -> None:
        pts = [
            ({"x": 0.1, "y": 0.1}, {"o1": 1.0, "o2": 0.0, "c": 0.2}),
            ({"x": 0.9, "y": 0.9}, {"o1": 0.0, "o2": 1.0, "c": 0.3}),
            ({"x": 0.5, "y": 0.5}, {"o1": 0.6, "o2": 0.6, "c": 0.8}),  # infeasible
            ({"x": 0.3, "y": 0.7}, {"o1": 0.7, "o2": 0.4, "c": 0.1}),
        ]
        for cfg, m in pts:
            _submit_and_observe(frame, cfg, m)

    def test_constrained_moo_suggest(self) -> None:
        frame = self._frame()
        self._seed(frame)
        self.assertIn("x", frame.suggest(num_restarts=2, raw_samples=16)[0].config)

    def test_pareto_front_is_feasible_only(self) -> None:
        frame = self._frame()
        self._seed(frame)
        for t in frame.pareto_front():
            self.assertLessEqual(t.metrics["c"], 0.5)

    def test_phase1_pushes_to_feasibility_when_none_feasible(self) -> None:
        frame = Frame(
            Space({"x": Range(0.0, 1.0), "y": Range(0.0, 1.0)}),
            Shelf(
                objectives=[Objective("o1"), Objective("o2")],
                acqf="logehvi",
                constraints=[Constraint("c", upper=0.5)],
            ),
        )
        for cfg, m in [
            ({"x": 0.1, "y": 0.1}, {"o1": 1.0, "o2": 0.0, "c": 0.9}),
            ({"x": 0.5, "y": 0.5}, {"o1": 0.6, "o2": 0.6, "c": 0.8}),
            ({"x": 0.9, "y": 0.9}, {"o1": 0.0, "o2": 1.0, "c": 0.7}),
        ]:
            _submit_and_observe(frame, cfg, m)
        self.assertIn("x", frame.suggest(num_restarts=2, raw_samples=16)[0].config)
        self.assertEqual(frame.pareto_front(), [])


class ConstraintToObjectiveTest(unittest.TestCase):
    """The 'shelf' scenario: a metric starts as a constraint, then is promoted to
    an objective (keeping a band constraint on it)."""

    def _frame(self) -> Frame:
        frame = Frame(
            Space({"x": Range(0.0, 1.0)}),
            Shelf(
                objectives=[Objective("loss", minimize=True)],
                constraints=[Constraint("flops", upper=100.0)],
            ),
        )
        pts = [
            ({"x": 0.1}, {"loss": 0.9, "flops": 60.0}),
            ({"x": 0.4}, {"loss": 0.5, "flops": 95.0}),
            ({"x": 0.7}, {"loss": 0.3, "flops": 130.0}),
            ({"x": 0.9}, {"loss": 0.2, "flops": 98.0}),
        ]
        for cfg, m in pts:
            _submit_and_observe(frame, cfg, m)
        return frame

    def test_promotion_dedupes_outcomes(self) -> None:
        frame = self._frame()
        frame.set_objectives(
            [Objective("loss", minimize=True), Objective("flops", minimize=True)]
        )
        frame.set_constraints([Constraint("flops", lower=90.0, upper=110.0)])
        self.assertEqual(frame._outcome_names(), ["loss", "flops"])

    def test_promoted_study_suggests(self) -> None:
        frame = self._frame()
        frame.set_objectives(
            [Objective("loss", minimize=True), Objective("flops", minimize=True)]
        )
        frame.set_constraints([Constraint("flops", lower=90.0, upper=110.0)])
        self.assertIn("x", frame.suggest(num_restarts=2, raw_samples=16)[0].config)
        self.assertTrue(frame.config.is_moo)


class SuggestAroundShapeTest(unittest.TestCase):
    def test_ellipsoid_candidate_inside_ellipse(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        sugg = frame.suggest_around(
            radius=0.3, q=1, shape="ellipsoid", num_restarts=6, raw_samples=32
        )
        self.assertEqual(len(sugg), 1)
        c = frame.space.encode(frame.incumbent().config)
        x = frame.space.encode(sugg[0].config)
        d2 = (((x - c) / 0.3) ** 2).sum().item()
        self.assertLessEqual(d2, 1.05)  # honors the ellipse, not the box corner

    def test_box_is_the_default_shape(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        sugg = frame.suggest_around(radius=0.3, q=1, num_restarts=6, raw_samples=32)
        self.assertEqual(len(sugg), 1)
        c = frame.space.encode(frame.incumbent().config)
        x = frame.space.encode(sugg[0].config)
        self.assertTrue(torch.all((x - c).abs() <= 0.3 + 1e-3))  # per-dim box

    def test_bad_shape_raises(self) -> None:
        frame = Frame(_space())
        _seed(frame)
        with self.assertRaises(ValueError):
            frame.suggest_around(radius=0.3, shape="blob")


class QMESFrameTest(unittest.TestCase):
    """qMES end-to-end through the Frame: plain suggest, batch, minimize, score,
    and the local-refinement (box + ellipsoid) paths — the candidate set is drawn
    over the same search box the acqf is optimized on."""

    def _frame(self, minimize: bool = False) -> Frame:
        frame = Frame(
            _space(),
            Shelf(acqf="qmes", objectives=[Objective("objective", minimize)]),
        )
        _seed(frame)
        return frame

    def test_suggest_qmes_in_domain(self) -> None:
        s = self._frame().suggest(num_restarts=2, raw_samples=16)[0]
        self.assertEqual(s.acqf, "qmes")
        for name in ("x", "y"):
            self.assertGreaterEqual(s.config[name], 0.0)
            self.assertLessEqual(s.config[name], 1.0)

    def test_suggest_qmes_minimize(self) -> None:
        s = self._frame(minimize=True).suggest(num_restarts=2, raw_samples=16)[0]
        self.assertEqual(s.acqf, "qmes")
        self.assertIn("x", s.config)

    def test_suggest_qmes_batch_distinct(self) -> None:
        # Isolate this stochastic fixture from random draws in earlier tests.
        with torch.random.fork_rng():
            torch.manual_seed(0)
            out = self._frame().suggest(q=2, num_restarts=10, raw_samples=64)
        self.assertEqual(len(out), 2)
        self.assertNotEqual(out[0].config, out[1].config)

    def test_qmes_around_box(self) -> None:
        frame = self._frame()
        sugg = frame.suggest_around(radius=0.3, q=1, num_restarts=4, raw_samples=32)
        c = frame.space.encode(frame.incumbent().config)
        x = frame.space.encode(sugg[0].config)
        self.assertTrue(torch.all((x - c).abs() <= 0.3 + 1e-3))  # per-dim box

    def test_qmes_around_ellipsoid(self) -> None:
        # the ellipsoid --around path (nonlinear-constrained optimize) must accept
        # qMES like any other acqf: the candidate stays inside the ellipse.
        frame = self._frame()
        sugg = frame.suggest_around(
            radius=0.3, q=1, shape="ellipsoid", num_restarts=6, raw_samples=32
        )
        self.assertEqual(len(sugg), 1)
        c = frame.space.encode(frame.incumbent().config)
        x = frame.space.encode(sugg[0].config)
        d2 = (((x - c) / 0.3) ** 2).sum().item()
        self.assertLessEqual(d2, 1.05)  # honors the ellipse under qmes

    def test_score_qmes_finite(self) -> None:
        frame = self._frame()
        cols = frame.score([{"x": 0.3, "y": 0.4}, {"x": 0.6, "y": 0.7}], ["qmes"])
        self.assertEqual(len(cols), 2)
        for row in cols:
            self.assertTrue(bool(torch.isfinite(torch.tensor(row["qmes"]))))


if __name__ == "__main__":
    unittest.main()
