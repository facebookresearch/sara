# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Tests for the Problem wrapper: structure classification, scoring anchors read
off Ax, and the light oracle evaluate path."""

from __future__ import annotations

import unittest

import torch
from lenz_bench.encoding import Encoding
from lenz_bench.problems.reaction.problem import (
    _reaction_specs,
    reaction_optimum_point,
    ReactionYield,
)
from lenz_bench.registry import get_problem

_REACTION_KEYS = [
    "suzuki_yield",
    "heck_yield",
    "buchwald_yield",
    "grignard_yield",
]

# The BoTorch-backed problems (exclude LCBench, whose surrogate needs network).
_BOTORCH_KEYS = [
    "branin",
    "hartmann3",
    "hartmann6",
    "ackley10",
    "ackley20",
    "branin_currin",
    "constrained_branin_currin",
    "constrained_hartmann6",
    "pressure_vessel",
    "scaling",
]


class ProblemMetaTest(unittest.TestCase):
    def test_branin_is_single_objective(self) -> None:
        meta = get_problem("branin").meta()
        self.assertEqual(meta.structure, "soo")
        self.assertEqual(meta.dim, 2)
        self.assertEqual(len(meta.objectives), 1)
        self.assertEqual(meta.constraints, [])
        self.assertIsNone(meta.ref_point)
        self.assertIsNotNone(meta.optimum.value)
        # Branin's global minimum is ~0.397887.
        self.assertAlmostEqual(meta.optimum.value, 0.397887, places=4)

    def test_ackley_dimensions(self) -> None:
        self.assertEqual(get_problem("ackley10").meta().dim, 10)
        self.assertEqual(get_problem("ackley20").meta().dim, 20)

    def test_gp_sample_50d_has_requested_dimension_and_budget(self) -> None:
        problem = get_problem("gp_sample_50d")
        self.assertEqual(problem.meta(Encoding.UNIT).dim, 50)
        self.assertEqual(problem.num_trials, 150)

    def test_branin_currin_is_multi_objective(self) -> None:
        meta = get_problem("branin_currin").meta()
        self.assertEqual(meta.structure, "moo")
        self.assertEqual(len(meta.objectives), 2)
        self.assertEqual(meta.constraints, [])
        self.assertIsNotNone(meta.ref_point)
        self.assertEqual(len(meta.ref_point), 2)
        # Multi-objective optimum is a hypervolume, not a scalar value.
        self.assertIsNone(meta.optimum.value)
        self.assertIsNotNone(meta.optimum.max_hv)

    def test_pressure_vessel_is_constrained(self) -> None:
        meta = get_problem("pressure_vessel").meta()
        self.assertEqual(meta.structure, "constrained_soo")
        self.assertEqual(len(meta.constraints), 4)
        self.assertIsNotNone(meta.optimum.worst_feasible)

    def test_constrained_hartmann6_is_constrained(self) -> None:
        meta = get_problem("constrained_hartmann6").meta()
        self.assertEqual(meta.structure, "constrained_soo")
        self.assertEqual(meta.dim, 6)
        self.assertEqual(len(meta.constraints), 1)

    def test_constrained_branin_currin_completes_the_matrix(self) -> None:
        # The one constrained multi-objective problem.
        meta = get_problem("constrained_branin_currin").meta()
        self.assertEqual(meta.structure, "constrained_moo")
        self.assertEqual(len(meta.objectives), 2)
        self.assertEqual(len(meta.constraints), 1)
        self.assertIsNotNone(meta.ref_point)

    def test_penicillin_is_three_objective_moo_with_prior(self) -> None:
        problem = get_problem("penicillin")
        meta = problem.meta()
        self.assertEqual(meta.structure, "moo")
        self.assertEqual(meta.dim, 7)
        self.assertEqual(len(meta.objectives), 3)
        self.assertEqual(len(meta.ref_point), 3)
        self.assertIsNone(meta.optimum.value)  # MOO optimum is a hypervolume
        self.assertIsNotNone(meta.optimum.max_hv)
        # Prior arm: real bioprocess names + domain context; hidden arm stays blind.
        spec = problem.agent_spec(Encoding.NATIVE)
        names = [p.name for p in spec.params]
        self.assertIn("temperature_K", names)
        self.assertIn("pH", names)
        self.assertIsNotNone(spec.prior)
        self.assertIsNone(problem.agent_spec(Encoding.UNIT).prior)
        # Oracle returns all three objectives.
        out = problem.evaluate({f"x{i}": 0.5 for i in range(7)}, Encoding.UNIT)
        self.assertEqual(len([k for k in out if k.startswith("y")]), 3)

    def test_scaling_law_is_constrained_with_data_knob(self) -> None:
        meta = get_problem("scaling").meta()
        self.assertEqual(meta.structure, "constrained_soo")
        self.assertEqual(meta.dim, 5)  # lr, embedding_dim, n_layers, dropout, n_data
        self.assertEqual(len(meta.constraints), 1)  # flops <= 500
        self.assertIsNotNone(meta.optimum.worst_feasible)

    def test_botorch_problems_are_minimize(self) -> None:
        for key in _BOTORCH_KEYS:
            for direction in get_problem(key).meta().objectives.values():
                self.assertEqual(direction, "min")

    def test_reaction_family_is_maximize_soo_with_context(self) -> None:
        for key in _REACTION_KEYS:
            problem = get_problem(key)
            meta = problem.meta()
            self.assertEqual(meta.structure, "soo")
            self.assertEqual(meta.dim, 6)
            self.assertEqual(next(iter(meta.objectives.values())), "max")
            # The named-reaction context is the whole point; it must be attached.
            self.assertIsNotNone(getattr(problem, "context", None))


class ReactionYieldTest(unittest.TestCase):
    def test_optimum_config_attains_max_yield(self) -> None:
        for key, (regime, _context) in _reaction_specs().items():
            fn = ReactionYield(key)
            optimum = torch.tensor(reaction_optimum_point(regime), dtype=torch.double)
            self.assertAlmostEqual(
                float(fn.evaluate_true(optimum)), regime.max_yield, places=4
            )

    def test_yield_never_exceeds_max(self) -> None:
        for key, (regime, _context) in _reaction_specs().items():
            fn = ReactionYield(key)
            lower = torch.tensor([b[0] for b in fn._bounds], dtype=torch.double)
            upper = torch.tensor([b[1] for b in fn._bounds], dtype=torch.double)
            # Deterministic in-bounds samples (no RNG): none should beat the peak.
            for frac in (0.1, 0.25, 0.5, 0.75, 0.9):
                point = lower + frac * (upper - lower)
                self.assertLessEqual(
                    float(fn.evaluate_true(point)), regime.max_yield + 1e-6
                )


_SHIFTED_KEYS = [
    "branin_shifted",
    "hartmann6_shifted",
    "ackley10_shifted",
    "ackley20_shifted",
    "constrained_hartmann6_shifted",
]


class ShiftedProblemTest(unittest.TestCase):
    def test_all_shifted_build_and_keep_base_structure(self) -> None:
        for key in _SHIFTED_KEYS:
            base_key = key[: -len("_shifted")]
            self.assertEqual(
                get_problem(key).meta().structure,
                get_problem(base_key).meta().structure,
            )

    def test_shift_is_reproducible_and_seed_dependent(self) -> None:
        problem = get_problem("ackley10_shifted")
        config = {f"x{i}": 0.5 for i in range(10)}
        a = problem.evaluate(config, Encoding.UNIT, seed=1)["y"]
        b = problem.evaluate(config, Encoding.UNIT, seed=1)["y"]
        c = problem.evaluate(config, Encoding.UNIT, seed=2)["y"]
        self.assertEqual(a, b)  # same seed -> same shift
        self.assertNotEqual(a, c)  # different seed -> different shift

    def test_cube_center_is_no_longer_the_ackley_optimum(self) -> None:
        # Plain ackley: cube center maps to the origin (= optimum, value ~0).
        # Shifted: the center is no longer optimal, so its value is well above 0.
        v = get_problem("ackley10_shifted").evaluate(
            {f"x{i}": 0.5 for i in range(10)}, Encoding.UNIT, seed=1
        )["y"]
        self.assertGreater(v, 1.0)

    def test_shifted_optimum_value_matches_base(self) -> None:
        # An input translation leaves the optimum value unchanged.
        self.assertAlmostEqual(
            get_problem("ackley10_shifted").meta().optimum.value,
            get_problem("ackley10").meta().optimum.value,
            places=6,
        )

    def test_ackley31_shifted_has_requested_dimension_and_budget(self) -> None:
        problem = get_problem("ackley31_shifted")
        self.assertEqual(problem.meta(Encoding.UNIT).dim, 31)
        self.assertEqual(problem.num_trials, 150)
        self.assertEqual(
            [parameter.name for parameter in problem.agent_spec(Encoding.UNIT).params],
            [f"x{index}" for index in range(31)],
        )
        self.assertIsNone(problem.agent_spec(Encoding.UNIT).prior)


class AxProblemTest(unittest.TestCase):
    def test_native_and_unit_share_the_optimum(self) -> None:
        problem = get_problem("branin")
        native = problem.ax_problem(Encoding.NATIVE)
        unit = problem.ax_problem(Encoding.UNIT)
        # Same function, different view: identical optimum.
        self.assertAlmostEqual(
            float(native.optimal_value), float(unit.optimal_value), places=6
        )
        # The unit-cube search space is [0, 1]^d.
        for param in unit.search_space.parameters.values():
            self.assertEqual(param.lower, 0.0)  # pyre-ignore[16]
            self.assertEqual(param.upper, 1.0)  # pyre-ignore[16]

    def test_unit_offered_for_moo_and_constrained(self) -> None:
        # The hidden unit-cube arm must work for MOO and constrained problems too
        # (LLAMBO runs it through benchmark_replication), not just plain SOO.
        for key in ("branin_currin", "constrained_hartmann6"):
            native = get_problem(key).ax_problem(Encoding.NATIVE)
            unit = get_problem(key).ax_problem(Encoding.UNIT)
            self.assertAlmostEqual(
                float(native.optimal_value), float(unit.optimal_value), places=6
            )
            for param in unit.search_space.parameters.values():
                self.assertEqual(param.lower, 0.0)  # pyre-ignore[16]
                self.assertEqual(param.upper, 1.0)  # pyre-ignore[16]
        # MOO unit meta keeps the multi-objective structure and reference point.
        moo_meta = get_problem("branin_currin").meta(Encoding.UNIT)
        self.assertEqual(moo_meta.structure, "moo")
        self.assertEqual(len(moo_meta.objectives), 2)
        self.assertIsNotNone(moo_meta.ref_point)


class EvaluateTest(unittest.TestCase):
    def test_unit_evaluate_returns_finite_objective(self) -> None:
        problem = get_problem("branin")
        out = problem.evaluate({"x0": 0.5, "x1": 0.5}, Encoding.UNIT)
        self.assertIn("y", out)
        self.assertTrue(out["y"] == out["y"])  # not NaN

    def test_unit_evaluate_maps_cube_corner_to_native_bounds(self) -> None:
        # x0=x1=0 maps to Branin's lower corner (-5, 0); check against the
        # closed-form Branin value there so the cube->native mapping is verified.
        problem = get_problem("branin")
        out = problem.evaluate({"x0": 0.0, "x1": 0.0}, Encoding.UNIT)
        # Branin(-5, 0) = (0 - 5.1/(4pi^2)*25 + 5/pi*(-5) - 6)^2 + 10(1-1/(8pi))cos(-5) + 10
        import math

        x1, x2 = -5.0, 0.0
        b = 5.1 / (4.0 * math.pi**2)
        c = 5.0 / math.pi
        expected = (
            (x2 - b * x1**2 + c * x1 - 6.0) ** 2
            + 10.0 * (1.0 - 1.0 / (8.0 * math.pi)) * math.cos(x1)
            + 10.0
        )
        self.assertAlmostEqual(out["y"], expected, places=4)

    def test_moo_unit_evaluate_returns_both_objectives(self) -> None:
        out = get_problem("branin_currin").evaluate(
            {"x0": 0.5, "x1": 0.5}, Encoding.UNIT
        )
        self.assertIn("y0", out)
        self.assertIn("y1", out)


class EvaluateNativeTest(unittest.TestCase):
    def test_branin_native_matches_closed_form(self) -> None:
        # Native branin bounds are x0 in [-5, 10], x1 in [0, 15]; evaluate at the
        # lower corner and check the closed-form value.
        import math

        out = get_problem("branin").evaluate({"x0": -5.0, "x1": 0.0}, Encoding.NATIVE)
        b = 5.1 / (4.0 * math.pi**2)
        c = 5.0 / math.pi
        expected = (
            (0.0 - b * (-5.0) ** 2 + c * (-5.0) - 6.0) ** 2
            + 10.0 * (1.0 - 1.0 / (8.0 * math.pi)) * math.cos(-5.0)
            + 10.0
        )
        self.assertAlmostEqual(out["objective"], expected, places=4)

    def test_scaling_native_returns_logloss_and_slack(self) -> None:
        out = get_problem("scaling").evaluate(
            {
                "lr": 0.01,
                "embedding_dim": 256,
                "n_layers": 8,
                "dropout": 0.1,
                "n_data": 1e9,
            },
            Encoding.NATIVE,
        )
        self.assertIn("logloss", out)
        self.assertIn("flops_headroom", out)  # slack = 500 - flops

    def test_noprior_arm_never_exposes_context(self) -> None:
        # The UNIT (no-prior) arm must stay blind: no chemistry context leaks,
        # so the "no prior" ablation cannot secretly read it. Real names + prior
        # only on the NATIVE arm.
        for key in ("suzuki_yield", "heck_yield", "buchwald_yield", "grignard_yield"):
            problem = get_problem(key)
            self.assertIsNotNone(problem.agent_spec(Encoding.NATIVE).prior)
            unit = problem.agent_spec(Encoding.UNIT)
            self.assertIsNone(unit.prior)
            self.assertEqual([p.name for p in unit.params], [f"x{i}" for i in range(6)])

    def test_reaction_native_uses_real_names(self) -> None:
        spec = get_problem("suzuki_yield").agent_spec(Encoding.NATIVE)
        names = [p.name for p in spec.params]
        self.assertIn("temperature_C", names)
        self.assertEqual(list(spec.objectives), ["yield"])
        self.assertIsNotNone(spec.prior)  # chemistry context
        out = get_problem("suzuki_yield").evaluate(
            {
                "temperature_C": 62.0,
                "pressure_bar": 5.5,
                "catalyst_mol_pct": 2.4,
                "residence_min": 74.0,
                "base_strength": 0.47,
                "water_frac": 0.32,
            },
            Encoding.NATIVE,
        )
        # This config is the regime optimum -> ~ max_yield (95).
        self.assertAlmostEqual(out["yield"], 95.0, places=2)

    def test_scaling_agent_spec_has_constraint_and_prior(self) -> None:
        spec = get_problem("scaling").agent_spec(Encoding.NATIVE)
        self.assertEqual(spec.constraints, ["flops_headroom"])
        self.assertEqual(list(spec.objectives), ["logloss"])
        self.assertIsNotNone(spec.prior)

    def test_moo_agent_spec_has_two_objectives(self) -> None:
        spec = get_problem("branin_currin").agent_spec(Encoding.NATIVE)
        self.assertEqual(len(spec.objectives), 2)
