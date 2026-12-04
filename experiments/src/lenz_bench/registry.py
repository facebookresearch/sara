# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""The explicit problem registry.

Imports are done inside ``build_registry`` (not at module scope) to stay
lazy-import friendly: nothing is constructed until a caller asks. Adding a
problem is one import + one list entry here plus its ``problems/<key>/`` folder.
"""

from __future__ import annotations

from lenz_bench.problem import Problem


def build_registry() -> dict[str, Problem]:
    """Every benchmark problem, keyed by its neutral key."""
    from lenz_bench.problems.ackley10.problem import ACKLEY10
    from lenz_bench.problems.ackley20.problem import ACKLEY20
    from lenz_bench.problems.branin.problem import BRANIN
    from lenz_bench.problems.branin_currin.problem import BRANIN_CURRIN
    from lenz_bench.problems.constrained_branin_currin.problem import (
        CONSTRAINED_BRANIN_CURRIN,
    )
    from lenz_bench.problems.constrained_hartmann6.problem import CONSTRAINED_HARTMANN6
    from lenz_bench.problems.dtlz2.problem import DTLZ2_6D
    from lenz_bench.problems.hartmann3.problem import HARTMANN3
    from lenz_bench.problems.hartmann6.problem import HARTMANN6
    from lenz_bench.problems.lcbench.problem import lcbench_problems
    from lenz_bench.problems.penicillin.problem import penicillin_problem
    from lenz_bench.problems.pressure_vessel.problem import PRESSURE_VESSEL
    from lenz_bench.problems.reaction.problem import reaction_problems
    from lenz_bench.problems.reaction.problem_old import reaction_problems_old
    from lenz_bench.problems.scaling.problem import SCALING
    from lenz_bench.problems.shifted.problem import (
        ackley20_opthint_problem,
        shifted_problems,
    )
    from lenz_bench.problems.speed_reducer.problem import SPEED_REDUCER
    from lenz_bench.problems.within_model.problem import (
        GP_SAMPLE_MOO_2D,
        gp_sample_moo_fixed_problems,
        gp_sample_moo_problems,
        gp_sample_problems,
        WITHIN_MODEL,
    )

    problems: list[Problem] = [
        # single-objective
        BRANIN,
        HARTMANN3,
        HARTMANN6,
        ACKLEY10,
        ACKLEY20,
        WITHIN_MODEL,  # GP-sample (RFF) objective, steep local optima; no-prior + prior hint
        *gp_sample_problems(),  # GP prior sample paths (RBF ls=0.1) at 4/6/10-D over [0,1]^d
        # constrained single-objective
        CONSTRAINED_HARTMANN6,
        PRESSURE_VESSEL,
        SPEED_REDUCER,
        SCALING,
        # multi-objective
        BRANIN_CURRIN,
        CONSTRAINED_BRANIN_CURRIN,
        DTLZ2_6D,  # 6-D, 2-objective concave front; no-prior (hidden) MOO
        GP_SAMPLE_MOO_2D,  # 6-D, 2-objective GP-sample MOO; unrecognizable, HV vs origin
        *gp_sample_moo_problems(),  # GP-sample MOO grid: input dim {2,4,6,8} x budget {40,60,80,120}
        *gp_sample_moo_fixed_problems(),  # same ladder, function pinned to seed 42 (N reps)
        penicillin_problem(),  # 7-D, 3-objective fed-batch fermentation (prior helps)
        # reaction-yield family (maximize; named-reaction context helps the LLM arm)
        *reaction_problems(),
        # the pre-redesign reaction family, under *_yield_old keys, so the old and the
        # current yield functions can be benchmarked side by side
        *reaction_problems_old(),
        # per-seed shifted synthetics (optimum relocated; defeats the center exploit)
        *shifted_problems(),
        ackley20_opthint_problem(),  # shifted Ackley-20 + prior hint: "optimal value ~0"
        # surrogate family
        *lcbench_problems(),
    ]
    return {p.key: p for p in problems}


def get_problem(key: str) -> Problem:
    """The problem for ``key``, or a ``KeyError`` listing the known keys."""
    registry = build_registry()
    if key not in registry:
        raise KeyError(f"unknown problem '{key}'; have {sorted(registry)}")
    return registry[key]
