# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Import-light public acquisition vocabulary and mode rules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AcquisitionName:
    """One CLI shorthand and its corresponding acquisition implementation."""

    shorthand: str
    full_name: str
    implementations: tuple[str, ...]


SINGLE_OBJECTIVE_ACQUISITIONS = (
    AcquisitionName(
        "logei",
        "Log Expected Improvement",
        (
            "botorch.acquisition.analytic.LogExpectedImprovement",
            "botorch.acquisition.logei.qLogExpectedImprovement",
        ),
    ),
    AcquisitionName(
        "lognei",
        "Log Noisy Expected Improvement",
        ("botorch.acquisition.logei.qLogNoisyExpectedImprovement",),
    ),
    AcquisitionName(
        "qpi",
        "q-Probability of Improvement",
        ("botorch.acquisition.monte_carlo.qProbabilityOfImprovement",),
    ),
    AcquisitionName(
        "ucb",
        "Upper Confidence Bound",
        (
            "botorch.acquisition.analytic.UpperConfidenceBound",
            "botorch.acquisition.monte_carlo.qUpperConfidenceBound",
        ),
    ),
    AcquisitionName(
        "qmes",
        "q-Max-value Entropy Search",
        ("botorch.acquisition.max_value_entropy_search.qMaxValueEntropy",),
    ),
    AcquisitionName(
        "qjes",
        "q-Joint Entropy Search",
        ("botorch.acquisition.joint_entropy_search.qJointEntropySearch",),
    ),
)

MULTI_OBJECTIVE_ACQUISITIONS = (
    AcquisitionName(
        "logehvi",
        "Log Expected Hypervolume Improvement",
        (
            "botorch.acquisition.multi_objective.logei."
            "qLogExpectedHypervolumeImprovement",
        ),
    ),
    AcquisitionName(
        "lognehvi",
        "Log Noisy Expected Hypervolume Improvement",
        (
            "botorch.acquisition.multi_objective.logei."
            "qLogNoisyExpectedHypervolumeImprovement",
        ),
    ),
)

SINGLE_OBJECTIVE_ACQFS = tuple(
    acquisition.shorthand for acquisition in SINGLE_OBJECTIVE_ACQUISITIONS
) + ("sobol",)
MULTI_OBJECTIVE_ACQFS = tuple(
    acquisition.shorthand for acquisition in MULTI_OBJECTIVE_ACQUISITIONS
) + ("sobol",)
CONSTRAINED_SINGLE_OBJECTIVE_ACQFS = ("logei", "lognei", "sobol")
ALL_ACQFS = tuple(dict.fromkeys((*SINGLE_OBJECTIVE_ACQFS, *MULTI_OBJECTIVE_ACQFS)))

DEFAULT_SINGLE_OBJECTIVE_ACQF = "lognei"
DEFAULT_MULTI_OBJECTIVE_ACQF = "lognehvi"


def default_acqf(*, is_moo: bool) -> str:
    """Return the canonical default for the study's objective mode."""

    return DEFAULT_MULTI_OBJECTIVE_ACQF if is_moo else DEFAULT_SINGLE_OBJECTIVE_ACQF


def supported_acqfs(*, is_moo: bool, has_constraints: bool = False) -> tuple[str, ...]:
    """Return canonical names accepted in the study's objective mode."""

    if has_constraints and not is_moo:
        return CONSTRAINED_SINGLE_OBJECTIVE_ACQFS
    return MULTI_OBJECTIVE_ACQFS if is_moo else SINGLE_OBJECTIVE_ACQFS


def validate_acqf(name: str, *, is_moo: bool, has_constraints: bool = False) -> None:
    """Reject unknown and mode-incompatible acquisition names."""

    available = supported_acqfs(
        is_moo=is_moo,
        has_constraints=has_constraints,
    )
    if name not in available:
        mode = "multi-objective" if is_moo else "single-objective"
        if has_constraints:
            mode = f"constrained {mode}"
        raise ValueError(
            f"acqf '{name}' is not available for {mode} studies; "
            f"available: {list(available)}"
        )


def acqf_after_mode_change(name: str, *, previous_is_moo: bool, is_moo: bool) -> str:
    """Preserve EI noise intent when an objective edit changes study mode."""

    if previous_is_moo == is_moo:
        validate_acqf(name, is_moo=is_moo)
        return name
    if name == "sobol":
        return name
    paired = {
        "logei": "logehvi",
        "lognei": "lognehvi",
        "logehvi": "logei",
        "lognehvi": "lognei",
    }
    candidate = paired.get(name, default_acqf(is_moo=is_moo))
    validate_acqf(candidate, is_moo=is_moo)
    return candidate
