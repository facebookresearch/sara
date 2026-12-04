# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Canonical, import-light specification of the agent-facing Lenz CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, NoReturn, Protocol, Sequence

from lenz.acquisition_contract import ALL_ACQFS
from lenz.types import FAILURE_KIND_OTHER, FAILURE_KINDS

__version__ = "0.1.0"

CLI_SCHEMA_VERSION = 1


class CommandCategory(StrEnum):
    """Bayesian-optimization action categories in paper order."""

    SETUP = "setup"
    PROPOSE = "propose"
    RECONFIGURE = "reconfigure"
    PROBE = "probe"


class ArgumentValueType(StrEnum):
    """Agent-visible value syntax for a command argument."""

    PATH = "path"
    STRING = "string"
    JSON = "json"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    JSON_OR_EMPTY = "json|empty"
    JSON_OR_NULL = "json|null"
    COMMA_SEPARATED_STRINGS = "comma-separated strings"


class ArgumentAction(StrEnum):
    """Supported argparse actions."""

    STORE = "store"
    APPEND = "append"
    STORE_TRUE = "store_true"


class StateEffect(StrEnum):
    """A command's possible effect on its state file."""

    CREATE = "create"
    READ = "read"
    WRITE = "write"
    CONDITIONAL_WRITE = "conditional_write"


class ModelEffect(StrEnum):
    """A command's possible use of a fitted surrogate model."""

    NEVER = "never"
    MAY_FIT_OR_REUSE = "may_fit_or_reuse"


class TrialTransition(StrEnum):
    """Explicit trial lifecycle transitions."""

    NEW_TO_SUBMITTED = "new_to_submitted"
    SUBMITTED_TO_OBSERVED = "submitted_to_observed"
    SUBMITTED_TO_FAILED = "submitted_to_failed"
    SUBMITTED_TO_WITHDRAWN = "submitted_to_withdrawn"


UNSET: object = object()


@dataclass(frozen=True)
class ArgumentSpec:
    """Complete argparse and metadata specification for one flag."""

    flag: str
    description: str
    value_type: ArgumentValueType
    required: bool = False
    dest: str | None = None
    action: ArgumentAction = ArgumentAction.STORE
    default: object = UNSET
    choices: tuple[str, ...] = ()
    nargs: str | int | None = None
    const: object = UNSET
    metavar: str | None = None


@dataclass(frozen=True)
class MutuallyExclusiveArgumentGroup:
    """Arguments that cannot be supplied together."""

    flags: tuple[str, ...]
    required: bool = False


@dataclass(frozen=True)
class CommandEffects:
    """State, model, and trial effects of one command."""

    state: StateEffect
    model: ModelEffect
    requires_surrogate: bool
    trial_transition: TrialTransition | None = None


@dataclass(frozen=True)
class ResultSpec:
    """Machine-readable result shape and its factual meaning."""

    shape: str
    description: str


@dataclass(frozen=True)
class CommandSpec:
    """The canonical executable and descriptive contract for one command."""

    name: str
    category: CommandCategory
    summary: str
    description: str
    arguments: tuple[ArgumentSpec, ...]
    handler: str
    effects: CommandEffects
    examples: tuple[str, ...]
    preconditions: tuple[str, ...]
    invariants: tuple[str, ...]
    related_commands: tuple[str, ...]
    result: ResultSpec
    related_help_topics: tuple[str, ...] = ()
    mutually_exclusive_argument_groups: tuple[MutuallyExclusiveArgumentGroup, ...] = ()


class CommandParseError(ValueError):
    """A factual command-line parsing failure without process termination."""


class _RaisingArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise CommandParseError(message)

    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        detail = message.strip() if message else "argument parsing stopped"
        raise CommandParseError(detail)


_STATE_ARGUMENT = ArgumentSpec(
    flag="--state",
    description="Path to the persisted Lenz state file.",
    value_type=ArgumentValueType.PATH,
    required=True,
    dest="state",
)

_STATE_PRECONDITION = ("The state file must exist.",)


COMMAND_SPECS: tuple[CommandSpec, ...] = (
    CommandSpec(
        name="create",
        category=CommandCategory.SETUP,
        summary="Create and persist a new optimization state.",
        description="Create and persist a study from a search-space specification.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--space",
                "Search-space specification keyed by dimension.",
                ArgumentValueType.JSON,
                required=True,
                dest="space",
            ),
            ArgumentSpec(
                "--objectives",
                "Map from metric names to optimization directions.",
                ArgumentValueType.JSON,
                required=True,
                dest="objectives",
            ),
            ArgumentSpec(
                "--constraints",
                "Array of outcome constraint specifications.",
                ArgumentValueType.JSON,
                dest="constraints",
            ),
            ArgumentSpec(
                "--reference-point",
                "Multi-objective reference point by metric.",
                ArgumentValueType.JSON,
                dest="reference_point",
            ),
            ArgumentSpec(
                "--initial-dataset",
                "Repeatable path to one version-1 per-metric outcome dataset.",
                ArgumentValueType.PATH,
                dest="initial_datasets",
                action=ArgumentAction.APPEND,
                default=(),
            ),
            ArgumentSpec(
                "--acqf",
                "Acquisition function name; omitted defaults to lognei for one "
                "objective and lognehvi for multiple objectives.",
                ArgumentValueType.STRING,
                dest="acqf",
                default=None,
                choices=ALL_ACQFS,
            ),
            ArgumentSpec(
                "--seed",
                "Sobol seed; otherwise LENZ_SEED or 42 is used.",
                ArgumentValueType.INTEGER,
                dest="seed",
                default=None,
            ),
            ArgumentSpec(
                "--kernel",
                "Default and per-outcome kernel policy.",
                ArgumentValueType.JSON,
                dest="kernel",
            ),
            ArgumentSpec(
                "--tracked-metrics",
                "Array of auxiliary metric names to model.",
                ArgumentValueType.JSON,
                dest="tracked_metrics",
            ),
        ),
        handler="lenz.adapters.cli:_create",
        effects=CommandEffects(
            StateEffect.CREATE,
            ModelEffect.NEVER,
            requires_surrogate=False,
        ),
        examples=(
            "lenz create --state study.json "
            '--space \'{"x":{"kind":"range","lower":0,"upper":1}}\' '
            '--objectives \'{"performance":"maximize"}\'',
            "lenz create --state study.json "
            '--space \'{"x":{"kind":"range","lower":0,"upper":1}}\' '
            '--objectives \'{"performance":"maximize"}\' '
            "--tracked-metrics '[\"duration\"]' "
            "--initial-dataset duration.json",
        ),
        preconditions=("Provide an explicit search space and objective directions.",),
        invariants=(
            "Omitting --kernel preserves the built-in BoTorch model defaults.",
        ),
        related_commands=("suggest", "status"),
        result=ResultSpec(
            "object",
            "Persisted study summary with the canonical space and Sobol seed.",
        ),
        related_help_topics=(
            "space",
            "outcomes",
            "acquisition",
            "kernel",
            "protocol",
        ),
    ),
    CommandSpec(
        name="suggest",
        category=CommandCategory.PROPOSE,
        summary="Generate candidate configurations.",
        description=(
            "Generate candidate configurations from the current study state without "
            "recording them. To evaluate acquisition utility for supplied candidates "
            "where supported, use `score` (see `lenz help score`). To inspect posterior "
            "predictive means and variances, use `predict` (see `lenz help predict`). "
            "To assess fitted-model reliability, use `diagnostics` (see `lenz help "
            "diagnostics`)."
        ),
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--q",
                "Number of candidates to generate.",
                ArgumentValueType.INTEGER,
                dest="q",
                default=1,
            ),
            ArgumentSpec(
                "--acqf",
                "Acquisition function for this suggestion only; see `lenz help "
                "acquisition` for options, objective-mode compatibility, and semantics.",
                ArgumentValueType.STRING,
                dest="acqf",
                default=None,
                choices=ALL_ACQFS,
            ),
            ArgumentSpec(
                "--beta",
                "UCB exploration beta for this suggestion; requires --acqf ucb.",
                ArgumentValueType.NUMBER,
                dest="beta",
                default=None,
            ),
            ArgumentSpec(
                "--bounds",
                "Ephemeral search bounds keyed by dimension; use for prior-informed "
                "initialization or regional search without changing persisted bounds.",
                ArgumentValueType.JSON,
                dest="bounds",
            ),
            ArgumentSpec(
                "--around",
                "Generate near the incumbent for local refinement; JSON directives "
                "set per-dimension radius, fix, or choice values.",
                ArgumentValueType.JSON_OR_EMPTY,
                dest="around",
                default=None,
                nargs="?",
                const="",
            ),
            ArgumentSpec(
                "--radius",
                "Domain-width fraction in (0, 1] for bare --around.",
                ArgumentValueType.NUMBER,
                dest="radius",
                default=0.1,
            ),
            ArgumentSpec(
                "--around-shape",
                "Neighborhood geometry: box applies independent per-dimension "
                "limits; ellipsoid applies a normalized L2 constraint and excludes "
                "box corners.",
                ArgumentValueType.STRING,
                dest="around_shape",
                default="box",
                choices=("box", "ellipsoid"),
            ),
        ),
        handler="lenz.adapters.cli:_suggest",
        effects=CommandEffects(
            StateEffect.READ,
            ModelEffect.MAY_FIT_OR_REUSE,
            requires_surrogate=True,
        ),
        examples=(
            "lenz suggest --state study.json --q 3",
            "lenz suggest --state study.json --q 3 "
            '--bounds \'{"x":[0.2,0.8],"y":[0.0,0.5]}\'',
            "lenz suggest --state study.json --acqf qmes",
            "lenz suggest --state study.json --acqf ucb --beta 4",
            "lenz suggest --state study.json --radius 0.2 --around",
            "lenz suggest --state study.json "
            '--around \'{"x":{"radius":0.1},"optimizer":["adam"]}\'',
        ),
        preconditions=(
            "The state file must exist.",
            "Using --around requires an observed incumbent.",
        ),
        invariants=(
            "Ephemeral --acqf, --beta, --bounds, and --around overrides are not persisted.",
            "--beta requires --acqf ucb; omitted UCB beta is 2.0.",
            "Warm-up and pre-feasibility sampling may return sobol regardless of --acqf.",
            "--around takes precedence when --bounds is also present.",
            "Dimensions omitted from a per-dimension --around object are pinned at the incumbent.",
        ),
        related_commands=("diagnostics", "predict", "score", "submit"),
        result=ResultSpec("array<object>", "Generated candidate configurations."),
        related_help_topics=("space", "acquisition", "protocol"),
    ),
    CommandSpec(
        name="submit",
        category=CommandCategory.PROPOSE,
        summary="Record an in-flight trial.",
        description="Record a complete configuration as an in-flight trial.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--config",
                "Complete trial configuration.",
                ArgumentValueType.JSON,
                required=True,
                dest="config",
            ),
        ),
        handler="lenz.adapters.cli:_submit",
        effects=CommandEffects(
            StateEffect.WRITE,
            ModelEffect.NEVER,
            requires_surrogate=False,
            trial_transition=TrialTransition.NEW_TO_SUBMITTED,
        ),
        examples=("lenz submit --state study.json --config '{\"x\":0.5}'",),
        preconditions=_STATE_PRECONDITION,
        invariants=(
            "The trial remains submitted until observe, fail, or withdraw resolves it.",
        ),
        related_commands=("observe", "fail", "withdraw", "trials"),
        result=ResultSpec("object", "The serialized submitted trial."),
        related_help_topics=("space", "protocol"),
    ),
    CommandSpec(
        name="observe",
        category=CommandCategory.PROPOSE,
        summary="Record an observed configuration and its metrics.",
        description="Resolve an exact submitted configuration with observed metrics.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--config",
                "Complete observed configuration.",
                ArgumentValueType.JSON,
                required=True,
                dest="config",
            ),
            ArgumentSpec(
                "--metrics",
                "Observed metric values.",
                ArgumentValueType.JSON,
                required=True,
                dest="metrics",
            ),
        ),
        handler="lenz.adapters.cli:_observe",
        effects=CommandEffects(
            StateEffect.WRITE,
            ModelEffect.NEVER,
            requires_surrogate=False,
            trial_transition=TrialTransition.SUBMITTED_TO_OBSERVED,
        ),
        examples=(
            "lenz observe --state study.json --config '{\"x\":0.5}' "
            "--metrics '{\"performance\":0.9}'",
        ),
        preconditions=(
            "The state file must exist.",
            "An exact submitted trial must match --config.",
        ),
        invariants=("Tracked metrics may be omitted from individual trials.",),
        related_commands=("submit", "fail", "withdraw", "suggest"),
        result=ResultSpec("object", "The serialized observed trial."),
        related_help_topics=("space", "outcomes", "protocol"),
    ),
    CommandSpec(
        name="fail",
        category=CommandCategory.PROPOSE,
        summary="Mark an exact submitted configuration as failed.",
        description=(
            "Resolve an exact submitted configuration as a failed trial and "
            "classify whether the configuration caused a modeled crash."
        ),
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--config",
                "Complete submitted configuration.",
                ArgumentValueType.JSON,
                required=True,
                dest="config",
            ),
            ArgumentSpec(
                "--kind",
                (
                    "Failure classification. crash means the configuration caused "
                    "the missing objective; other supplies no surrogate evidence."
                ),
                ArgumentValueType.STRING,
                dest="kind",
                default=FAILURE_KIND_OTHER,
                choices=FAILURE_KINDS,
            ),
        ),
        handler="lenz.adapters.cli:_fail",
        effects=CommandEffects(
            StateEffect.WRITE,
            ModelEffect.NEVER,
            requires_surrogate=False,
            trial_transition=TrialTransition.SUBMITTED_TO_FAILED,
        ),
        examples=(
            "lenz fail --state study.json --config '{\"x\":0.5}'",
            "lenz fail --state study.json --config '{\"x\":0.9}' --kind crash",
        ),
        preconditions=(
            "The state file must exist.",
            "An exact submitted trial must match --config.",
        ),
        invariants=(
            "Failed trials have no measured metrics.",
            (
                "A crash failure conditions objective GPs on pessimistic virtual "
                "values derived with gamma 2; it does not refit their hyperparameters."
            ),
            "Other failures supply no surrogate evidence.",
        ),
        related_commands=("submit", "observe", "withdraw", "trials"),
        result=ResultSpec("object", "The serialized failed trial."),
        related_help_topics=("outcomes", "protocol"),
    ),
    CommandSpec(
        name="withdraw",
        category=CommandCategory.PROPOSE,
        summary="Withdraw an unevaluated submitted trial.",
        description=(
            "Resolve an unevaluated submitted trial by its trial ID without "
            "recording an evaluation failure."
        ),
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--trial-id",
                "Exact submitted trial ID returned by submit.",
                ArgumentValueType.STRING,
                required=True,
                dest="trial_id",
            ),
        ),
        handler="lenz.adapters.cli:_withdraw",
        effects=CommandEffects(
            StateEffect.WRITE,
            ModelEffect.NEVER,
            requires_surrogate=False,
            trial_transition=TrialTransition.SUBMITTED_TO_WITHDRAWN,
        ),
        examples=("lenz withdraw --state study.json --trial-id trial_3",),
        preconditions=(
            "The state file must exist.",
            "--trial-id must identify a submitted trial.",
        ),
        invariants=(
            "Withdrawn trials have no metrics and are excluded from model fitting.",
            "Withdrawal removes the trial from pending points without recording an evaluation failure.",
        ),
        related_commands=("submit", "observe", "fail", "trials"),
        result=ResultSpec("object", "The serialized withdrawn trial."),
        related_help_topics=("protocol",),
    ),
    CommandSpec(
        name="set-acqf",
        category=CommandCategory.RECONFIGURE,
        summary="Set the acquisition function.",
        description="Replace the persisted acquisition function and its parameters.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--acqf",
                "Acquisition function name for the study's objective mode.",
                ArgumentValueType.STRING,
                required=True,
                dest="acqf",
                choices=ALL_ACQFS,
            ),
            ArgumentSpec(
                "--beta",
                "UCB exploration beta; omitted UCB beta is effectively 2.0.",
                ArgumentValueType.NUMBER,
                dest="beta",
            ),
        ),
        handler="lenz.adapters.cli:_set_acqf",
        effects=CommandEffects(
            StateEffect.WRITE,
            ModelEffect.NEVER,
            requires_surrogate=True,
        ),
        examples=("lenz set-acqf --state study.json --acqf ucb --beta 2",),
        preconditions=_STATE_PRECONDITION,
        invariants=("--beta affects UCB only.",),
        related_commands=("suggest", "score"),
        result=ResultSpec("object", "The updated study summary."),
        related_help_topics=("acquisition",),
    ),
    CommandSpec(
        name="set-bounds",
        category=CommandCategory.RECONFIGURE,
        summary="Update persisted search bounds.",
        description="Merge dimension overrides into the persisted active search bounds.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--bounds",
                "Bounds overrides keyed by search-space dimension.",
                ArgumentValueType.JSON,
                required=True,
                dest="bounds",
            ),
        ),
        handler="lenz.adapters.cli:_set_bounds",
        effects=CommandEffects(
            StateEffect.WRITE,
            ModelEffect.NEVER,
            requires_surrogate=True,
        ),
        examples=("lenz set-bounds --state study.json --bounds '{\"x\":[0.2,0.8]}'",),
        preconditions=_STATE_PRECONDITION,
        invariants=("Bounds must remain inside the original search space.",),
        related_commands=("suggest", "incumbent"),
        result=ResultSpec("object", "The updated study summary."),
        related_help_topics=("space",),
    ),
    CommandSpec(
        name="set-objectives",
        category=CommandCategory.RECONFIGURE,
        summary="Replace optimization objectives.",
        description=(
            "Replace the complete persisted objective specification and reconcile "
            "the acquisition with the resulting objective mode."
        ),
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--objectives",
                "Map from metric names to optimization directions.",
                ArgumentValueType.JSON,
                required=True,
                dest="objectives",
            ),
        ),
        handler="lenz.adapters.cli:_set_objectives",
        effects=CommandEffects(
            StateEffect.WRITE,
            ModelEffect.NEVER,
            requires_surrogate=False,
        ),
        examples=(
            "lenz set-objectives --state study.json "
            '--objectives \'{"performance":"maximize"}\'',
        ),
        preconditions=_STATE_PRECONDITION,
        invariants=(
            "At least one objective is required.",
            "A single/multi-objective mode change maps logei to logehvi, lognei "
            "to lognehvi, and the reverse mappings when returning to one objective.",
            "Other incompatible acquisitions reset to the new mode default; "
            "acquisition parameters are cleared whenever the acquisition changes.",
        ),
        related_commands=("set-reference-point", "suggest"),
        result=ResultSpec("object", "The updated study summary."),
        related_help_topics=("outcomes",),
    ),
    CommandSpec(
        name="set-reference-point",
        category=CommandCategory.RECONFIGURE,
        summary="Set the multi-objective reference point.",
        description="Replace the persisted multi-objective reference point.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--reference-point",
                "Reference point keyed by objective metric.",
                ArgumentValueType.JSON_OR_NULL,
                required=True,
                dest="reference_point",
            ),
        ),
        handler="lenz.adapters.cli:_set_reference_point",
        effects=CommandEffects(
            StateEffect.WRITE,
            ModelEffect.NEVER,
            requires_surrogate=True,
        ),
        examples=(
            "lenz set-reference-point --state study.json "
            '--reference-point \'{"quality":0.0,"cost":1.0}\'',
        ),
        preconditions=_STATE_PRECONDITION,
        invariants=(
            "The reference point applies only to multi-objective state.",
            "A null reference point clears the persisted reference point.",
        ),
        related_commands=("set-objectives", "pareto"),
        result=ResultSpec("object", "The updated study summary."),
        related_help_topics=("outcomes",),
    ),
    CommandSpec(
        name="set-constraints",
        category=CommandCategory.RECONFIGURE,
        summary="Replace outcome constraints.",
        description="Replace the complete persisted outcome-constraint specification.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--constraints",
                "Array of outcome constraint specifications.",
                ArgumentValueType.JSON,
                required=True,
                dest="constraints",
            ),
        ),
        handler="lenz.adapters.cli:_set_constraints",
        effects=CommandEffects(
            StateEffect.WRITE,
            ModelEffect.NEVER,
            requires_surrogate=False,
        ),
        examples=(
            "lenz set-constraints --state study.json "
            '--constraints \'[{"metric":"memory","upper":100}]\'',
        ),
        preconditions=_STATE_PRECONDITION,
        invariants=(
            "Passing an empty array removes all constraints.",
            "A non-empty constrained single-objective study requires logei, "
            "lognei, or sobol as its persisted acquisition.",
        ),
        related_commands=("suggest", "status"),
        result=ResultSpec("object", "The updated study summary."),
        related_help_topics=("outcomes",),
    ),
    CommandSpec(
        name="set-kernel",
        category=CommandCategory.RECONFIGURE,
        summary="Set the default kernel or one outcome override.",
        description="Set, validate, or remove a persisted kernel expression.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--outcome",
                "Outcome receiving an override; omit for the default.",
                ArgumentValueType.STRING,
                dest="outcome",
            ),
            ArgumentSpec(
                "--kernel",
                "Kernel expression, or null to remove an override.",
                ArgumentValueType.JSON_OR_NULL,
                required=True,
                dest="kernel",
            ),
            ArgumentSpec(
                "--dry-run",
                "Validate and canonicalize without saving.",
                ArgumentValueType.BOOLEAN,
                dest="dry_run",
                action=ArgumentAction.STORE_TRUE,
                default=False,
            ),
        ),
        handler="lenz.adapters.cli:_set_kernel",
        effects=CommandEffects(
            StateEffect.CONDITIONAL_WRITE,
            ModelEffect.NEVER,
            requires_surrogate=True,
        ),
        examples=(
            "lenz set-kernel --state study.json --outcome latency "
            '--kernel \'{"kernel":"matern","dimensions":["size"]}\'',
            "lenz set-kernel --state study.json --outcome latency --kernel null",
        ),
        preconditions=_STATE_PRECONDITION,
        invariants=(
            "Omitting --outcome changes the study default.",
            "A null kernel removes an outcome override.",
            "--dry-run never writes the state file.",
        ),
        related_commands=("diagnostics", "predict"),
        result=ResultSpec(
            "object",
            "Canonical kernel details and whether the state was saved.",
        ),
        related_help_topics=("kernel", "outcomes", "space"),
    ),
    CommandSpec(
        name="set-tracked-metrics",
        category=CommandCategory.RECONFIGURE,
        summary="Replace the auxiliary metrics modeled by the study.",
        description="Replace the complete persisted set of auxiliary modeled metrics.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--metrics",
                "Complete array of tracked metric names.",
                ArgumentValueType.JSON,
                required=True,
                dest="metrics",
            ),
        ),
        handler="lenz.adapters.cli:_set_tracked_metrics",
        effects=CommandEffects(
            StateEffect.WRITE,
            ModelEffect.NEVER,
            requires_surrogate=True,
        ),
        examples=(
            "lenz set-tracked-metrics --state study.json "
            '--metrics \'["duration","memory"]\'',
        ),
        preconditions=_STATE_PRECONDITION,
        invariants=(
            "Tracked metrics do not affect objectives, constraints, or acquisition.",
            "Passing an empty array removes all tracked metrics.",
            "Metrics referenced by initial datasets or kernel overrides must remain modeled.",
        ),
        related_commands=("predict", "status"),
        result=ResultSpec(
            "object",
            "Whether tracked metrics changed and the persisted metric names.",
        ),
        related_help_topics=("outcomes",),
    ),
    CommandSpec(
        name="predict",
        category=CommandCategory.PROBE,
        summary="Predict selected outcomes for configurations.",
        description="Predict objective, constraint, or tracked outcomes for configurations.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--config",
                "One complete configuration; mutually exclusive with --configs.",
                ArgumentValueType.JSON,
                dest="config",
            ),
            ArgumentSpec(
                "--configs",
                "Non-empty array of complete configurations; mutually exclusive "
                "with --config.",
                ArgumentValueType.JSON,
                dest="configs",
            ),
            ArgumentSpec(
                "--metrics",
                "Array of objective, constraint, or tracked metric names.",
                ArgumentValueType.JSON,
                dest="metrics",
            ),
        ),
        handler="lenz.adapters.cli:_predict",
        effects=CommandEffects(
            StateEffect.READ,
            ModelEffect.MAY_FIT_OR_REUSE,
            requires_surrogate=True,
        ),
        examples=(
            "lenz predict --state study.json --config '{\"x\":0.5}'",
            "lenz predict --state study.json --configs '[{\"x\":0.5}]' "
            "--metrics '[\"duration\"]'",
        ),
        preconditions=_STATE_PRECONDITION,
        invariants=(
            "Exactly one of --config or --configs is required.",
            "Prediction does not change optimization behavior.",
            "Omitting --metrics predicts every fit-ready modeled outcome.",
            "An explicit --metrics array must be non-empty, unique, modeled, and fit-ready.",
        ),
        related_commands=("diagnostics", "status"),
        result=ResultSpec(
            "array<object>",
            "Per-configuration predictive statistics for selected outcomes.",
        ),
        related_help_topics=("space", "outcomes", "protocol"),
        mutually_exclusive_argument_groups=(
            MutuallyExclusiveArgumentGroup(("--config", "--configs"), required=True),
        ),
    ),
    CommandSpec(
        name="score",
        category=CommandCategory.PROBE,
        summary="Evaluate acquisition values for configurations.",
        description="Evaluate selected acquisition functions at complete configurations.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--config",
                "One complete configuration; mutually exclusive with --configs.",
                ArgumentValueType.JSON,
                dest="config",
            ),
            ArgumentSpec(
                "--configs",
                "Non-empty array of complete configurations; mutually exclusive "
                "with --config.",
                ArgumentValueType.JSON,
                dest="configs",
            ),
            ArgumentSpec(
                "--acqf",
                "Acquisition functions to evaluate.",
                ArgumentValueType.COMMA_SEPARATED_STRINGS,
                dest="acqf",
            ),
        ),
        handler="lenz.adapters.cli:_score",
        effects=CommandEffects(
            StateEffect.READ,
            ModelEffect.MAY_FIT_OR_REUSE,
            requires_surrogate=True,
        ),
        examples=(
            "lenz score --state study.json --config '{\"x\":0.5}'",
            'lenz score --state study.json --configs \'[{"x":0.25},{"x":0.75}]\'',
        ),
        preconditions=_STATE_PRECONDITION,
        invariants=(
            "Exactly one of --config or --configs is required.",
            "Score is available only for single-objective studies.",
            "Sobol cannot be scored because it is a sampler rather than a point utility.",
            "With constraints, only the configured acquisition may be scored.",
        ),
        related_commands=("suggest", "set-acqf"),
        result=ResultSpec(
            "array<object>",
            "Per-configuration acquisition values keyed by acquisition function.",
        ),
        related_help_topics=("space", "acquisition", "protocol"),
        mutually_exclusive_argument_groups=(
            MutuallyExclusiveArgumentGroup(("--config", "--configs"), required=True),
        ),
    ),
    CommandSpec(
        name="incumbent",
        category=CommandCategory.PROBE,
        summary="Return the current best observed trial.",
        description="Return the best observed trial, optionally within active bounds.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--in-bounds",
                "Restrict selection to the persisted active bounds.",
                ArgumentValueType.BOOLEAN,
                dest="in_bounds",
                action=ArgumentAction.STORE_TRUE,
                default=False,
            ),
        ),
        handler="lenz.adapters.cli:_incumbent",
        effects=CommandEffects(
            StateEffect.READ,
            ModelEffect.NEVER,
            requires_surrogate=False,
        ),
        examples=("lenz incumbent --state study.json",),
        preconditions=_STATE_PRECONDITION,
        invariants=("Only observed trials can be incumbents.",),
        related_commands=("pareto", "trials"),
        result=ResultSpec("object", "The serialized best observed trial."),
        related_help_topics=("outcomes", "protocol"),
    ),
    CommandSpec(
        name="pareto",
        category=CommandCategory.PROBE,
        summary="Return the observed Pareto frontier.",
        description="Return observed trials on the current Pareto frontier.",
        arguments=(_STATE_ARGUMENT,),
        handler="lenz.adapters.cli:_pareto",
        effects=CommandEffects(
            StateEffect.READ,
            ModelEffect.NEVER,
            requires_surrogate=False,
        ),
        examples=("lenz pareto --state study.json",),
        preconditions=_STATE_PRECONDITION,
        invariants=("Tracked metrics do not affect Pareto membership.",),
        related_commands=("incumbent", "trials"),
        result=ResultSpec(
            "array<object>",
            "Serialized observed trials on the Pareto frontier.",
        ),
        related_help_topics=("outcomes", "protocol"),
    ),
    CommandSpec(
        name="trials",
        category=CommandCategory.PROBE,
        summary="Return the complete trial log.",
        description="Return trials in log order across all lifecycle statuses.",
        arguments=(_STATE_ARGUMENT,),
        handler="lenz.adapters.cli:_trials",
        effects=CommandEffects(
            StateEffect.READ,
            ModelEffect.NEVER,
            requires_surrogate=False,
        ),
        examples=("lenz trials --state study.json",),
        preconditions=_STATE_PRECONDITION,
        invariants=("All trial statuses are included.",),
        related_commands=("status", "incumbent"),
        result=ResultSpec(
            "array<object>",
            "Serialized trials in log order across all lifecycle statuses.",
        ),
        related_help_topics=("protocol",),
    ),
    CommandSpec(
        name="diagnostics",
        category=CommandCategory.PROBE,
        summary="Compute fitted-model diagnostics.",
        description="Compute fitted-model diagnostics for one selected outcome.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--num-sobol-samples",
                "Number of Sobol samples used by diagnostics.",
                ArgumentValueType.INTEGER,
                dest="num_sobol",
                default=1024,
            ),
            ArgumentSpec(
                "--outcome",
                "Outcome to diagnose; defaults to the primary objective.",
                ArgumentValueType.STRING,
                dest="outcome",
            ),
        ),
        handler="lenz.adapters.cli:_diagnostics",
        effects=CommandEffects(
            StateEffect.READ,
            ModelEffect.MAY_FIT_OR_REUSE,
            requires_surrogate=True,
        ),
        examples=("lenz diagnostics --state study.json --outcome latency",),
        preconditions=_STATE_PRECONDITION,
        invariants=(
            "Diagnostics may fit models but never persist state changes.",
            "cv_r2 is leave-one-out predictive fit.",
            "Results include cv_r2, noise, outputscale, lengthscales, kernel_components, and sensitivity.",
        ),
        related_commands=("predict", "status"),
        result=ResultSpec("object", "Fitted-model diagnostics for one outcome."),
        related_help_topics=("kernel", "outcomes", "protocol"),
    ),
    CommandSpec(
        name="status",
        category=CommandCategory.PROBE,
        summary="Inspect state configuration and readiness.",
        description="Inspect a study summary or selected kernel, outcome, and trial details.",
        arguments=(
            _STATE_ARGUMENT,
            ArgumentSpec(
                "--kernel",
                "Include kernel configuration.",
                ArgumentValueType.BOOLEAN,
                dest="kernel",
                action=ArgumentAction.STORE_TRUE,
                default=False,
            ),
            ArgumentSpec(
                "--outcome",
                "Restrict requested details to one outcome.",
                ArgumentValueType.STRING,
                dest="outcome",
            ),
            ArgumentSpec(
                "--outcomes",
                "Include outcome roles and fit readiness.",
                ArgumentValueType.BOOLEAN,
                dest="outcomes",
                action=ArgumentAction.STORE_TRUE,
                default=False,
            ),
            ArgumentSpec(
                "--trials",
                "Include trial status information.",
                ArgumentValueType.BOOLEAN,
                dest="trials",
                action=ArgumentAction.STORE_TRUE,
                default=False,
            ),
        ),
        handler="lenz.adapters.cli:_status",
        effects=CommandEffects(
            StateEffect.READ,
            ModelEffect.NEVER,
            requires_surrogate=False,
        ),
        examples=("lenz status --state study.json --outcomes --trials",),
        preconditions=_STATE_PRECONDITION,
        invariants=(
            "Status filters are composable.",
            "--outcome requires --kernel or --outcomes.",
            "Status never fits a model.",
        ),
        related_commands=("trials", "diagnostics"),
        result=ResultSpec("object", "A study summary or selected status sections."),
        related_help_topics=("kernel", "outcomes", "protocol"),
    ),
)


COMMAND_BY_NAME: dict[str, CommandSpec] = {spec.name: spec for spec in COMMAND_SPECS}
COMMANDS: tuple[str, ...] = tuple(spec.name for spec in COMMAND_SPECS)
SURROGATE_COMMANDS: frozenset[str] = frozenset(
    spec.name for spec in COMMAND_SPECS if spec.effects.requires_surrogate
)


def get_command_spec(name: str) -> CommandSpec:
    """Return the canonical specification for a public command."""

    return COMMAND_BY_NAME[name]


def visible_command_specs(no_surrogate: bool) -> tuple[CommandSpec, ...]:
    """Return public command specs allowed by the active binary mode."""

    if not no_surrogate:
        return COMMAND_SPECS
    return tuple(spec for spec in COMMAND_SPECS if not spec.effects.requires_surrogate)


def _argparse_type(value_type: ArgumentValueType) -> type[int] | type[float] | None:
    if value_type == ArgumentValueType.INTEGER:
        return int
    if value_type == ArgumentValueType.NUMBER:
        return float
    return None


class _ArgumentTarget(Protocol):
    def add_argument(self, *args: str, **kwargs: Any) -> argparse.Action:
        pass


def _add_argument(parser: _ArgumentTarget, spec: ArgumentSpec) -> None:
    options: dict[str, Any] = {
        "required": spec.required,
        "help": spec.description,
    }
    if spec.dest is not None:
        options["dest"] = spec.dest
    value_type = _argparse_type(spec.value_type)
    if value_type is not None:
        options["type"] = value_type
    if spec.action != ArgumentAction.STORE:
        options["action"] = spec.action.value
    if spec.default is not UNSET:
        options["default"] = _serialized_value(spec.default)
    if spec.choices:
        options["choices"] = spec.choices
    if spec.nargs is not None:
        options["nargs"] = spec.nargs
    if spec.const is not UNSET:
        options["const"] = spec.const
    if spec.metavar is not None:
        options["metavar"] = spec.metavar
    parser.add_argument(spec.flag, **options)


def build_command_parser(spec: CommandSpec) -> argparse.ArgumentParser:
    """Build a parser solely from one canonical command specification."""

    parser = _RaisingArgumentParser(
        prog=f"lenz {spec.name}",
        description=spec.description,
        add_help=False,
        allow_abbrev=False,
    )
    group_by_flag: dict[str, _ArgumentTarget] = {}
    argument_flags = {argument.flag for argument in spec.arguments}
    for group_spec in spec.mutually_exclusive_argument_groups:
        unknown = set(group_spec.flags) - argument_flags
        if unknown:
            raise ValueError(
                f"command '{spec.name}' argument group references unknown flags: "
                f"{sorted(unknown)}"
            )
        group = parser.add_mutually_exclusive_group(required=group_spec.required)
        for flag in group_spec.flags:
            if flag in group_by_flag:
                raise ValueError(
                    f"command '{spec.name}' argument '{flag}' belongs to multiple groups"
                )
            group_by_flag[flag] = group
    for argument in spec.arguments:
        _add_argument(group_by_flag.get(argument.flag, parser), argument)
    return parser


def parse_command_args(spec: CommandSpec, argv: Sequence[str]) -> argparse.Namespace:
    """Parse one command without writing to stderr or terminating the process."""

    return build_command_parser(spec).parse_args(argv)


def _serialized_value(value: object) -> object:
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, list):
        return list(value)
    return value


def _argument_metadata(spec: ArgumentSpec) -> dict[str, object]:
    result: dict[str, object] = {
        "flag": spec.flag,
        "type": spec.value_type.value,
        "required": spec.required,
        "description": spec.description,
        "dest": spec.dest,
        "action": spec.action.value,
    }
    if spec.default is not UNSET:
        result["default"] = _serialized_value(spec.default)
    if spec.choices:
        result["choices"] = list(spec.choices)
    if spec.nargs is not None:
        result["nargs"] = spec.nargs
    if spec.const is not UNSET:
        result["const"] = _serialized_value(spec.const)
    if spec.metavar is not None:
        result["metavar"] = spec.metavar
    return result


def command_metadata(spec: CommandSpec) -> dict[str, object]:
    """Serialize one command into deterministic schema-v1 metadata."""

    effects: dict[str, object] = {
        "state": spec.effects.state.value,
        "model": spec.effects.model.value,
        "requires_surrogate": spec.effects.requires_surrogate,
    }
    if spec.effects.trial_transition is not None:
        effects["trial_transition"] = spec.effects.trial_transition.value
    return {
        "schema_version": CLI_SCHEMA_VERSION,
        "name": spec.name,
        "category": spec.category.value,
        "summary": spec.summary,
        "description": spec.description,
        "arguments": [_argument_metadata(argument) for argument in spec.arguments],
        "mutually_exclusive_argument_groups": [
            {
                "flags": list(group.flags),
                "required": group.required,
            }
            for group in spec.mutually_exclusive_argument_groups
        ],
        "effects": effects,
        "examples": list(spec.examples),
        "preconditions": list(spec.preconditions),
        "invariants": list(spec.invariants),
        "related_commands": list(spec.related_commands),
        "related_help_topics": list(spec.related_help_topics),
        "result": {
            "shape": spec.result.shape,
            "description": spec.result.description,
        },
    }


def registry_metadata(specs: Sequence[CommandSpec]) -> dict[str, object]:
    """Serialize an ordered visible registry into deterministic schema-v1 metadata."""

    commands: list[dict[str, object]] = []
    for spec in specs:
        metadata = command_metadata(spec)
        metadata.pop("schema_version")
        commands.append(metadata)
    return {"schema_version": CLI_SCHEMA_VERSION, "commands": commands}
