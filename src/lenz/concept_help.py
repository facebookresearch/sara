# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Import-light factual help topics for reusable Lenz CLI value languages."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from lenz.acquisition_contract import (
    AcquisitionName,
    DEFAULT_MULTI_OBJECTIVE_ACQF,
    DEFAULT_SINGLE_OBJECTIVE_ACQF,
    MULTI_OBJECTIVE_ACQFS,
    MULTI_OBJECTIVE_ACQUISITIONS,
    SINGLE_OBJECTIVE_ACQFS,
    SINGLE_OBJECTIVE_ACQUISITIONS,
)
from lenz.contract import CommandSpec
from lenz.kernel_contract import (
    DEFAULT_MATERN_NU,
    SUPPORTED_KERNEL_KINDS,
    SUPPORTED_KERNEL_OPERATORS,
    SUPPORTED_MATERN_NU,
)


@dataclass(frozen=True)
class HelpSection:
    """One ordered group of factual statements in a conceptual help topic."""

    heading: str
    facts: tuple[str, ...]


@dataclass(frozen=True)
class HelpExample:
    """One labeled literal example."""

    description: str
    value: str


@dataclass(frozen=True)
class StaticHelpTopic:
    """Static topic content rendered identically for human and JSON discovery."""

    name: str
    summary: str
    heading: str
    description: str
    sections: tuple[HelpSection, ...]
    examples: tuple[HelpExample, ...]
    details: Mapping[str, object]

    def metadata(
        self,
        specs: Sequence[CommandSpec],
        *,
        no_surrogate: bool,
    ) -> dict[str, object]:
        """Return the topic-specific portion of schema-v1 help metadata."""

        _ = specs, no_surrogate
        return {
            "description": self.description,
            "sections": [
                {"heading": section.heading, "facts": list(section.facts)}
                for section in self.sections
            ],
            "examples": [
                {"description": example.description, "value": example.value}
                for example in self.examples
            ],
            "details": {key: _json_value(value) for key, value in self.details.items()},
        }

    def human(
        self,
        specs: Sequence[CommandSpec],
        *,
        no_surrogate: bool,
    ) -> str:
        """Render terminal help without importing model dependencies."""

        _ = specs, no_surrogate
        lines = [self.heading, "", self.description]
        for section in self.sections:
            lines.extend(["", f"{section.heading}:"])
            lines.extend(f"  - {fact}" for fact in section.facts)
        lines.extend(["", "Examples:"])
        for example in self.examples:
            lines.extend(
                [
                    f"  {example.description}:",
                    f"    {example.value}",
                ]
            )
        return "\n".join(lines) + "\n"

    def markdown(self) -> str:
        """Render the full factual topic for the generated human reference."""

        lines = [self.description]
        for section in self.sections:
            lines.extend(["", f"#### {section.heading}", ""])
            lines.extend(f"- {fact}" for fact in section.facts)
        lines.extend(["", "#### Examples", ""])
        for example in self.examples:
            lines.extend(
                [
                    example.description + ":",
                    "",
                    "```text",
                    example.value,
                    "```",
                    "",
                ]
            )
        return "\n".join(lines).rstrip()


def _json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    return value


def _compact_json(value: object) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _acquisition_fact(acquisition: AcquisitionName) -> str:
    implementations = " / ".join(
        f"`{implementation}`" for implementation in acquisition.implementations
    )
    return f"`{acquisition.shorthand}` - {acquisition.full_name} ({implementations})."


_GROUPED_KERNEL_EXAMPLE: dict[str, object] = {
    "composition": "product",
    "default": {"kernel": "matern", "nu": 2.5},
    "by_dimension": {"learning_rate": {"kernel": "rbf"}},
}

_NESTED_KERNEL_EXAMPLE: dict[str, object] = {
    "op": "add",
    "terms": [
        {
            "kernel": "matern",
            "dimensions": ["embedding_dim", "dataset_size"],
        },
        {
            "op": "product",
            "terms": [
                {"kernel": "rbf", "dimensions": ["learning_rate"]},
                {
                    "kernel": "categorical",
                    "dimensions": ["optimizer"],
                },
            ],
        },
    ],
}

_OUTCOME_KERNEL_EXAMPLE: dict[str, object] = {
    "kernel": "matern",
    "nu": 1.5,
    "dimensions": ["embedding_dim", "dataset_size"],
}

KERNEL_TOPIC = StaticHelpTopic(
    name="kernel",
    summary="Kernel expressions, composition, grouping, and outcome policy.",
    heading="Lenz kernel configuration",
    description=(
        "Kernel expressions configure the GPyTorch covariance module for modeled "
        "objective, constraint, and tracked outcomes. Kernel configuration does not "
        "fit a model."
    ),
    sections=(
        HelpSection(
            "Interfaces",
            (
                "create --kernel accepts an expression, a {default, by_outcome} policy, or null.",
                "set-kernel accepts an expression or null, with optional --outcome and --dry-run.",
                "status --kernel inspects configured and resolved policy; diagnostics reports fitted kernel components.",
            ),
        ),
        HelpSection(
            "Expression forms",
            (
                'A leaf is {"kernel": NAME, "dimensions": [NAME, ...]} and may include Matern nu.',
                'A composite is {"op": "add"|"product", "terms": [EXPRESSION, ...]}.',
                "Grouped shorthand uses composition, default, and optional by_dimension fields.",
                "A create-time policy uses default plus by_outcome; an unwrapped expression becomes the study default.",
            ),
        ),
        HelpSection(
            "Leaf rules",
            (
                "kernel is matern, rbf, or categorical.",
                "dimensions is a non-empty array of unique search-space dimension names.",
                "A leaf with multiple dimensions is one ARD kernel over those dimensions.",
                "Matern nu defaults to 2.5 and may be 0.5, 1.5, or 2.5.",
                "nu is rejected for rbf and categorical kernels.",
                "categorical accepts only unordered choices; matern and rbf accept ranges and ordered choices.",
                "Dimensions omitted from an outcome expression do not affect that outcome GP.",
            ),
        ),
        HelpSection(
            "Composite rules",
            (
                "op is add or product and terms contains at least two expressions.",
                "Compositions may be nested; nested occurrences of the same operator are flattened.",
                "A dimension may occur in multiple branches, and a composite need not cover every search-space dimension.",
            ),
        ),
        HelpSection(
            "Grouped shorthand",
            (
                "composition and default are required; by_dimension defaults to an empty object.",
                "Every search-space dimension is included.",
                "default applies without an override, except an unordered choice automatically receives categorical.",
                "Dimensions with the same kernel and Matern nu are combined into one ARD leaf.",
                "If all dimensions share one specification, the canonical result is one leaf.",
            ),
        ),
        HelpSection(
            "Outcome policy",
            (
                "An outcome override takes precedence over the study default, which takes precedence over BoTorch's built-in default.",
                "set-kernel without --outcome changes only the study default.",
                "set-kernel with --outcome changes or removes only that modeled outcome override.",
                "set-kernel --outcome NAME --kernel null removes that override so the outcome inherits the study default.",
                "A null study default preserves existing outcome overrides; create-time by_outcome values must be expressions, not null.",
                "--dry-run validates and canonicalizes without writing; status --kernel inspects the persisted policy without fitting.",
            ),
        ),
        HelpSection(
            "Canonicalization",
            (
                "Leaf dimensions are ordered by search-space order and omitted Matern nu is emitted as 2.5.",
                "Grouped shorthand is expanded and persisted as a leaf or composite expression.",
                "Same-operator nesting is flattened and explicit composite term order is preserved.",
                "Explicit leaves are not merged or deduplicated; use grouped shorthand for automatic collapsing.",
            ),
        ),
        HelpSection(
            "Status and diagnostics",
            (
                "status --kernel returns default, by_outcome, and resolved policy for every modeled outcome.",
                "status --kernel --outcome NAME returns the resolved kernel and source: override, default, or botorch_default.",
                "status never fits a model; diagnostics --outcome NAME may fit and reports kernel_components and hyperparameters.",
            ),
        ),
    ),
    examples=(
        HelpExample(
            "Collapse same-spec dimensions and validate without saving",
            "lenz set-kernel --state study.json --dry-run "
            f"--kernel '{_compact_json(_GROUPED_KERNEL_EXAMPLE)}'",
        ),
        HelpExample(
            "Use explicit nested addition and multiplication",
            "lenz set-kernel --state study.json "
            f"--kernel '{_compact_json(_NESTED_KERNEL_EXAMPLE)}'",
        ),
        HelpExample(
            "Override one outcome with a subset of dimensions",
            "lenz set-kernel --state study.json --outcome duration "
            f"--kernel '{_compact_json(_OUTCOME_KERNEL_EXAMPLE)}'",
        ),
        HelpExample(
            "Remove one outcome override",
            "lenz set-kernel --state study.json --outcome duration --kernel null",
        ),
    ),
    details={
        "kernel_kinds": SUPPORTED_KERNEL_KINDS,
        "operators": SUPPORTED_KERNEL_OPERATORS,
        "matern_nu": {
            "allowed": SUPPORTED_MATERN_NU,
            "default": DEFAULT_MATERN_NU,
        },
        "dimension_compatibility": {
            "matern": ("range", "ordered_choice"),
            "rbf": ("range", "ordered_choice"),
            "categorical": ("unordered_choice",),
        },
        "expression_forms": ("leaf", "composite", "grouped_shorthand"),
        "policy_precedence": (
            "outcome_override",
            "study_default",
            "botorch_default",
        ),
        "canonicalization": {
            "leaf_dimension_order": "search_space",
            "materialize_matern_nu_default": True,
            "flatten_same_operator": True,
            "preserve_composite_term_order": True,
            "merge_explicit_leaves": False,
            "expand_grouped_shorthand": True,
        },
        "expression_examples": (
            _GROUPED_KERNEL_EXAMPLE,
            _NESTED_KERNEL_EXAMPLE,
            _OUTCOME_KERNEL_EXAMPLE,
        ),
    },
)


SPACE_TOPIC = StaticHelpTopic(
    name="space",
    summary="Search-space, configuration, bounds, and neighborhood JSON forms.",
    heading="Lenz search spaces and configurations",
    description=(
        "A search space is a JSON object keyed by dimension name. Configurations, "
        "bounds, and local neighborhoods use those same names and original units."
    ),
    sections=(
        HelpSection(
            "Range dimensions",
            (
                "kind defaults to range; a range requires lower and upper, and upper must exceed lower.",
                "type is float or int and defaults to float.",
                "step is optional and must be positive; an int range without step uses a unit grid.",
                "log_scale defaults to false and requires a positive lower bound when true.",
            ),
        ),
        HelpSection(
            "Choice dimensions",
            (
                "A choice requires kind=choice and a non-empty values array.",
                "ordered defaults to false.",
                "An ordered choice is modeled ordinally; an unordered choice is categorical.",
            ),
        ),
        HelpSection(
            "Configurations and bounds",
            (
                "A complete configuration maps every dimension name to one value in original units.",
                "A bounds object maps selected range names to [lower, upper] inside the original domain.",
                "set-bounds persists and merges overrides; suggest --bounds applies only to that call.",
                "submit records the exact configuration that observe or fail must "
                "later match; withdraw instead identifies the submitted trial by trial_id.",
            ),
        ),
        HelpSection(
            "Local neighborhoods",
            (
                "Bare --around applies --radius to every range and pins choices at the incumbent.",
                'Per-dimension directives are a radius number, {"radius": NUMBER}, {"fix": VALUE}, or a list of allowed choice values.',
                "An omitted dimension in a per-dimension --around object is pinned at the incumbent.",
                "A radius is a domain-width fraction in (0, 1]; --around takes precedence over --bounds.",
            ),
        ),
    ),
    examples=(
        HelpExample(
            "Mixed search space",
            '{"embedding_dim":{"kind":"range","lower":16,"upper":256,'
            '"type":"int"},"learning_rate":{"kind":"range","lower":0.0001,'
            '"upper":0.1,"log_scale":true},"optimizer":{"kind":"choice",'
            '"values":["adam","sgd"],"ordered":false}}',
        ),
        HelpExample(
            "Complete configuration",
            '{"embedding_dim":128,"learning_rate":0.001,"optimizer":"adam"}',
        ),
        HelpExample(
            "Per-dimension local neighborhood",
            'lenz suggest --state study.json --around \'{"embedding_dim":{"radius":0.2},"learning_rate":0.1,"optimizer":["adam"]}\'',
        ),
    ),
    details={
        "dimension_kinds": ("range", "choice"),
        "range_type_values": ("float", "int"),
        "range_defaults": {"type": "float", "step": None, "log_scale": False},
        "choice_defaults": {"ordered": False},
        "around_directives": ("radius", "fix", "choice_values"),
        "radius_interval": {"lower_exclusive": 0.0, "upper_inclusive": 1.0},
    },
)


OUTCOMES_TOPIC = StaticHelpTopic(
    name="outcomes",
    summary="Objective, constraint, tracked-metric, and reference-point schemas.",
    heading="Lenz outcomes and metrics",
    description=(
        "An outcome is a metric modeled as an objective, constraint, tracked metric, "
        "or a combination of those roles. One GP is built per modeled metric."
    ),
    sections=(
        HelpSection(
            "Objectives",
            (
                "Objectives are a non-empty object from metric name to minimize or maximize.",
                "One objective runs single-objective optimization; two or more run multi-objective optimization.",
                "The first objective is the primary single-objective view used by commands that require one metric.",
            ),
        ),
        HelpSection(
            "Constraints",
            (
                "Constraints are an array of objects with metric and at least one of lower or upper.",
                "A constraint is feasible when lower <= metric <= upper in original units.",
                "If both bounds are present, lower must not exceed upper.",
            ),
        ),
        HelpSection(
            "Tracked metrics",
            (
                "Tracked metrics are unique non-empty metric names modeled for prediction and diagnostics.",
                "They do not affect acquisition, feasibility, incumbent selection, or Pareto membership.",
                "Tracked metric values may be absent from individual observations; [] clears the tracked set.",
            ),
        ),
        HelpSection(
            "Observations and reference points",
            (
                "observe metrics must include every objective and constraint metric under its declared name; tracked metrics are optional.",
                "A multi-objective reference point contains exactly every objective metric with a finite value in original units.",
                "A null reference point restores inference; reference points are invalid for single-objective studies.",
            ),
        ),
        HelpSection(
            "Configuration-dependent crashes",
            (
                "fail --kind crash records that the evaluated configuration caused missing objective metrics; fail defaults to kind other.",
                "Each objective GP is fitted only on successful evidence, then "
                "conditioned without refitting on one virtual value per unique "
                "crash configuration.",
                "For minimization the virtual value is min(max(mean, best) + 2 * "
                "standard deviation, worst); maximization reverses the direction.",
                "Virtual crash values are derived at each model fit and are never "
                "measured metrics, incumbents, Pareto points, or acquisition baselines.",
            ),
        ),
        HelpSection(
            "Initial outcome datasets",
            (
                "Each --initial-dataset file is a version-1 JSON object for exactly one declared metric.",
                "observations is an array of complete config, finite value, and optional source objects.",
                "A metric may have one initial dataset file; combine multiple observations in that file.",
                "Initial data informs its outcome GP but is not added to the trial log.",
            ),
        ),
    ),
    examples=(
        HelpExample(
            "Objectives and constraints",
            '--objectives \'{"quality":"maximize","cost":"minimize"}\' --constraints \'[{"metric":"memory","upper":100}]\'',
        ),
        HelpExample(
            "Tracked metrics",
            'lenz set-tracked-metrics --state study.json --metrics \'["duration","memory"]\'',
        ),
        HelpExample(
            "Configuration-dependent crash",
            "lenz fail --state study.json --config '{\"batch_size\":4096}' --kind crash",
        ),
        HelpExample(
            "Version-1 initial dataset",
            '{"version":1,"metric":"duration","source":"historical","observations":[{"config":{"x":0.5},"value":12.4}]}',
        ),
    ),
    details={
        "roles": ("objective", "constraint", "tracked"),
        "objective_directions": ("minimize", "maximize"),
        "constraint_fields": {
            "required": ("metric",),
            "at_least_one": ("lower", "upper"),
        },
        "tracked_affects_optimization": False,
        "observation_required_roles": ("objective", "constraint"),
        "observation_optional_roles": ("tracked",),
        "initial_dataset_version": 1,
        "crash_constraint": {
            "failure_kind": "crash",
            "gamma": 2.0,
            "hyperparameters_refit": False,
            "virtual_values_are_observations": False,
        },
    },
)


ACQUISITION_TOPIC = StaticHelpTopic(
    name="acquisition",
    summary="Acquisition names, mode resolution, batching, and scoring behavior.",
    heading="Lenz acquisition functions",
    description=(
        "An acquisition function converts fitted posterior beliefs into a criterion "
        "for selecting the next candidate. `set-acqf` changes the persisted policy; "
        "`suggest --acqf` selects one for a single suggestion without persisting it; "
        "`score` evaluates acquisition utility at supplied configurations. Treat "
        "acquisition selection as a deliberate, revisable decision as evidence and "
        "campaign needs evolve."
    ),
    sections=(
        HelpSection(
            "Names",
            tuple(
                _acquisition_fact(acquisition)
                for acquisition in (
                    *SINGLE_OBJECTIVE_ACQUISITIONS,
                    *MULTI_OBJECTIVE_ACQUISITIONS,
                )
            )
            + ("`sobol` - Sobol sequence sampling (no acquisition value).",),
        ),
        HelpSection(
            "Defaults and objective modes",
            (
                f"`{DEFAULT_SINGLE_OBJECTIVE_ACQF}` is the single-objective default.",
                f"`{DEFAULT_MULTI_OBJECTIVE_ACQF}` is the multi-objective default.",
                "`logehvi` and `lognehvi` are the only exposed hypervolume-improvement acquisitions.",
                "Single-objective and multi-objective acquisition names are mode-specific; incompatible names are rejected.",
                "`ucb` uses beta; an omitted beta has effective value 2.0.",
            ),
        ),
        HelpSection(
            "Batch and pending behavior",
            (
                "q > 1 or submitted pending trials select Monte Carlo q-variants where available.",
                "qmes and qjes use the active search bounds to construct their entropy-search state.",
            ),
        ),
        HelpSection(
            "Constraints and multiple objectives",
            (
                "Before a feasible observation, suggest uses Sobol sampling, "
                "weighted by predicted feasibility once constraint models are ready.",
                "Constrained single-objective studies accept only `logei`, "
                "`lognei`, and `sobol`.",
                "After a feasible observation, `logei` selects "
                "`qLogExpectedImprovement` and `lognei` selects "
                "`qLogNoisyExpectedImprovement`.",
                "In multi-objective mode, `logehvi` selects "
                "`qLogExpectedHypervolumeImprovement` and `lognehvi` selects "
                "`qLogNoisyExpectedHypervolumeImprovement`.",
            ),
        ),
        HelpSection(
            "Scoring",
            (
                "score defaults to the persisted acquisition and accepts a "
                "comma-separated list only for unconstrained single-objective studies.",
                "score rejects sobol because Sobol sampling has no point utility.",
                "With constraints, score accepts only the configured acquisition; multi-objective scoring is unsupported.",
                "Before a feasible constrained observation, score reports qLog probability of feasibility under the prob_feasibility key.",
                "Acquisition values from different families are not comparable; "
                "compare candidates only under the same acquisition, fitted model, "
                "and study state.",
            ),
        ),
    ),
    examples=(
        HelpExample(
            "Set UCB exploration",
            "lenz set-acqf --state study.json --acqf ucb --beta 2",
        ),
        HelpExample(
            "Use UCB for one suggestion",
            "lenz suggest --state study.json --acqf ucb --beta 2",
        ),
        HelpExample(
            "Restore the default single-objective noisy improvement policy",
            "lenz set-acqf --state study.json --acqf lognei",
        ),
        HelpExample(
            "Select noisy hypervolume improvement",
            "lenz set-acqf --state study.json --acqf lognehvi",
        ),
        HelpExample(
            "Compare point utilities",
            "lenz score --state study.json --configs '[{\"x\":0.5}]' --acqf logei,ucb,qpi",
        ),
    ),
    details={
        "single_objective_names": SINGLE_OBJECTIVE_ACQFS,
        "multi_objective_names": MULTI_OBJECTIVE_ACQFS,
        "defaults": {
            "single_objective": DEFAULT_SINGLE_OBJECTIVE_ACQF,
            "multi_objective": DEFAULT_MULTI_OBJECTIVE_ACQF,
        },
        "acquisitions": {
            acquisition.shorthand: {
                "full_name": acquisition.full_name,
                "implementations": acquisition.implementations,
            }
            for acquisition in (
                *SINGLE_OBJECTIVE_ACQUISITIONS,
                *MULTI_OBJECTIVE_ACQUISITIONS,
            )
        },
        "ucb_beta_default": 2.0,
        "constrained_after_feasible": {
            "logei": "qLogExpectedImprovement",
            "lognei": "qLogNoisyExpectedImprovement",
        },
        "qpi_output": {
            "scale": "probability",
            "range": (0.0, 1.0),
            "exponentiate": False,
        },
        "cross_family_values_comparable": False,
        "score_comparison_requires_same": (
            "acquisition",
            "fitted_model",
            "study_state",
        ),
        "score_support": "single_objective",
    },
)


PROTOCOL_TOPIC = StaticHelpTopic(
    name="protocol",
    summary="JSON envelopes, lifecycle records, errors, and process behavior.",
    heading="Lenz command protocol",
    description=(
        "Study commands emit one JSON envelope. Human help emits terminal text; "
        "help with --json uses the same success envelope as study commands."
    ),
    sections=(
        HelpSection(
            "Success and error envelopes",
            (
                'Success is {"ok":true,"command":NAME,"result":VALUE}.',
                'Failure is {"ok":false,"command":NAME,"error":MESSAGE,"error_code":CODE} with optional details.',
                "Inspect ok before consuming result; inspect error_code and details before deciding how to recover.",
            ),
        ),
        HelpSection(
            "Trial records",
            (
                "A trial has trial_id, config, status, metrics, failure_kind, suggested, and acqf fields.",
                "submit creates submitted; observe resolves the exact config to "
                "observed; fail resolves it to failed; withdraw resolves its trial_id "
                "to withdrawn.",
                "Failed and withdrawn trials have no measured metrics; only failures with kind crash condition objective models.",
                "A withdrawn trial records work that was not evaluated; it is no longer a pending point.",
            ),
        ),
        HelpSection(
            "Suggestions and predictions",
            (
                "A suggestion contains config, acquisition_values, trial_id, and acqf; suggest does not submit it.",
                "A prediction contains mean and variance maps, optional prob_feasible, and acquisition_values.",
                "All configuration and metric values are expressed in their original units.",
            ),
        ),
        HelpSection(
            "Operation log",
            (
                "Every study command is recorded by default in <state_dir>/lenz_ops.jsonl.",
                "Set LENZ_OPLOG=0, false, no, or off to disable operation logging for a run.",
            ),
        ),
        HelpSection(
            "Help protocol",
            (
                "lenz --help and lenz help COMMAND are human-readable and daemon-free.",
                "Appending --json returns deterministic schema-v1 metadata in a success envelope.",
                "Help topics use lenz help TOPIC; TOPIC --help is reserved for executable commands and is invalid.",
            ),
        ),
    ),
    examples=(
        HelpExample(
            "Successful result envelope",
            '{"ok":true,"command":"status","result":{...}}',
        ),
        HelpExample(
            "Structured error envelope",
            '{"ok":false,"command":"observe","error":"...","error_code":"invalid_value"}',
        ),
        HelpExample(
            "Machine-readable command contract",
            "lenz help observe --json",
        ),
    ),
    details={
        "success_fields": ("ok", "command", "result"),
        "error_fields": ("ok", "command", "error", "error_code"),
        "optional_error_fields": ("details",),
        "trial_statuses": ("submitted", "observed", "failed", "withdrawn"),
        "help_schema_version": 1,
    },
)


CONCEPT_HELP_TOPICS: tuple[StaticHelpTopic, ...] = (
    ACQUISITION_TOPIC,
    KERNEL_TOPIC,
    OUTCOMES_TOPIC,
    PROTOCOL_TOPIC,
    SPACE_TOPIC,
)
