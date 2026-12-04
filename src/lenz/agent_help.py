# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Import-light agent orientation generated from the Lenz command registry."""

from __future__ import annotations

from collections.abc import Sequence

from lenz.contract import CLI_SCHEMA_VERSION, CommandCategory, CommandSpec


AGENT_HELP_TOPIC = "agent"
AGENT_HELP_SUMMARY = "Show Lenz capabilities and its operating contract for agents."
AGENT_HELP_PURPOSE = (
    "Lenz is a tool for agentic Bayesian optimization. It provides "
    "evaluation-budget-free computational actions that inform each decision "
    "throughout an external-evaluation campaign."
)

CATEGORY_DESCRIPTIONS: dict[CommandCategory, str] = {
    CommandCategory.SETUP: "Establish an optimization study.",
    CommandCategory.PROPOSE: (
        "Request candidates and record their committed evaluation lifecycle."
    ),
    CommandCategory.RECONFIGURE: ("Change persisted study policy and configuration."),
    CommandCategory.PROBE: (
        "Inspect state, trials, predictions, acquisition values, and diagnostics."
    ),
}

CATEGORY_TITLES: dict[CommandCategory, str] = {
    CommandCategory.SETUP: "Setup",
    CommandCategory.PROPOSE: "Propose and evaluate",
    CommandCategory.RECONFIGURE: "Reconfigure",
    CommandCategory.PROBE: "Probe",
}

AGENT_ACTION_CLASS_TITLES: dict[str, str] = {
    "setup": "Setup",
    "computational": "Computational",
    "evaluation_lifecycle": "Evaluation lifecycle",
}

AGENT_ACTION_CLASS_DESCRIPTIONS: dict[str, str] = {
    "setup": "Establish an optimization study.",
    "computational": "Use as much computation as the next decision requires.",
    "evaluation_lifecycle": (
        "External evaluations are the only operations that spend campaign budget."
    ),
}

COMPUTATIONAL_GROUPS: tuple[tuple[str, str, CommandCategory], ...] = (
    ("propose", "Propose", CommandCategory.PROPOSE),
    ("probe", "Probe (read-only)", CommandCategory.PROBE),
    ("reconfigure", "Reconfigure", CommandCategory.RECONFIGURE),
)

DELIBERATION: tuple[str, ...] = (
    (
        "Deliberation is the observable sequence of Lenz actions and backend "
        "responses used to inform the next evaluation decision; it is "
        "evaluation-budget-free and does not refer to hidden chain-of-thought."
    ),
    (
        "After setup, an agent may probe, propose, and reconfigure zero or more "
        "times before committing a configuration and evaluating it."
    ),
    (
        "suggest (and its variants), score, and predict may be called repeatedly "
        "without modifying the trial log or "
        "consuming black-box evaluation budget; the agent may adopt, refine, or "
        "override a proposal before submit."
    ),
    (
        "submit marks an exact configuration pending; observe records real metrics; "
        "fail resolves an unsuccessful evaluation; fail --kind crash identifies a "
        "configuration-dependent failure; withdraw removes submitted work that will "
        "not be evaluated."
    ),
    (
        "Reconfiguration persists optimization-policy changes without discarding "
        "prior evaluations; probes read model and campaign state without changing it."
    ),
    (
        "You decide whether and how to use Lenz's proposals and probes; Lenz supplies "
        "Bayesian optimization state and computations to inform an evaluation decision."
    ),
)

OPERATING_CONTRACT: tuple[str, ...] = (
    "Only real evaluation metrics are observations.",
    "Use `lenz --help` to discover commands and help topics.",
    "Before using a command for the first time, call `lenz help <command> --json`.",
    "Use exact option names; Lenz rejects abbreviated options.",
    (
        "When a command fails, inspect `error`, `error_code`, and any `details`, "
        "then consult its JSON help before retrying."
    ),
    (
        "Use `lenz status` to verify persisted study state instead of inferring "
        "it from earlier commands."
    ),
    "Submit the exact configuration before evaluating it.",
    "If known, always use the full available budget per default.",
    (
        "Resolve submit with observe after success, fail after an evaluation failure, "
        "or withdraw when it will not be evaluated."
    ),
    (
        "Use fail --kind crash only when the configuration caused missing objective "
        "metrics, such as an out-of-memory failure; other failures provide no "
        "surrogate evidence."
    ),
    (
        "Setup establishes the study; propose, reconfigure, and probe are available "
        "throughout the study and are not a prescribed sequence."
    ),
    (
        "Study commands return JSON envelopes. On ok: false, inspect error and "
        "error_code before continuing."
    ),
    (
        "Lenz help and implementation describe CLI and Bayesian optimization "
        "semantics; evaluator and objective semantics are outside the Lenz interface."
    ),
)

DISCOVERY: dict[str, str] = {
    "all_commands": "lenz --help",
    "human_command_help": "lenz help <command>",
    "json_command_help": "lenz help <command> --json",
    "concept_help": "lenz help <topic>",
    "json_agent_help": "lenz help agent --json",
}


def _computational_groups(
    specs: Sequence[CommandSpec],
) -> list[tuple[str, str, list[CommandSpec]]]:
    groups: list[tuple[str, str, list[CommandSpec]]] = []
    for name, title, category in COMPUTATIONAL_GROUPS:
        commands = [
            spec
            for spec in specs
            if spec.category == category and spec.effects.trial_transition is None
        ]
        if commands:
            groups.append((name, title, commands))
    return groups


def _command_metadata(
    spec: CommandSpec,
    *,
    group: str | None = None,
) -> dict[str, str]:
    metadata = {"name": spec.name, "summary": spec.summary}
    if group is not None:
        metadata["group"] = group
    return metadata


def _action_class_metadata(
    category: str,
    commands: list[dict[str, str]],
) -> dict[str, object]:
    return {
        "category": category,
        "title": AGENT_ACTION_CLASS_TITLES[category],
        "description": AGENT_ACTION_CLASS_DESCRIPTIONS[category],
        "commands": commands,
    }


def _action_classes(specs: Sequence[CommandSpec]) -> list[dict[str, object]]:
    setup = [
        _command_metadata(spec)
        for spec in specs
        if spec.category == CommandCategory.SETUP
    ]
    computational = [
        _command_metadata(spec, group=group)
        for group, _title, commands in _computational_groups(specs)
        for spec in commands
    ]
    evaluation = [
        _command_metadata(spec)
        for spec in specs
        if spec.effects.trial_transition is not None
    ]
    return [
        _action_class_metadata("setup", setup),
        _action_class_metadata("computational", computational),
        _action_class_metadata("evaluation_lifecycle", evaluation),
    ]


def _trial_lifecycle(specs: Sequence[CommandSpec]) -> list[dict[str, str]]:
    return [
        {
            "command": spec.name,
            "transition": spec.effects.trial_transition.value,
        }
        for spec in specs
        if spec.effects.trial_transition is not None
    ]


def agent_help_metadata(
    specs: Sequence[CommandSpec],
    *,
    no_surrogate: bool,
) -> dict[str, object]:
    """Return deterministic schema-v1 metadata for the agent help topic."""

    return {
        "schema_version": CLI_SCHEMA_VERSION,
        "topic": AGENT_HELP_TOPIC,
        "purpose": AGENT_HELP_PURPOSE,
        "mode": {"surrogate_commands_available": not no_surrogate},
        "deliberation": list(DELIBERATION),
        "operating_contract": list(OPERATING_CONTRACT),
        "action_classes": _action_classes(specs),
        "trial_lifecycle": _trial_lifecycle(specs),
        "discovery": dict(DISCOVERY),
    }


def _render_action_classes(specs: Sequence[CommandSpec]) -> list[str]:
    setup = [spec for spec in specs if spec.category == CommandCategory.SETUP]
    evaluation = [spec for spec in specs if spec.effects.trial_transition is not None]
    lines = [
        "",
        (
            f"{AGENT_ACTION_CLASS_TITLES['setup']} - "
            f"{AGENT_ACTION_CLASS_DESCRIPTIONS['setup']}"
        ),
    ]
    lines.extend(f"  {spec.name:<24}{spec.summary}" for spec in setup)
    lines.extend(
        [
            "",
            (
                f"{AGENT_ACTION_CLASS_TITLES['computational']} - "
                f"{AGENT_ACTION_CLASS_DESCRIPTIONS['computational']}"
            ),
        ]
    )
    for _name, title, commands in _computational_groups(specs):
        lines.extend(["", f"  {title}:"])
        lines.extend(f"    {spec.name:<22}{spec.summary}" for spec in commands)
    lines.extend(
        [
            "",
            (
                f"{AGENT_ACTION_CLASS_TITLES['evaluation_lifecycle']} - "
                f"{AGENT_ACTION_CLASS_DESCRIPTIONS['evaluation_lifecycle']}"
            ),
        ]
    )
    lines.extend(f"  {spec.name:<24}{spec.summary}" for spec in evaluation)
    return lines


def _render_trial_lifecycle(specs: Sequence[CommandSpec]) -> list[str]:
    lines = ["Trial lifecycle:"]
    for item in _trial_lifecycle(specs):
        source, target = item["transition"].split("_to_", 1)
        lines.append(f"  {source} --{item['command']}--> {target}")
    return lines


def render_agent_help(
    specs: Sequence[CommandSpec],
    *,
    no_surrogate: bool,
) -> str:
    """Render the human-readable agent capability guide."""

    lines = ["Lenz agent guide", "", AGENT_HELP_PURPOSE]
    if no_surrogate:
        lines.extend(
            [
                "",
                "Surrogate-backed commands are unavailable in this mode.",
            ]
        )
    lines.extend(["", "Deliberation:"])
    lines.extend(f"  - {item}" for item in DELIBERATION)
    lines.extend(["", "Operating contract:"])
    lines.extend(f"  - {item}" for item in OPERATING_CONTRACT)
    lines.extend(["", "Actions:", *_render_action_classes(specs)])
    lines.extend(["", *_render_trial_lifecycle(specs), "", "Discovery:"])
    lines.extend(f"  {command}" for command in DISCOVERY.values())
    return "\n".join(lines) + "\n"
