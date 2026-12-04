# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Import-light human and machine-readable help for the Lenz CLI."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from lenz.adapters.envelope import error, ok
from lenz.agent_help import CATEGORY_DESCRIPTIONS, CATEGORY_TITLES
from lenz.contract import (
    ArgumentAction,
    ArgumentSpec,
    CLI_SCHEMA_VERSION,
    COMMAND_BY_NAME,
    command_metadata,
    COMMAND_SPECS,
    CommandCategory,
    CommandSpec,
    MutuallyExclusiveArgumentGroup,
    registry_metadata,
    UNSET,
    visible_command_specs,
)
from lenz.help_topics import (
    HELP_TOPIC_BY_NAME,
    help_topic_metadata,
    HELP_TOPIC_SPECS,
    render_help_topic,
    topic_summary_metadata,
)


@dataclass(frozen=True)
class _HelpRequest:
    command: str | None
    json_output: bool
    topic_allowed: bool = False
    parse_error: str | None = None


def _parse_help_request(argv: Sequence[str]) -> _HelpRequest | None:
    if list(argv) in (["--help"], ["-h"]):
        return _HelpRequest(command=None, json_output=False)
    if list(argv) == ["help"]:
        return _HelpRequest(command=None, json_output=False, topic_allowed=True)
    if list(argv) in (["--help", "--json"], ["-h", "--json"]):
        return _HelpRequest(command=None, json_output=True)
    if list(argv) == ["help", "--json"]:
        return _HelpRequest(command=None, json_output=True, topic_allowed=True)
    if argv and argv[0] == "help":
        remaining = list(argv[1:])
        json_output = "--json" in remaining
        remaining = [value for value in remaining if value != "--json"]
        if len(remaining) == 1:
            return _HelpRequest(
                remaining[0],
                json_output,
                topic_allowed=True,
            )
        return _HelpRequest(
            command=None,
            json_output=json_output,
            topic_allowed=True,
            parse_error="Usage: lenz help [COMMAND|TOPIC] [--json].",
        )
    if len(argv) in (2, 3) and argv[1] in ("--help", "-h"):
        if len(argv) == 2:
            return _HelpRequest(argv[0], json_output=False)
        if argv[2] == "--json":
            return _HelpRequest(argv[0], json_output=True)
    return None


def _argument_value(spec: ArgumentSpec) -> str:
    if spec.action == ArgumentAction.STORE_TRUE:
        return ""
    value = f"<{spec.metavar or spec.value_type.value}>"
    if spec.nargs == "?":
        return f" [{value}]"
    return f" {value}"


def _argument_token(spec: ArgumentSpec) -> str:
    token = f"{spec.flag}{_argument_value(spec)}"
    if spec.action == ArgumentAction.APPEND:
        token = f"{token} ..."
    return token


def _argument_usage(spec: ArgumentSpec) -> str:
    token = _argument_token(spec)
    return token if spec.required else f"[{token}]"


def _group_usage(
    group: MutuallyExclusiveArgumentGroup,
    arguments: dict[str, ArgumentSpec],
) -> str:
    alternatives = " | ".join(_argument_token(arguments[flag]) for flag in group.flags)
    token = f"({alternatives})"
    return token if group.required else f"[{token}]"


def _usage(spec: CommandSpec) -> str:
    groups = {
        flag: group
        for group in spec.mutually_exclusive_argument_groups
        for flag in group.flags
    }
    arguments_by_flag = {argument.flag: argument for argument in spec.arguments}
    rendered_groups: set[MutuallyExclusiveArgumentGroup] = set()
    tokens: list[str] = []
    for argument in spec.arguments:
        group = groups.get(argument.flag)
        if group is None:
            tokens.append(_argument_usage(argument))
        elif group not in rendered_groups:
            tokens.append(_group_usage(group, arguments_by_flag))
            rendered_groups.add(group)
    arguments = " ".join(tokens)
    return f"lenz {spec.name} {arguments}".rstrip()


def _default_text(spec: ArgumentSpec) -> str:
    if spec.default is UNSET:
        return "not set"
    return json.dumps(spec.default, sort_keys=True)


def _choices_text(spec: ArgumentSpec) -> str:
    return ", ".join(spec.choices) if spec.choices else "not restricted"


def _repeatable_text(spec: ArgumentSpec) -> str:
    return "yes" if spec.action == ArgumentAction.APPEND else "no"


def _render_argument(spec: ArgumentSpec) -> list[str]:
    requirement = "yes" if spec.required else "no"
    return [
        f"  {spec.flag}{_argument_value(spec)}",
        f"      {spec.description}",
        f"      Type: {spec.value_type.value}",
        f"      Required: {requirement}",
        f"      Default: {_default_text(spec)}",
        f"      Choices: {_choices_text(spec)}",
        f"      Repeatable: {_repeatable_text(spec)}",
    ]


def _render_items(heading: str, items: Sequence[str]) -> list[str]:
    lines = [f"{heading}:"]
    if items:
        lines.extend(f"  - {item}" for item in items)
    else:
        lines.append("  None.")
    return lines


def render_global_help(specs: Sequence[CommandSpec]) -> str:
    """Render factual command discovery grouped in paper order."""

    lines = [
        "Lenz Bayesian optimization CLI",
        "",
        "Usage:",
        "  lenz COMMAND [OPTIONS]",
        "  lenz help [COMMAND|TOPIC]",
        "  lenz help [COMMAND|TOPIC] --json",
        "",
        "Global options:",
        "  -h, --help              Show human-readable help.",
        "  --json                  Emit schema-v1 metadata with a help request.",
        "  --version               Emit the Lenz version envelope.",
        "",
        "Commands:",
    ]
    for category in CommandCategory:
        category_specs = [spec for spec in specs if spec.category == category]
        if not category_specs:
            continue
        lines.extend(
            [
                "",
                f"{CATEGORY_TITLES[category]} - {CATEGORY_DESCRIPTIONS[category]}",
            ]
        )
        lines.extend(f"  {spec.name:<24}{spec.summary}" for spec in category_specs)
    lines.extend(
        [
            "",
            "Help topics:",
        ]
    )
    lines.extend(f"  {topic.name:<24}{topic.summary}" for topic in HELP_TOPIC_SPECS)
    lines.extend(
        [
            "",
            "Use `lenz help <command>` for detailed human-readable help.",
            "Use `lenz help <command> --json` for schema-v1 command metadata.",
            "Use `lenz help <topic>` for reusable schemas and concepts.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_command_help(spec: CommandSpec) -> str:
    """Render complete factual human-readable help for one command."""

    lines = [
        f"lenz {spec.name} - {spec.summary}",
        "",
        "Usage:",
        f"  {_usage(spec)}",
        "",
        f"Category: {spec.category.value}",
        "",
        "Description:",
        f"  {spec.description}",
        "",
        "Arguments:",
    ]
    for argument in spec.arguments:
        lines.extend(_render_argument(argument))
    lines.extend(
        [
            "",
            "Effects:",
            f"  State: {spec.effects.state.value}",
            f"  Model: {spec.effects.model.value}",
            "  Requires surrogate: "
            + ("yes" if spec.effects.requires_surrogate else "no"),
        ]
    )
    if spec.effects.trial_transition is not None:
        lines.append(f"  Trial transition: {spec.effects.trial_transition.value}")
    lines.extend(["", *_render_items("Preconditions", spec.preconditions)])
    lines.extend(["", *_render_items("Invariants", spec.invariants)])
    lines.extend(
        [
            "",
            "Result:",
            f"  Shape: {spec.result.shape}",
            f"  {spec.result.description}",
            "",
            *_render_items("Examples", spec.examples),
            "",
            *_render_items("Related commands", spec.related_commands),
            "",
            *_render_items(
                "Related help topics",
                tuple(f"lenz help {name}" for name in spec.related_help_topics),
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def _write_json(payload: object) -> None:
    sys.stdout.write(json.dumps(payload, sort_keys=True) + "\n")


def _write_error(
    request: _HelpRequest,
    message: str,
    code: str,
    *,
    extra_details: dict[str, object] | None = None,
) -> int:
    details: dict[str, object] = {
        "schema_version": CLI_SCHEMA_VERSION,
        "requested_command": request.command,
    }
    if extra_details is not None:
        details.update(extra_details)
    if request.json_output:
        _write_json(
            error(
                "help",
                message,
                error_code=code,
                details=details,
            )
        )
    else:
        sys.stderr.write(message + "\n")
    return 2


def global_help_metadata(specs: Sequence[CommandSpec]) -> dict[str, object]:
    """Return schema-v1 command metadata plus locally available help topics."""

    metadata = registry_metadata(specs)
    metadata["help_topics"] = topic_summary_metadata()
    return metadata


def handle_help_request(argv: Sequence[str], *, no_surrogate: bool) -> int | None:
    """Handle a local help route, or return None for normal daemon dispatch."""

    request = _parse_help_request(argv)
    if request is None:
        return None
    if request.parse_error is not None:
        return _write_error(request, request.parse_error, "invalid_help_request")
    visible_specs = visible_command_specs(no_surrogate)
    if request.command is None:
        if request.json_output:
            _write_json(ok("help", global_help_metadata(visible_specs)))
        else:
            sys.stdout.write(render_global_help(visible_specs))
        return 0
    topic = HELP_TOPIC_BY_NAME.get(request.command)
    if topic is not None and request.topic_allowed:
        if request.json_output:
            _write_json(
                ok(
                    "help",
                    help_topic_metadata(
                        topic,
                        visible_specs,
                        no_surrogate=no_surrogate,
                    ),
                )
            )
        else:
            sys.stdout.write(
                render_help_topic(
                    topic,
                    visible_specs,
                    no_surrogate=no_surrogate,
                )
            )
        return 0
    spec = COMMAND_BY_NAME.get(request.command)
    if spec is None:
        if request.topic_allowed:
            available_commands = [spec.name for spec in visible_specs]
            available_topics = sorted(HELP_TOPIC_BY_NAME)
            message = (
                f"Unknown Lenz command or help topic '{request.command}'. "
                f"Available commands: {', '.join(available_commands)}. "
                f"Available help topics: {', '.join(available_topics)}."
            )
            return _write_error(
                request,
                message,
                "unknown_help_target",
                extra_details={
                    "available_commands": available_commands,
                    "available_help_topics": available_topics,
                },
            )
        return _write_error(
            request,
            f"Unknown Lenz command '{request.command}'.",
            "unknown_command",
        )
    if spec not in visible_specs:
        return _write_error(
            request,
            f"Command '{request.command}' is unavailable when LENZ_NOSURROGATE is set.",
            "command_disabled",
        )
    if request.json_output:
        _write_json(ok("help", command_metadata(spec)))
    else:
        sys.stdout.write(render_command_help(spec))
    return 0


def _markdown_escape(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _markdown_items(items: Sequence[str]) -> list[str]:
    return [f"- {item}" for item in items] if items else ["None."]


def _markdown_argument_row(spec: ArgumentSpec) -> str:
    required = "yes" if spec.required else "no"
    return " | ".join(
        [
            f"`{spec.flag}`",
            f"`{spec.value_type.value}`",
            required,
            f"`{_markdown_escape(_default_text(spec))}`",
            _markdown_escape(_choices_text(spec)),
            _repeatable_text(spec),
            _markdown_escape(spec.description),
        ]
    )


def _render_markdown_command(spec: CommandSpec) -> list[str]:
    lines = [
        f"## `lenz {spec.name}`",
        "",
        spec.summary,
        "",
        spec.description,
        "",
        f"**Category:** `{spec.category.value}`",
        "",
        "**Usage:**",
        "",
        "```text",
        _usage(spec),
        "```",
        "",
        "### Arguments",
        "",
        "Flag | Type | Required | Default | Choices | Repeatable | Description",
        "--- | --- | --- | --- | --- | --- | ---",
    ]
    lines.extend(_markdown_argument_row(argument) for argument in spec.arguments)
    lines.extend(
        [
            "",
            "### Effects",
            "",
            f"- State: `{spec.effects.state.value}`",
            f"- Model: `{spec.effects.model.value}`",
            "- Requires surrogate: `"
            + ("yes" if spec.effects.requires_surrogate else "no")
            + "`",
        ]
    )
    if spec.effects.trial_transition is not None:
        lines.append(f"- Trial transition: `{spec.effects.trial_transition.value}`")
    lines.extend(["", "### Preconditions", "", *_markdown_items(spec.preconditions)])
    lines.extend(["", "### Invariants", "", *_markdown_items(spec.invariants)])
    lines.extend(
        [
            "",
            "### Result",
            "",
            f"Shape: `{spec.result.shape}`",
            "",
            spec.result.description,
            "",
            "### Examples",
            "",
        ]
    )
    for example in spec.examples:
        lines.extend(["```bash", example, "```", ""])
    lines.extend(["### Related Commands", ""])
    lines.append(
        ", ".join(f"[`{name}`](#lenz-{name})" for name in spec.related_commands)
        or "None."
    )
    lines.extend(["", "### Related Help Topics", ""])
    lines.append(
        ", ".join(f"[`{name}`](#lenz-help-{name})" for name in spec.related_help_topics)
        or "None."
    )
    return lines


def render_cli_markdown(
    specs: Sequence[CommandSpec] = COMMAND_SPECS,
) -> str:
    """Render the checked-in human CLI reference from canonical specs."""

    lines = [
        "<!-- @generated by lenz.generate_cli_docs. Do not edit manually. -->",
        "",
        "# Lenz CLI Reference",
        "",
        "This reference is generated from Lenz's canonical command specifications.",
        "Use `lenz --help` for terminal discovery and `lenz help <command> --json`",
        "for schema-v1 machine-readable metadata.",
        "",
        "## Global Interface",
        "",
        "```text",
        "lenz --help",
        "lenz --help --json",
        "lenz help [COMMAND|TOPIC] [--json]",
        "lenz COMMAND --help [--json]",
        "lenz --version",
    ]
    lines.extend(f"lenz help {topic.name} [--json]" for topic in HELP_TOPIC_SPECS)
    lines.extend(["```", "", "## Help Topics", ""])
    lines.extend(
        f"- [`{topic.name}`](#lenz-help-{topic.name}): {topic.summary}"
        for topic in HELP_TOPIC_SPECS
    )
    for topic in HELP_TOPIC_SPECS:
        lines.extend(
            [
                "",
                f"### `lenz help {topic.name}`",
                "",
                topic.summary,
            ]
        )
        rendered_topic = topic.provider.markdown()
        if rendered_topic is not None:
            lines.extend(["", *rendered_topic.splitlines()])
        related_commands = [
            spec.name for spec in specs if topic.name in spec.related_help_topics
        ]
        lines.extend(["", "#### Related Commands", ""])
        lines.append(
            ", ".join(f"[`{name}`](#lenz-{name})" for name in related_commands)
            or "None."
        )
        lines.extend(["", "#### Related Help Topics", ""])
        lines.append(
            ", ".join(f"[`{name}`](#lenz-help-{name})" for name in topic.related_topics)
            or "None."
        )
    lines.extend(["", "## Command Categories"])
    for category in CommandCategory:
        category_specs = [spec for spec in specs if spec.category == category]
        if not category_specs:
            continue
        lines.extend(
            [
                "",
                f"### {CATEGORY_TITLES[category]}",
                "",
                CATEGORY_DESCRIPTIONS[category],
                "",
            ]
        )
        lines.extend(
            f"- [`{spec.name}`](#lenz-{spec.name}): {spec.summary}"
            for spec in category_specs
        )
    for spec in specs:
        lines.extend(["", *_render_markdown_command(spec)])
    return "\n".join(lines).rstrip() + "\n"
