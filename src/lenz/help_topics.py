# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Typed, import-light registry for Lenz conceptual help topics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from lenz.agent_help import agent_help_metadata, AGENT_HELP_SUMMARY, render_agent_help
from lenz.concept_help import CONCEPT_HELP_TOPICS, StaticHelpTopic
from lenz.contract import (
    CLI_SCHEMA_VERSION,
    COMMAND_BY_NAME,
    COMMAND_SPECS,
    CommandSpec,
)


class HelpTopicProvider(Protocol):
    """Topic-specific metadata and rendering behind the common help contract."""

    def metadata(
        self,
        specs: Sequence[CommandSpec],
        *,
        no_surrogate: bool,
    ) -> dict[str, object]:
        raise NotImplementedError

    def human(
        self,
        specs: Sequence[CommandSpec],
        *,
        no_surrogate: bool,
    ) -> str:
        raise NotImplementedError

    def markdown(self) -> str | None:
        raise NotImplementedError


@dataclass(frozen=True)
class HelpTopicSpec:
    """One discoverable topic in the executable help registry."""

    name: str
    summary: str
    provider: HelpTopicProvider
    related_topics: tuple[str, ...] = ()
    requires_surrogate: bool = False


@dataclass(frozen=True)
class _AgentHelpProvider:
    def metadata(
        self,
        specs: Sequence[CommandSpec],
        *,
        no_surrogate: bool,
    ) -> dict[str, object]:
        metadata = agent_help_metadata(specs, no_surrogate=no_surrogate)
        metadata.pop("schema_version")
        metadata.pop("topic")
        return metadata

    def human(
        self,
        specs: Sequence[CommandSpec],
        *,
        no_surrogate: bool,
    ) -> str:
        return render_agent_help(specs, no_surrogate=no_surrogate)

    def markdown(self) -> str | None:
        return None


def _concept_spec(topic: StaticHelpTopic) -> HelpTopicSpec:
    related = {
        "acquisition": ("outcomes", "protocol"),
        "kernel": ("outcomes", "space"),
        "outcomes": ("acquisition", "kernel", "protocol"),
        "protocol": ("agent",),
        "space": ("kernel", "outcomes"),
    }
    return HelpTopicSpec(
        name=topic.name,
        summary=topic.summary,
        provider=topic,
        related_topics=related[topic.name],
        requires_surrogate=topic.name in {"acquisition", "kernel"},
    )


HELP_TOPIC_SPECS: tuple[HelpTopicSpec, ...] = (
    HelpTopicSpec(
        name="agent",
        summary=AGENT_HELP_SUMMARY,
        provider=_AgentHelpProvider(),
        related_topics=tuple(topic.name for topic in CONCEPT_HELP_TOPICS),
    ),
    *tuple(_concept_spec(topic) for topic in CONCEPT_HELP_TOPICS),
)

HELP_TOPIC_BY_NAME: dict[str, HelpTopicSpec] = {
    topic.name: topic for topic in HELP_TOPIC_SPECS
}


def _related_commands(
    topic: HelpTopicSpec,
    specs: Sequence[CommandSpec],
) -> list[str]:
    return [spec.name for spec in specs if topic.name in spec.related_help_topics]


def help_topic_metadata(
    topic: HelpTopicSpec,
    specs: Sequence[CommandSpec],
    *,
    no_surrogate: bool,
) -> dict[str, object]:
    """Return deterministic schema-v1 metadata for one help topic."""

    details = topic.provider.metadata(specs, no_surrogate=no_surrogate)
    reserved = {
        "schema_version",
        "kind",
        "name",
        "topic",
        "summary",
        "related_commands",
        "related_topics",
        "requires_surrogate",
        "available",
    }
    overlap = reserved.intersection(details)
    if overlap:
        raise ValueError(
            f"help topic '{topic.name}' metadata overrides reserved fields "
            f"{sorted(overlap)}"
        )
    return {
        "schema_version": CLI_SCHEMA_VERSION,
        "kind": "topic",
        "name": topic.name,
        "topic": topic.name,
        "summary": topic.summary,
        "requires_surrogate": topic.requires_surrogate,
        "available": not (no_surrogate and topic.requires_surrogate),
        **details,
        "related_commands": _related_commands(topic, specs),
        "related_topics": list(topic.related_topics),
    }


def render_help_topic(
    topic: HelpTopicSpec,
    specs: Sequence[CommandSpec],
    *,
    no_surrogate: bool,
) -> str:
    """Render one human topic plus relationships derived from registries."""

    body = topic.provider.human(specs, no_surrogate=no_surrogate).rstrip()
    if no_surrogate and topic.requires_surrogate:
        body_lines = body.splitlines()
        body_lines[2:2] = [
            "Surrogate-backed operations in this topic are unavailable when "
            "LENZ_NOSURROGATE is set.",
            "",
        ]
        body = "\n".join(body_lines)
    commands = _related_commands(topic, specs)
    lines = [body, "", "Related commands:"]
    lines.extend(f"  {name}" for name in commands)
    if not commands:
        lines.append("  None.")
    lines.extend(["", "Related help topics:"])
    lines.extend(f"  lenz help {name}" for name in topic.related_topics)
    if not topic.related_topics:
        lines.append("  None.")
    return "\n".join(lines) + "\n"


def topic_summary_metadata() -> list[dict[str, object]]:
    """Return ordered global-discovery metadata for every help topic."""

    return [
        {
            "name": topic.name,
            "summary": topic.summary,
            "related_topics": list(topic.related_topics),
            "requires_surrogate": topic.requires_surrogate,
        }
        for topic in HELP_TOPIC_SPECS
    ]


def _validate_registry() -> None:
    names = [topic.name for topic in HELP_TOPIC_SPECS]
    if len(names) != len(set(names)):
        raise ValueError("help topic names must be unique")
    collisions = set(names).intersection(COMMAND_BY_NAME)
    if collisions:
        raise ValueError(f"help topics collide with commands: {sorted(collisions)}")
    known = set(names)
    for topic in HELP_TOPIC_SPECS:
        unknown = set(topic.related_topics) - known
        if unknown:
            raise ValueError(
                f"help topic '{topic.name}' references unknown topics {sorted(unknown)}"
            )
    for command in COMMAND_SPECS:
        unknown = set(command.related_help_topics) - known
        if unknown:
            raise ValueError(
                f"command '{command.name}' references unknown help topics "
                f"{sorted(unknown)}"
            )


_validate_registry()
