# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for the import-light Lenz CLI help surface."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from lenz.acquisition_contract import ALL_ACQFS
from lenz.adapters.entry import main
from lenz.agent_help import CATEGORY_TITLES
from lenz.cli_help import global_help_metadata, render_cli_markdown
from lenz.contract import (
    __version__,
    CLI_SCHEMA_VERSION,
    command_metadata,
    COMMAND_SPECS,
    CommandCategory,
    SURROGATE_COMMANDS,
    visible_command_specs,
)
from lenz.generate_cli_docs import main as generate_cli_docs
from lenz.help_topics import HELP_TOPIC_BY_NAME, help_topic_metadata, HELP_TOPIC_SPECS


def _run(args: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        result = main(args)
    return result, stdout.getvalue(), stderr.getvalue()


def _run_json(args: list[str]) -> tuple[int, dict[str, Any], str]:
    result, stdout, stderr = _run(args)
    return result, json.loads(stdout), stderr


def _run_generator(args: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        result = generate_cli_docs(args)
    return result, stdout.getvalue(), stderr.getvalue()


class MetadataFlagTest(unittest.TestCase):
    def test_version_behavior_is_unchanged(self) -> None:
        result, envelope, stderr = _run_json(["--version"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(
            envelope,
            {
                "ok": True,
                "command": "version",
                "result": {"version": __version__},
            },
        )

    def test_package_module_entry_point(self) -> None:
        completed = subprocess.run(
            [sys.executable, "-m", "lenz", "--version"],
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(completed.returncode, 0)
        self.assertEqual(completed.stderr, "")
        self.assertEqual(
            json.loads(completed.stdout),
            {
                "ok": True,
                "command": "version",
                "result": {"version": __version__},
            },
        )


class HumanHelpTest(unittest.TestCase):
    def test_global_human_aliases_match(self) -> None:
        long_help = _run(["--help"])

        self.assertEqual(long_help, _run(["-h"]))
        self.assertEqual(long_help, _run(["help"]))
        self.assertEqual(long_help[0], 0)
        self.assertEqual(long_help[2], "")

    def test_global_help_groups_commands_in_paper_order(self) -> None:
        result, stdout, stderr = _run(["--help"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        category_offsets = [
            stdout.index(f"\n{CATEGORY_TITLES[category]} -")
            for category in CommandCategory
        ]
        self.assertEqual(category_offsets, sorted(category_offsets))
        for category in CommandCategory:
            command_offsets = [
                stdout.index(f"  {spec.name:<24}")
                for spec in COMMAND_SPECS
                if spec.category == category
            ]
            self.assertEqual(command_offsets, sorted(command_offsets))
        self.assertIn("lenz help <command>", stdout)
        self.assertIn("lenz help <command> --json", stdout)
        for topic in HELP_TOPIC_SPECS:
            self.assertEqual(stdout.count(f"  {topic.name:<24}{topic.summary}"), 1)
        self.assertIn("--version", stdout)

    def test_detailed_human_aliases_match(self) -> None:
        long_help = _run(["status", "--help"])

        self.assertEqual(long_help, _run(["status", "-h"]))
        self.assertEqual(long_help, _run(["help", "status"]))
        self.assertEqual(long_help[0], 0)
        self.assertEqual(long_help[2], "")

    def test_agent_help_shows_the_generated_capability_map(self) -> None:
        result, stdout, stderr = _run(["help", "agent"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        self.assertIn("Lenz agent guide", stdout)
        self.assertIn(
            "Lenz is a tool for agentic Bayesian optimization.",
            stdout,
        )
        for heading in (
            "Setup -",
            "Computational -",
            "  Propose:",
            "  Probe (read-only):",
            "  Reconfigure:",
            "Evaluation lifecycle -",
        ):
            self.assertIn(f"\n{heading}", stdout)
        for spec in COMMAND_SPECS:
            if (
                spec.category == CommandCategory.SETUP
                or spec.effects.trial_transition is not None
            ):
                rendered_command = f"  {spec.name:<24}{spec.summary}"
            else:
                rendered_command = f"    {spec.name:<22}{spec.summary}"
            self.assertEqual(
                stdout.count(rendered_command),
                1,
            )
        self.assertIn("Operating contract:", stdout)
        self.assertIn("Deliberation:", stdout)
        self.assertIn("observable sequence of Lenz actions", stdout)
        self.assertIn("without modifying the trial log", stdout)
        self.assertIn("black-box evaluation budget", stdout)
        self.assertIn("Trial lifecycle:", stdout)
        self.assertIn("fail --kind crash", stdout)
        self.assertIn("lenz help <command> --json", stdout)

    def test_agent_is_a_help_topic_not_a_command(self) -> None:
        result, stdout, stderr = _run(["agent", "--help"])

        self.assertEqual(result, 2)
        self.assertEqual(stdout, "")
        self.assertEqual(stderr, "Unknown Lenz command 'agent'.\n")

    def test_every_concept_topic_has_factual_human_help(self) -> None:
        expected_headings = {
            "acquisition": "Lenz acquisition functions",
            "kernel": "Lenz kernel configuration",
            "outcomes": "Lenz outcomes and metrics",
            "protocol": "Lenz command protocol",
            "space": "Lenz search spaces and configurations",
        }

        for name, heading in expected_headings.items():
            with self.subTest(topic=name):
                result, stdout, stderr = _run(["help", name])

                self.assertEqual(result, 0)
                self.assertEqual(stderr, "")
                self.assertTrue(stdout.startswith(heading + "\n"))
                self.assertIn("Examples:\n", stdout)
                self.assertIn("Related commands:\n", stdout)

    def test_kernel_help_exposes_complete_expression_grammar(self) -> None:
        result, stdout, stderr = _run(["help", "kernel"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        for value in (
            "matern",
            "rbf",
            "categorical",
            "0.5, 1.5, or 2.5",
            "add or product",
            "Grouped shorthand",
            "composition",
            "by_dimension",
            "by_outcome",
            "combined into one ARD leaf",
            "Explicit leaves are not merged",
        ):
            with self.subTest(value=value):
                self.assertIn(value, stdout)

    def test_acquisition_help_maps_shorthands_to_full_names(self) -> None:
        result, stdout, stderr = _run(["help", "acquisition"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        for shorthand, full_name, implementation in (
            (
                "logei",
                "Log Expected Improvement",
                "botorch.acquisition.analytic.LogExpectedImprovement",
            ),
            (
                "lognei",
                "Log Noisy Expected Improvement",
                "botorch.acquisition.logei.qLogNoisyExpectedImprovement",
            ),
            (
                "qpi",
                "q-Probability of Improvement",
                "botorch.acquisition.monte_carlo.qProbabilityOfImprovement",
            ),
            (
                "logehvi",
                "Log Expected Hypervolume Improvement",
                "qLogExpectedHypervolumeImprovement",
            ),
            (
                "lognehvi",
                "Log Noisy Expected Hypervolume Improvement",
                "qLogNoisyExpectedHypervolumeImprovement",
            ),
        ):
            with self.subTest(shorthand=shorthand):
                self.assertIn(f"`{shorthand}` - {full_name}", stdout)
                self.assertIn(implementation, stdout)
        self.assertNotIn("noisy_logei", stdout)
        self.assertNotIn("`ehvi`", stdout)
        self.assertNotIn("`pi` -", stdout)
        self.assertNotIn("`nehvi`", stdout)
        self.assertIn("suggest --acqf", stdout)

    def test_suggest_help_exposes_ephemeral_acquisition_choices(self) -> None:
        result, stdout, stderr = _run(["help", "suggest"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        self.assertIn("--acqf <string>", stdout)
        self.assertIn("--beta <number>", stdout)
        self.assertIn(f"Choices: {', '.join(ALL_ACQFS)}", stdout)
        self.assertIn("overrides are not persisted", stdout)
        self.assertIn("- lenz help acquisition", stdout)

    def test_outcomes_help_explains_crash_conditioning(self) -> None:
        result, stdout, stderr = _run(["help", "outcomes"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        self.assertIn("Configuration-dependent crashes", stdout)
        self.assertIn("fail --kind crash", stdout)
        self.assertIn("conditioned without refitting", stdout)

    def test_concept_names_are_help_topics_not_commands(self) -> None:
        for topic in HELP_TOPIC_SPECS:
            with self.subTest(topic=topic.name):
                result, stdout, stderr = _run([topic.name, "--help"])

                self.assertEqual(result, 2)
                self.assertEqual(stdout, "")
                self.assertEqual(
                    stderr,
                    f"Unknown Lenz command '{topic.name}'.\n",
                )

    def test_no_surrogate_agent_help_hides_unavailable_commands(self) -> None:
        with mock.patch.dict("os.environ", {"LENZ_NOSURROGATE": "1"}):
            result, stdout, stderr = _run(["help", "agent"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        self.assertIn(
            "Surrogate-backed commands are unavailable in this mode.",
            stdout,
        )
        for command in SURROGATE_COMMANDS:
            self.assertNotIn(f"  {command:<24}", stdout)
        self.assertIn(f"  {'create':<24}", stdout)

    def test_detailed_help_covers_every_command(self) -> None:
        with mock.patch("lenz.adapters.daemon.run_client") as run_client:
            for spec in COMMAND_SPECS:
                with self.subTest(command=spec.name):
                    result, stdout, stderr = _run(["help", spec.name])

                    self.assertEqual(result, 0)
                    self.assertEqual(stderr, "")
                    self.assertIn(f"lenz {spec.name} - {spec.summary}", stdout)
                    self.assertIn(f"Category: {spec.category.value}", stdout)
                    self.assertIn("Arguments:\n", stdout)
                    self.assertIn("Effects:\n", stdout)
                    self.assertIn("Preconditions:\n", stdout)
                    self.assertIn("Invariants:\n", stdout)
                    self.assertIn("Result:\n", stdout)
                    self.assertIn("Examples:\n", stdout)
                    self.assertIn("Related commands:\n", stdout)
                    self.assertIn("Related help topics:\n", stdout)
                    for topic in spec.related_help_topics:
                        self.assertIn(f"  - lenz help {topic}\n", stdout)

        run_client.assert_not_called()

    def test_no_surrogate_global_help_hides_surrogate_commands(self) -> None:
        with mock.patch.dict("os.environ", {"LENZ_NOSURROGATE": "1"}):
            result, stdout, stderr = _run(["--help"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        for command in SURROGATE_COMMANDS:
            self.assertNotIn(f"  {command:<24}", stdout)
        self.assertIn(f"  {'create':<24}", stdout)
        for topic in HELP_TOPIC_SPECS:
            self.assertIn(f"  {topic.name:<24}{topic.summary}", stdout)

    def test_unknown_command_is_a_local_human_error(self) -> None:
        with mock.patch("lenz.adapters.daemon.run_client") as run_client:
            result, stdout, stderr = _run(["not-a-command", "--help"])

        self.assertEqual(result, 2)
        self.assertEqual(stdout, "")
        self.assertEqual(stderr, "Unknown Lenz command 'not-a-command'.\n")
        run_client.assert_not_called()

    def test_unknown_help_target_is_a_local_human_error(self) -> None:
        with mock.patch("lenz.adapters.daemon.run_client") as run_client:
            result, stdout, stderr = _run(["help", "not-a-target"])

        self.assertEqual(result, 2)
        self.assertEqual(stdout, "")
        self.assertIn(
            "Unknown Lenz command or help topic 'not-a-target'.",
            stderr,
        )
        self.assertIn("Available commands: create", stderr)
        self.assertIn("Available help topics: acquisition, agent", stderr)
        run_client.assert_not_called()

    def test_disabled_command_is_a_local_human_error(self) -> None:
        with (
            mock.patch.dict("os.environ", {"LENZ_NOSURROGATE": "1"}),
            mock.patch("lenz.adapters.daemon.run_client") as run_client,
        ):
            result, stdout, stderr = _run(["help", "suggest"])

        self.assertEqual(result, 2)
        self.assertEqual(stdout, "")
        self.assertIn("LENZ_NOSURROGATE", stderr)
        run_client.assert_not_called()


class MachineHelpTest(unittest.TestCase):
    def test_global_json_aliases_match_registry_metadata(self) -> None:
        expected = {
            "ok": True,
            "command": "help",
            "result": global_help_metadata(COMMAND_SPECS),
        }

        for args in (
            ["--help", "--json"],
            ["-h", "--json"],
            ["help", "--json"],
        ):
            with self.subTest(args=args):
                result, envelope, stderr = _run_json(list(args))

                self.assertEqual(result, 0)
                self.assertEqual(stderr, "")
                self.assertEqual(envelope, expected)

    def test_detailed_json_aliases_match_command_metadata(self) -> None:
        spec = COMMAND_SPECS[-1]
        expected = {
            "ok": True,
            "command": "help",
            "result": command_metadata(spec),
        }

        for args in (
            ["help", spec.name, "--json"],
            [spec.name, "--help", "--json"],
            [spec.name, "-h", "--json"],
        ):
            with self.subTest(args=args):
                result, envelope, stderr = _run_json(args)

                self.assertEqual(result, 0)
                self.assertEqual(stderr, "")
                self.assertEqual(envelope, expected)

    def test_agent_json_returns_schema_v1_capabilities(self) -> None:
        expected = {
            "ok": True,
            "command": "help",
            "result": help_topic_metadata(
                HELP_TOPIC_BY_NAME["agent"],
                COMMAND_SPECS,
                no_surrogate=False,
            ),
        }

        result, envelope, stderr = _run_json(["help", "agent", "--json"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(envelope, expected)
        metadata = envelope["result"]
        self.assertEqual(metadata["schema_version"], CLI_SCHEMA_VERSION)
        self.assertEqual(metadata["topic"], "agent")
        self.assertEqual(
            metadata["mode"],
            {"surrogate_commands_available": True},
        )
        self.assertEqual(
            [category["category"] for category in metadata["action_classes"]],
            ["setup", "computational", "evaluation_lifecycle"],
        )
        self.assertCountEqual(
            [
                command["name"]
                for category in metadata["action_classes"]
                for command in category["commands"]
            ],
            [spec.name for spec in COMMAND_SPECS],
        )
        computational = metadata["action_classes"][1]["commands"]
        self.assertEqual(
            [(command["name"], command["group"]) for command in computational],
            [
                (spec.name, group)
                for group, category in (
                    ("propose", CommandCategory.PROPOSE),
                    ("probe", CommandCategory.PROBE),
                    ("reconfigure", CommandCategory.RECONFIGURE),
                )
                for spec in COMMAND_SPECS
                if spec.category == category and spec.effects.trial_transition is None
            ],
        )
        self.assertEqual(
            [transition["command"] for transition in metadata["trial_lifecycle"]],
            ["submit", "observe", "fail", "withdraw"],
        )
        self.assertEqual(
            [transition["transition"] for transition in metadata["trial_lifecycle"]],
            [
                "new_to_submitted",
                "submitted_to_observed",
                "submitted_to_failed",
                "submitted_to_withdrawn",
            ],
        )

    def test_every_topic_has_schema_v1_json_help(self) -> None:
        for topic in HELP_TOPIC_SPECS:
            with self.subTest(topic=topic.name):
                result, envelope, stderr = _run_json(["help", topic.name, "--json"])

                self.assertEqual(result, 0)
                self.assertEqual(stderr, "")
                self.assertEqual(
                    envelope["result"],
                    help_topic_metadata(
                        topic,
                        COMMAND_SPECS,
                        no_surrogate=False,
                    ),
                )
                self.assertEqual(envelope["result"]["schema_version"], 1)
                self.assertEqual(envelope["result"]["kind"], "topic")
                self.assertEqual(envelope["result"]["name"], topic.name)

    def test_kernel_json_exposes_typed_grammar_facts(self) -> None:
        result, envelope, stderr = _run_json(["help", "kernel", "--json"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        details = envelope["result"]["details"]
        self.assertEqual(
            details["kernel_kinds"],
            ["matern", "rbf", "categorical"],
        )
        self.assertEqual(details["operators"], ["add", "product"])
        self.assertEqual(
            details["matern_nu"],
            {"allowed": [0.5, 1.5, 2.5], "default": 2.5},
        )
        self.assertEqual(
            details["policy_precedence"],
            ["outcome_override", "study_default", "botorch_default"],
        )

    def test_acquisition_json_exposes_qpi_scale_and_comparability(self) -> None:
        result, envelope, stderr = _run_json(["help", "acquisition", "--json"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        details = envelope["result"]["details"]
        self.assertEqual(
            details["qpi_output"],
            {"scale": "probability", "range": [0.0, 1.0], "exponentiate": False},
        )
        self.assertFalse(details["cross_family_values_comparable"])
        self.assertEqual(
            details["score_comparison_requires_same"],
            ["acquisition", "fitted_model", "study_state"],
        )

    def test_outcomes_json_exposes_crash_constraint_facts(self) -> None:
        result, envelope, stderr = _run_json(["help", "outcomes", "--json"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(
            envelope["result"]["details"]["crash_constraint"],
            {
                "failure_kind": "crash",
                "gamma": 2.0,
                "hyperparameters_refit": False,
                "virtual_values_are_observations": False,
            },
        )

    def test_no_surrogate_agent_json_uses_visible_registry(self) -> None:
        with mock.patch.dict("os.environ", {"LENZ_NOSURROGATE": "1"}):
            result, envelope, stderr = _run_json(["help", "agent", "--json"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(
            envelope["result"],
            help_topic_metadata(
                HELP_TOPIC_BY_NAME["agent"],
                visible_command_specs(True),
                no_surrogate=True,
            ),
        )
        self.assertCountEqual(
            [
                command["name"]
                for category in envelope["result"]["action_classes"]
                for command in category["commands"]
            ],
            [spec.name for spec in visible_command_specs(True)],
        )

    def test_every_command_has_schema_v1_json_help(self) -> None:
        for spec in COMMAND_SPECS:
            with self.subTest(command=spec.name):
                result, envelope, stderr = _run_json(["help", spec.name, "--json"])

                self.assertEqual(result, 0)
                self.assertEqual(stderr, "")
                self.assertEqual(envelope["result"]["schema_version"], 1)
                self.assertEqual(envelope["result"]["name"], spec.name)
                self.assertEqual(envelope["result"], command_metadata(spec))

    def test_no_surrogate_json_uses_visible_registry(self) -> None:
        with mock.patch.dict("os.environ", {"LENZ_NOSURROGATE": "1"}):
            result, envelope, stderr = _run_json(["help", "--json"])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(
            envelope["result"],
            global_help_metadata(visible_command_specs(True)),
        )

    def test_no_surrogate_topic_relationships_use_visible_commands(self) -> None:
        with mock.patch.dict("os.environ", {"LENZ_NOSURROGATE": "1"}):
            human_result, stdout, human_stderr = _run(["help", "kernel"])
            result, envelope, stderr = _run_json(["help", "kernel", "--json"])

        self.assertEqual(human_result, 0)
        self.assertEqual(human_stderr, "")
        self.assertIn("unavailable when LENZ_NOSURROGATE is set", stdout)
        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(envelope["result"]["available"], False)
        self.assertEqual(envelope["result"]["requires_surrogate"], True)
        self.assertEqual(
            envelope["result"]["related_commands"],
            ["create", "status"],
        )

    def test_unknown_help_target_json_error_is_structured(self) -> None:
        with mock.patch("lenz.adapters.daemon.run_client") as run_client:
            result, envelope, stderr = _run_json(["help", "not-a-command", "--json"])

        self.assertEqual(result, 2)
        self.assertEqual(stderr, "")
        self.assertEqual(envelope["ok"], False)
        self.assertEqual(envelope["command"], "help")
        self.assertEqual(envelope["error_code"], "unknown_help_target")
        self.assertEqual(envelope["details"]["schema_version"], CLI_SCHEMA_VERSION)
        run_client.assert_not_called()

    def test_disabled_command_json_error_is_structured(self) -> None:
        with (
            mock.patch.dict("os.environ", {"LENZ_NOSURROGATE": "1"}),
            mock.patch("lenz.adapters.daemon.run_client") as run_client,
        ):
            result, envelope, stderr = _run_json(["suggest", "--help", "--json"])

        self.assertEqual(result, 2)
        self.assertEqual(stderr, "")
        self.assertEqual(envelope["error_code"], "command_disabled")
        self.assertEqual(envelope["details"]["requested_command"], "suggest")
        run_client.assert_not_called()


class HelpIsolationTest(unittest.TestCase):
    def test_all_help_routes_bypass_daemon(self) -> None:
        routes = [
            ["--help"],
            ["help"],
            ["--help", "--json"],
            ["help", "--json"],
            ["status", "--help"],
            ["help", "status"],
            ["help", "status", "--json"],
            ["help", "agent"],
            ["help", "agent", "--json"],
        ]
        routes.extend(["help", topic.name] for topic in HELP_TOPIC_SPECS)
        routes.extend(["help", topic.name, "--json"] for topic in HELP_TOPIC_SPECS)

        with mock.patch("lenz.adapters.daemon.run_client") as run_client:
            for route in routes:
                with self.subTest(route=route):
                    self.assertEqual(_run(route)[0], 0)

        run_client.assert_not_called()

    def test_help_modules_import_without_ml_dependencies(self) -> None:
        script = """
import builtins
import importlib

real_import = builtins.__import__

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.partition(".")[0] in {"torch", "botorch", "gpytorch"}:
        raise RuntimeError(f"help imported ML dependency {name}")
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = guarded_import
for name in (
    "lenz.agent_help",
    "lenz.concept_help",
    "lenz.help_topics",
    "lenz.kernel_contract",
    "lenz.cli_help",
    "lenz.adapters.entry",
):
    importlib.import_module(name)
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)


class GeneratedDocsTest(unittest.TestCase):
    def test_markdown_is_generated_in_registry_order(self) -> None:
        rendered = render_cli_markdown()

        self.assertTrue(rendered.startswith("<!-- @generated"))
        category_offsets = [
            rendered.index(f"### {CATEGORY_TITLES[category]}")
            for category in CommandCategory
        ]
        self.assertEqual(category_offsets, sorted(category_offsets))
        command_offsets = [
            rendered.index(f"## `lenz {spec.name}`") for spec in COMMAND_SPECS
        ]
        self.assertEqual(command_offsets, sorted(command_offsets))
        for topic in HELP_TOPIC_SPECS:
            self.assertIn(f"lenz help {topic.name} [--json]", rendered)
            self.assertIn(f"(#lenz-help-{topic.name})", rendered)
        self.assertIn("Kernel expressions configure the GPyTorch", rendered)

    def test_generator_prints_exact_rendered_reference(self) -> None:
        result, stdout, stderr = _run_generator([])

        self.assertEqual(result, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(stdout, render_cli_markdown())

    def test_generator_writes_and_checks_exact_reference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cli.md"

            write_result, stdout, stderr = _run_generator(["--output", str(path)])
            check_result, check_stdout, check_stderr = _run_generator(
                ["--check", str(path)]
            )

            self.assertEqual(write_result, 0)
            self.assertEqual(stdout, "")
            self.assertEqual(stderr, "")
            self.assertEqual(path.read_text(), render_cli_markdown())
            self.assertEqual(check_result, 0)
            self.assertEqual(check_stdout, "")
            self.assertEqual(check_stderr, "")

    def test_generator_check_reports_drift(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cli.md"
            path.write_text("stale\n")

            result, stdout, stderr = _run_generator(["--check", str(path)])

        self.assertEqual(result, 1)
        self.assertEqual(stdout, "")
        self.assertEqual(stderr, f"Generated CLI reference differs from {path}.\n")

    def test_generator_destinations_are_mutually_exclusive(self) -> None:
        stderr = io.StringIO()

        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            generate_cli_docs(["--check", "current.md", "--output", "new.md"])

        self.assertEqual(error.exception.code, 2)
        self.assertIn("not allowed with argument", stderr.getvalue())
