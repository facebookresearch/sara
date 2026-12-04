# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for the canonical Lenz command specification."""

from __future__ import annotations

import json
import shlex
import unittest
from typing import Any, cast

from lenz.acquisition_contract import (
    ALL_ACQFS,
    CONSTRAINED_SINGLE_OBJECTIVE_ACQFS,
    DEFAULT_MULTI_OBJECTIVE_ACQF,
    DEFAULT_SINGLE_OBJECTIVE_ACQF,
    MULTI_OBJECTIVE_ACQFS,
    SINGLE_OBJECTIVE_ACQFS,
)
from lenz.contract import (
    ArgumentAction,
    ArgumentValueType,
    CLI_SCHEMA_VERSION,
    COMMAND_BY_NAME,
    command_metadata,
    COMMAND_SPECS,
    CommandCategory,
    CommandParseError,
    COMMANDS,
    get_command_spec,
    parse_command_args,
    registry_metadata,
    SURROGATE_COMMANDS,
    visible_command_specs,
)
from lenz.help_topics import HELP_TOPIC_BY_NAME, HELP_TOPIC_SPECS


_EXPECTED_CATEGORIES = {
    "create": CommandCategory.SETUP,
    "suggest": CommandCategory.PROPOSE,
    "submit": CommandCategory.PROPOSE,
    "observe": CommandCategory.PROPOSE,
    "fail": CommandCategory.PROPOSE,
    "withdraw": CommandCategory.PROPOSE,
    "set-acqf": CommandCategory.RECONFIGURE,
    "set-bounds": CommandCategory.RECONFIGURE,
    "set-objectives": CommandCategory.RECONFIGURE,
    "set-reference-point": CommandCategory.RECONFIGURE,
    "set-constraints": CommandCategory.RECONFIGURE,
    "set-kernel": CommandCategory.RECONFIGURE,
    "set-tracked-metrics": CommandCategory.RECONFIGURE,
    "predict": CommandCategory.PROBE,
    "score": CommandCategory.PROBE,
    "incumbent": CommandCategory.PROBE,
    "pareto": CommandCategory.PROBE,
    "trials": CommandCategory.PROBE,
    "diagnostics": CommandCategory.PROBE,
    "status": CommandCategory.PROBE,
}

_EXPECTED_SURROGATE_COMMANDS = frozenset(
    {
        "suggest",
        "score",
        "predict",
        "diagnostics",
        "set-acqf",
        "set-bounds",
        "set-kernel",
        "set-reference-point",
        "set-tracked-metrics",
    }
)

_JSON_ARGUMENT_TYPES = {
    ArgumentValueType.JSON,
    ArgumentValueType.JSON_OR_EMPTY,
    ArgumentValueType.JSON_OR_NULL,
}


class CommandRegistryTest(unittest.TestCase):
    def test_help_topics_are_unique_ordered_and_disjoint_from_commands(self) -> None:
        names = [topic.name for topic in HELP_TOPIC_SPECS]

        self.assertEqual(
            ["agent", "acquisition", "kernel", "outcomes", "protocol", "space"],
            names,
        )
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(set(names).isdisjoint(COMMAND_BY_NAME))

    def test_names_and_handlers_are_unique_and_complete(self) -> None:
        names = [spec.name for spec in COMMAND_SPECS]
        handlers = [spec.handler for spec in COMMAND_SPECS]

        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(handlers), len(set(handlers)))
        self.assertEqual(tuple(names), COMMANDS)
        self.assertEqual(set(names), set(COMMAND_BY_NAME))
        for spec in COMMAND_SPECS:
            self.assertIs(get_command_spec(spec.name), spec)

    def test_categories_are_exact_and_grouped_in_paper_order(self) -> None:
        actual = {spec.name: spec.category for spec in COMMAND_SPECS}
        category_runs = tuple(dict.fromkeys(spec.category for spec in COMMAND_SPECS))

        self.assertEqual(_EXPECTED_CATEGORIES, actual)
        self.assertEqual(tuple(CommandCategory), category_runs)

    def test_surrogate_commands_are_derived_from_effects(self) -> None:
        derived = frozenset(
            spec.name for spec in COMMAND_SPECS if spec.effects.requires_surrogate
        )
        visible_without_surrogate = {
            spec.name for spec in visible_command_specs(no_surrogate=True)
        }

        self.assertEqual(_EXPECTED_SURROGATE_COMMANDS, SURROGATE_COMMANDS)
        self.assertEqual(derived, SURROGATE_COMMANDS)
        self.assertTrue(SURROGATE_COMMANDS.isdisjoint(visible_without_surrogate))
        self.assertEqual(COMMAND_SPECS, visible_command_specs(no_surrogate=False))

    def test_related_commands_reference_other_public_commands(self) -> None:
        for spec in COMMAND_SPECS:
            with self.subTest(command=spec.name):
                self.assertTrue(spec.related_commands)
                self.assertNotIn(spec.name, spec.related_commands)
                self.assertTrue(set(spec.related_commands).issubset(COMMAND_BY_NAME))

    def test_related_help_topics_reference_public_topics(self) -> None:
        referenced: set[str] = set()
        for spec in COMMAND_SPECS:
            with self.subTest(command=spec.name):
                self.assertTrue(spec.related_help_topics)
                self.assertEqual(
                    len(spec.related_help_topics),
                    len(set(spec.related_help_topics)),
                )
                self.assertTrue(
                    set(spec.related_help_topics).issubset(HELP_TOPIC_BY_NAME)
                )
                referenced.update(spec.related_help_topics)

        self.assertEqual(
            {"acquisition", "kernel", "outcomes", "protocol", "space"},
            referenced,
        )

    def test_every_example_parses_from_its_command_spec(self) -> None:
        for spec in COMMAND_SPECS:
            for example in spec.examples:
                with self.subTest(command=spec.name, example=example):
                    tokens = shlex.split(example)
                    self.assertEqual(["lenz", spec.name], tokens[:2])
                    namespace = parse_command_args(spec, tokens[2:])
                    self.assertEqual("study.json", namespace.state)

    def test_every_json_value_in_an_example_is_valid_json(self) -> None:
        for spec in COMMAND_SPECS:
            json_flags = {
                argument.flag
                for argument in spec.arguments
                if argument.value_type in _JSON_ARGUMENT_TYPES
            }
            for example in spec.examples:
                tokens = shlex.split(example)
                for index, token in enumerate(tokens[:-1]):
                    if token not in json_flags:
                        continue
                    with self.subTest(command=spec.name, flag=token, example=example):
                        json.loads(tokens[index + 1])


class CommandParserTest(unittest.TestCase):
    def test_trial_lifecycle_commands_reject_source(self) -> None:
        arguments = {
            "submit": ["--state", "s.json", "--config", '{"x":0.5}'],
            "observe": [
                "--state",
                "s.json",
                "--config",
                '{"x":0.5}',
                "--metrics",
                '{"objective":1.0}',
            ],
            "fail": ["--state", "s.json", "--config", '{"x":0.5}'],
        }
        for command, command_arguments in arguments.items():
            with self.subTest(command=command):
                with self.assertRaises(CommandParseError):
                    parse_command_args(
                        get_command_spec(command),
                        [*command_arguments, "--source", "worker"],
                    )

    def test_failure_kind_defaults_to_other_and_accepts_crash(self) -> None:
        spec = get_command_spec("fail")

        default = parse_command_args(
            spec, ["--state", "s.json", "--config", '{"x":0.5}']
        )
        crash = parse_command_args(
            spec,
            [
                "--state",
                "s.json",
                "--config",
                '{"x":0.5}',
                "--kind",
                "crash",
            ],
        )

        self.assertEqual(default.kind, "other")
        self.assertEqual(crash.kind, "crash")

    def test_optional_around_value_preserves_bare_and_json_forms(self) -> None:
        spec = get_command_spec("suggest")

        bare = parse_command_args(spec, ["--state", "s.json", "--around"])
        explicit = parse_command_args(
            spec,
            ["--state", "s.json", "--around", '{"x":0.2}'],
        )

        self.assertEqual("", bare.around)
        self.assertEqual('{"x":0.2}', explicit.around)
        self.assertEqual(0.1, bare.radius)
        self.assertEqual("box", bare.around_shape)

    def test_suggest_parses_ephemeral_acquisition_and_zero_beta(self) -> None:
        spec = get_command_spec("suggest")

        omitted = parse_command_args(spec, ["--state", "s.json"])
        overridden = parse_command_args(
            spec,
            ["--state", "s.json", "--acqf", "ucb", "--beta", "0"],
        )

        self.assertIsNone(omitted.acqf)
        self.assertIsNone(omitted.beta)
        self.assertEqual("ucb", overridden.acqf)
        self.assertEqual(0.0, overridden.beta)

    def test_repeatable_initial_dataset_uses_an_independent_list(self) -> None:
        spec = get_command_spec("create")
        required = [
            "--state",
            "s.json",
            "--space",
            '{"x":{"kind":"range","lower":0,"upper":1}}',
            "--objectives",
            '{"performance":"maximize"}',
        ]

        omitted = parse_command_args(spec, required)
        second_omitted = parse_command_args(spec, required)
        repeated = parse_command_args(
            spec,
            [
                *required,
                "--initial-dataset",
                "a.json",
                "--initial-dataset",
                "b.json",
            ],
        )

        self.assertEqual([], omitted.initial_datasets)
        self.assertEqual([], second_omitted.initial_datasets)
        self.assertEqual(["a.json", "b.json"], repeated.initial_datasets)
        self.assertIsNot(omitted.initial_datasets, second_omitted.initial_datasets)
        self.assertIsNot(omitted.initial_datasets, repeated.initial_datasets)

    def test_store_true_and_choices_match_the_registry(self) -> None:
        incumbent = parse_command_args(
            get_command_spec("incumbent"),
            ["--state", "s.json", "--in-bounds"],
        )
        set_kernel = parse_command_args(
            get_command_spec("set-kernel"),
            ["--state", "s.json", "--kernel", "null", "--dry-run"],
        )
        suggest = get_command_spec("suggest")
        around_shape = next(
            argument
            for argument in suggest.arguments
            if argument.flag == "--around-shape"
        )

        self.assertTrue(incumbent.in_bounds)
        self.assertTrue(set_kernel.dry_run)
        self.assertEqual(ArgumentAction.STORE, around_shape.action)
        self.assertEqual(ArgumentValueType.STRING, around_shape.value_type)
        self.assertEqual(("box", "ellipsoid"), around_shape.choices)

        with self.assertRaisesRegex(CommandParseError, "invalid choice: 'sphere'"):
            parse_command_args(
                suggest,
                ["--state", "s.json", "--around-shape", "sphere"],
            )

    def test_parse_errors_keep_argparse_message_without_system_exit(self) -> None:
        with self.assertRaisesRegex(
            CommandParseError,
            "the following arguments are required: --state",
        ):
            parse_command_args(get_command_spec("status"), [])

        with self.assertRaisesRegex(
            CommandParseError,
            "unrecognized arguments: --unknown",
        ):
            parse_command_args(
                get_command_spec("status"),
                ["--state", "s.json", "--unknown"],
            )

    def test_public_options_do_not_accept_abbreviations(self) -> None:
        with self.assertRaisesRegex(
            CommandParseError,
            "unrecognized arguments: --ker",
        ):
            parse_command_args(
                get_command_spec("status"),
                ["--state", "s.json", "--ker"],
            )

    def test_query_commands_accept_exactly_one_config_input(self) -> None:
        for command in ("predict", "score"):
            spec = get_command_spec(command)
            with self.subTest(command=command, form="single"):
                parsed = parse_command_args(
                    spec,
                    ["--state", "s.json", "--config", '{"x":0.5}'],
                )
                self.assertEqual('{"x":0.5}', parsed.config)
                self.assertIsNone(parsed.configs)
            with self.subTest(command=command, form="batch"):
                parsed = parse_command_args(
                    spec,
                    ["--state", "s.json", "--configs", '[{"x":0.5}]'],
                )
                self.assertIsNone(parsed.config)
                self.assertEqual('[{"x":0.5}]', parsed.configs)
            with self.subTest(command=command, form="missing"):
                with self.assertRaisesRegex(
                    CommandParseError,
                    "one of the arguments --config --configs is required",
                ):
                    parse_command_args(spec, ["--state", "s.json"])
            with self.subTest(command=command, form="both"):
                with self.assertRaisesRegex(
                    CommandParseError,
                    "not allowed with argument --config",
                ):
                    parse_command_args(
                        spec,
                        [
                            "--state",
                            "s.json",
                            "--config",
                            '{"x":0.5}',
                            "--configs",
                            '[{"x":0.5}]',
                        ],
                    )


class CommandMetadataTest(unittest.TestCase):
    def test_registry_metadata_is_deterministic_schema_v1(self) -> None:
        first = json.dumps(
            registry_metadata(COMMAND_SPECS),
            sort_keys=True,
            separators=(",", ":"),
        )
        second = json.dumps(
            registry_metadata(COMMAND_SPECS),
            sort_keys=True,
            separators=(",", ":"),
        )
        decoded = cast(dict[str, Any], json.loads(first))

        self.assertEqual(first, second)
        self.assertEqual(CLI_SCHEMA_VERSION, decoded["schema_version"])
        self.assertEqual(list(COMMANDS), [item["name"] for item in decoded["commands"]])
        self.assertNotIn("handler", first)

    def test_every_command_metadata_has_a_factual_result_spec(self) -> None:
        for spec in COMMAND_SPECS:
            with self.subTest(command=spec.name):
                metadata = command_metadata(spec)
                result = cast(dict[str, object], metadata["result"])
                self.assertIsInstance(result, dict)
                self.assertTrue(spec.result.shape)
                self.assertTrue(spec.result.description)
                self.assertEqual(
                    {
                        "shape": spec.result.shape,
                        "description": spec.result.description,
                    },
                    result,
                )

    def test_special_argument_semantics_are_serialized(self) -> None:
        create = command_metadata(get_command_spec("create"))
        suggest = command_metadata(get_command_spec("suggest"))
        status = command_metadata(get_command_spec("status"))

        create_args = {
            cast(str, argument["flag"]): argument
            for argument in cast(list[dict[str, object]], create["arguments"])
        }
        suggest_args = {
            cast(str, argument["flag"]): argument
            for argument in cast(list[dict[str, object]], suggest["arguments"])
        }
        status_args = {
            cast(str, argument["flag"]): argument
            for argument in cast(list[dict[str, object]], status["arguments"])
        }

        self.assertEqual("append", create_args["--initial-dataset"]["action"])
        self.assertEqual([], create_args["--initial-dataset"]["default"])
        self.assertIsNone(create_args["--acqf"]["default"])
        self.assertEqual(list(ALL_ACQFS), create_args["--acqf"]["choices"])
        self.assertNotIn("--benchmark", create_args)
        self.assertTrue(create_args["--space"]["required"])
        self.assertTrue(create_args["--objectives"]["required"])
        self.assertEqual("?", suggest_args["--around"]["nargs"])
        self.assertEqual("", suggest_args["--around"]["const"])
        self.assertIsNone(suggest_args["--acqf"]["default"])
        self.assertEqual(list(ALL_ACQFS), suggest_args["--acqf"]["choices"])
        self.assertIsNone(suggest_args["--beta"]["default"])
        self.assertEqual(
            ["box", "ellipsoid"], suggest_args["--around-shape"]["choices"]
        )
        self.assertEqual("store_true", status_args["--kernel"]["action"])
        self.assertEqual(False, status_args["--kernel"]["default"])
        self.assertEqual(
            ["space", "outcomes", "acquisition", "kernel", "protocol"],
            create["related_help_topics"],
        )
        self.assertIn("acquisition", suggest["related_help_topics"])

        predict = command_metadata(get_command_spec("predict"))
        self.assertEqual(
            [
                {
                    "flags": ["--config", "--configs"],
                    "required": True,
                }
            ],
            predict["mutually_exclusive_argument_groups"],
        )


class AcquisitionContractTest(unittest.TestCase):
    def test_names_and_defaults_are_mode_specific(self) -> None:
        self.assertEqual(DEFAULT_SINGLE_OBJECTIVE_ACQF, "lognei")
        self.assertEqual(DEFAULT_MULTI_OBJECTIVE_ACQF, "lognehvi")
        self.assertEqual(
            SINGLE_OBJECTIVE_ACQFS,
            ("logei", "lognei", "qpi", "ucb", "qmes", "qjes", "sobol"),
        )
        self.assertEqual(
            MULTI_OBJECTIVE_ACQFS,
            ("logehvi", "lognehvi", "sobol"),
        )
        self.assertEqual(
            CONSTRAINED_SINGLE_OBJECTIVE_ACQFS,
            ("logei", "lognei", "sobol"),
        )
        for legacy in ("noisy_logei", "ehvi", "nehvi", "qlogehvi"):
            with self.subTest(legacy=legacy):
                self.assertNotIn(legacy, ALL_ACQFS)
        self.assertNotIn("pi", ALL_ACQFS)
