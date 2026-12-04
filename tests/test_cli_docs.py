# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Drift test for the checked-in generated CLI reference."""

from __future__ import annotations

import unittest
from pathlib import Path

from lenz.cli_help import render_cli_markdown


class GeneratedCliReferenceTest(unittest.TestCase):
    def test_checked_in_reference_matches_command_specs(self) -> None:
        reference = Path(__file__).parents[1] / "docs" / "cli.md"
        contents = reference.read_text(encoding="utf-8")

        self.assertEqual(contents, render_cli_markdown())
