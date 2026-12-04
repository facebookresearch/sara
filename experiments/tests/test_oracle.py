# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Tests for the black-box oracle: token -> problem.evaluate + budget enforcement.

Uses the branin problem under the unit encoding (fast, no network) so the full
token -> registry -> Problem.evaluate path is exercised."""

from __future__ import annotations

import json
import unittest

from lenz_bench import oracle


class OracleTest(unittest.TestCase):
    def setUp(self) -> None:
        # Unique per test method: fbcode runs methods in parallel workers sharing
        # the tokens dir, so a fixed name races (one tearDown deletes another's file).
        self.token = f"pytest_oracle_{self._testMethodName}"
        self.meta_path = oracle.tokens_dir() / f"{self.token}.json"
        self.count_path = oracle.tokens_dir() / f"{self.token}.count"
        self.lock_path = oracle.tokens_dir() / f"{self.token}.count.lock"
        self.evaluation_log_path = (
            oracle.tokens_dir() / f"{self.token}.evaluations.jsonl"
        )
        self.evaluation_log_lock_path = (
            oracle.tokens_dir() / f"{self.token}.evaluations.jsonl.lock"
        )
        self.meta_path.write_text(
            json.dumps({"problem": "branin", "encoding": "unit", "budget": 2})
        )
        if self.count_path.exists():
            self.count_path.unlink()

    def tearDown(self) -> None:
        for path in (
            self.meta_path,
            self.count_path,
            self.lock_path,
            self.evaluation_log_path,
            self.evaluation_log_lock_path,
        ):
            if path.exists():
                path.unlink()

    def test_evaluate_returns_the_objective(self) -> None:
        result = oracle._evaluate(self.token, {"x0": 0.5, "x1": 0.5})
        self.assertIn("y", result)
        self.assertIsInstance(result["y"], float)
        records = [
            json.loads(line)
            for line in self.evaluation_log_path.read_text().splitlines()
        ]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["i"], 0)
        self.assertEqual(records[0]["status"], "ok")
        self.assertEqual(records[0]["config"], {"x0": 0.5, "x1": 0.5})
        self.assertEqual(records[0]["result"], result)

    def test_budget_is_enforced(self) -> None:
        # Budget is 2: two calls succeed, the third is refused.
        oracle._evaluate(self.token, {"x0": 0.1, "x1": 0.1})
        oracle._evaluate(self.token, {"x0": 0.2, "x1": 0.2})
        refused = oracle._evaluate(self.token, {"x0": 0.3, "x1": 0.3})
        self.assertEqual(refused, {"error": "budget exhausted"})
