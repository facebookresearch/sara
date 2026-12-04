# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for lenz.adapters.oplog — the per-call operation log.

Most tests exercise the pure summarizers, error taxonomy, path derivation, and
sequence counter directly (no torch). One integration test drives real
``cli.dispatch`` to prove the seam records a faithful row.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path

from lenz.adapters import oplog
from lenz.contract import __version__


def _ns(**kw: object) -> argparse.Namespace:
    return argparse.Namespace(**kw)


def _rows(path: "str | Path") -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


class EnabledTest(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(lambda: os.environ.pop("LENZ_OPLOG", None))

    def test_enabled_by_default(self) -> None:
        os.environ.pop("LENZ_OPLOG", None)
        self.assertTrue(oplog.enabled())

    def test_explicit_false_values_disable(self) -> None:
        for value in ("0", "false", "FALSE", "no", "No", "off", "OFF"):
            with self.subTest(value=value):
                os.environ["LENZ_OPLOG"] = value
                self.assertFalse(oplog.enabled())

    def test_other_values_keep_logging_enabled(self) -> None:
        for value in ("", "1", "true", "yes", "on"):
            with self.subTest(value=value):
                os.environ["LENZ_OPLOG"] = value
                self.assertTrue(oplog.enabled())


class LogPathTest(unittest.TestCase):
    def test_path_is_state_sibling(self) -> None:
        self.assertEqual(oplog.log_path("/a/b/state.json"), Path("/a/b/lenz_ops.jsonl"))

    def test_relative_state_is_absolutized(self) -> None:
        self.assertTrue(oplog.log_path("state.json").is_absolute())


class TrialsBlockTest(unittest.TestCase):
    def test_counts_statuses(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = Path(d) / "state.json"
            state.write_text(
                json.dumps(
                    {
                        "trials": [
                            {"status": "observed"},
                            {"status": "observed"},
                            {"status": "submitted"},
                            {"status": "failed"},
                            {"status": "withdrawn"},
                        ]
                    }
                )
            )
            self.assertEqual(
                oplog.trials_block(str(state)),
                {
                    "total": 5,
                    "observed": 2,
                    "submitted": 1,
                    "failed": 1,
                    "withdrawn": 1,
                },
            )

    def test_missing_file_is_none(self) -> None:
        self.assertIsNone(oplog.trials_block("/no/such/state.json"))


class SummarizeArgsTest(unittest.TestCase):
    def test_suggest_keeps_q_and_steer(self) -> None:
        a = _ns(q=2, bounds=None, around="", radius=0.1)
        self.assertEqual(
            oplog.summarize_args("suggest", a),
            {"q": 2, "around": None, "radius": 0.1},
        )

    def test_suggest_keeps_ephemeral_acquisition(self) -> None:
        a = _ns(q=1, bounds=None, around=None, acqf="ucb", beta=0.0)

        self.assertEqual(
            oplog.summarize_args("suggest", a),
            {"q": 1, "acqf": "ucb", "beta": 0.0},
        )

    def test_predict_caps_configs_to_count(self) -> None:
        a = _ns(configs=json.dumps([{"x": i} for i in range(50)]))
        self.assertEqual(oplog.summarize_args("predict", a), {"n": 50})

    def test_submit_keeps_config(self) -> None:
        a = _ns(config=json.dumps({"x1": 1.0}))
        self.assertEqual(
            oplog.summarize_args("submit", a),
            {"config": {"x1": 1.0}},
        )

    def test_fail_keeps_config(self) -> None:
        a = _ns(config=json.dumps({"x1": 1.0}))
        self.assertEqual(
            oplog.summarize_args("fail", a),
            {"config": {"x1": 1.0}},
        )

    def test_withdraw_keeps_trial_id(self) -> None:
        self.assertEqual(
            oplog.summarize_args("withdraw", _ns(trial_id="trial_3")),
            {"trial_id": "trial_3"},
        )

    def test_set_bounds_kept_verbatim(self) -> None:
        a = _ns(bounds=json.dumps({"x1": [-2, 4]}))
        self.assertEqual(
            oplog.summarize_args("set-bounds", a), {"bounds": {"x1": [-2, 4]}}
        )

    def test_status_has_no_args(self) -> None:
        self.assertEqual(oplog.summarize_args("status", _ns()), {})


class SummarizeResultTest(unittest.TestCase):
    def test_suggest_reports_count_and_acqf(self) -> None:
        res = [{"config": {"x1": 1.0}, "acqf": "logei"}]
        self.assertEqual(
            oplog.summarize_result("suggest", res),
            {"n": 1, "acqf": "logei", "configs": [{"x1": 1.0}]},
        )

    def test_diagnostics_logged_whole(self) -> None:
        res = {"a": 1, "b": {"c": 2}}
        self.assertEqual(oplog.summarize_result("diagnostics", res), res)

    def test_observe_reports_status(self) -> None:
        res = {"trial_id": "t1", "status": "observed", "config": {}, "metrics": {}}
        self.assertEqual(
            oplog.summarize_result("observe", res),
            {"trial_id": "t1", "status": "observed"},
        )

    def test_fail_reports_status(self) -> None:
        res = {"trial_id": "t1", "status": "failed", "config": {}, "metrics": {}}
        self.assertEqual(
            oplog.summarize_result("fail", res),
            {"trial_id": "t1", "status": "failed"},
        )

    def test_withdraw_reports_status(self) -> None:
        result = {"trial_id": "t1", "status": "withdrawn", "metrics": {}}
        self.assertEqual(
            oplog.summarize_result("withdraw", result),
            {"trial_id": "t1", "status": "withdrawn"},
        )


class ErrorInfoTest(unittest.TestCase):
    def test_unknown_command(self) -> None:
        info = oplog.error_info("unknown command 'foo'; available: [...]")
        self.assertEqual(info["bucket"], "unknown_command")

    def test_typed_error_is_snake_bucketed(self) -> None:
        info = oplog.error_info("ValueError: something went wrong")
        self.assertEqual(info["type"], "ValueError")
        self.assertEqual(info["bucket"], "value_error")
        self.assertEqual(info["message"], "something went wrong")

    def test_bad_args(self) -> None:
        self.assertEqual(oplog.error_info("invalid arguments")["bucket"], "bad_args")


class RecordTest(unittest.TestCase):
    def test_one_line_per_call(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            env = {"ok": True, "command": "status", "result": {}}
            oplog.record(["status", "--state", state], _ns(), env, 1.5)
            oplog.record(["status", "--state", state], _ns(), env, 2.5)
            self.assertEqual(len(_rows(oplog.log_path(state))), 2)

    def test_row_has_expected_fields(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            env = {
                "ok": True,
                "command": "suggest",
                "result": [{"config": {"x1": 1.0}, "acqf": "logei"}],
            }
            oplog.record(
                ["suggest", "--state", state, "--q", "1"],
                _ns(q=1, bounds=None, around=None, radius=0.1),
                env,
                3.2,
            )
            row = _rows(oplog.log_path(state))[0]
            for k in (
                "ts",
                "seq",
                "command",
                "args",
                "ok",
                "compute_ms",
                "transport",
                "trials",
                "result",
                "error",
            ):
                self.assertIn(k, row)
            self.assertEqual(row["command"], "suggest")
            self.assertTrue(row["ok"])
            self.assertEqual(row["transport"], "in_process")
            self.assertEqual(row["result"]["n"], 1)
            self.assertIsNone(row["error"])

    def test_error_row(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            env = {"ok": False, "command": "observe", "error": "ValueError: nope"}
            oplog.record(["observe", "--state", state], None, env, 0.4)
            row = _rows(oplog.log_path(state))[0]
            self.assertFalse(row["ok"])
            self.assertIsNone(row["result"])
            self.assertEqual(row["error"]["type"], "ValueError")

    def test_unknown_command_uses_raw_args(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            env = {
                "ok": False,
                "command": "set-bnds",
                "error": "unknown command 'set-bnds'",
            }
            oplog.record(["set-bnds", "--state", state], None, env, 0.1)
            row = _rows(oplog.log_path(state))[0]
            self.assertEqual(row["args"], {"raw": ["set-bnds"]})
            self.assertEqual(row["error"]["bucket"], "unknown_command")

    def test_seq_continuous_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            env = {"ok": True, "command": "status", "result": {}}
            oplog.record(["status", "--state", state], _ns(), env, 1.0)
            oplog.record(["status", "--state", state], _ns(), env, 1.0)
            oplog._seq_counts.clear()  # simulate a new process (daemon restart)
            oplog.record(["status", "--state", state], _ns(), env, 1.0)
            self.assertEqual(
                [r["seq"] for r in _rows(oplog.log_path(state))], [1, 2, 3]
            )

    def test_trials_block_none_when_no_state_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            env = {"ok": True, "command": "status", "result": {}}
            oplog.record(["status", "--state", state], _ns(), env, 1.0)
            self.assertIsNone(_rows(oplog.log_path(state))[0]["trials"])

    def test_record_never_raises_without_state(self) -> None:
        # no --state → nothing to key the log on; must return quietly
        oplog.record(["status"], None, {"ok": True, "command": "status"}, 1.0)


class DispatchIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        os.environ.pop("LENZ_OPLOG", None)
        self.addCleanup(lambda: os.environ.pop("LENZ_OPLOG", None))
        oplog._seq_counts.clear()

    def test_explicit_opt_out_skips_log(self) -> None:
        from lenz.adapters.cli import dispatch

        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            os.environ["LENZ_OPLOG"] = "0"

            dispatch(["status", "--state", state])

            self.assertFalse(oplog.log_path(state).exists())

    def test_dispatch_writes_a_faithful_run(self) -> None:
        from lenz.adapters.cli import dispatch

        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            dispatch(
                [
                    "create",
                    "--state",
                    state,
                    "--space",
                    json.dumps(
                        {
                            "x1": {"kind": "range", "lower": -5, "upper": 10},
                            "x2": {"kind": "range", "lower": 0, "upper": 15},
                        }
                    ),
                    "--objectives",
                    json.dumps({"branin": "minimize"}),
                ]
            )
            dispatch(["suggest", "--state", state, "--q", "1"])
            dispatch(
                [
                    "submit",
                    "--state",
                    state,
                    "--config",
                    json.dumps({"x1": 0.0, "x2": 5.0}),
                ]
            )
            dispatch(
                [
                    "fail",
                    "--state",
                    state,
                    "--config",
                    json.dumps({"x1": 0.0, "x2": 5.0}),
                ]
            )
            submitted = dispatch(
                [
                    "submit",
                    "--state",
                    state,
                    "--config",
                    json.dumps({"x1": 1.0, "x2": 6.0}),
                ]
            )
            dispatch(
                [
                    "withdraw",
                    "--state",
                    state,
                    "--trial-id",
                    submitted["result"]["trial_id"],
                ]
            )
            dispatch(["status", "--state", state])
            rows = _rows(oplog.log_path(state))
            self.assertEqual(
                [r["command"] for r in rows],
                [
                    "create",
                    "suggest",
                    "submit",
                    "fail",
                    "submit",
                    "withdraw",
                    "status",
                ],
            )
            self.assertTrue(all(r["ok"] for r in rows))
            self.assertEqual([r["seq"] for r in rows], [1, 2, 3, 4, 5, 6, 7])
            self.assertEqual(rows[0]["transport"], "in_process")
            self.assertEqual(rows[0]["lenz_version"], __version__)
            self.assertNotIn("lenz_version", rows[1])
            self.assertEqual(
                rows[-1]["trials"],
                {
                    "total": 2,
                    "observed": 0,
                    "submitted": 0,
                    "failed": 1,
                    "withdrawn": 1,
                },
            )
