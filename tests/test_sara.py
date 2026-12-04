# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema

"""Tests for the optional Pi-based Sara launcher."""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

from lenz.sara.entry import main


class SaraEntryTest(unittest.TestCase):
    def test_missing_pi_reports_public_install_guide(self) -> None:
        stderr = io.StringIO()
        with (
            mock.patch("shutil.which", return_value=None),
            contextlib.redirect_stderr(stderr),
        ):
            result = main([])

        self.assertEqual(result, 127)
        self.assertIn("https://pi.dev/docs/quickstart", stderr.getvalue())

    def test_launcher_uses_packaged_prompts_and_forwards_arguments(self) -> None:
        with (
            mock.patch("shutil.which", return_value="/usr/bin/pi"),
            mock.patch("subprocess.call", return_value=0) as call,
        ):
            result = main(
                [
                    "--model",
                    "provider/model",
                    "--thinking",
                    "xhigh",
                    "--name",
                    "study",
                ]
            )

        self.assertEqual(result, 0)
        command = call.call_args.args[0]
        child_env = call.call_args.kwargs["env"]
        self.assertEqual(command[0], "/usr/bin/pi")
        self.assertIn("provider/model", command)
        self.assertIn("xhigh", command)
        self.assertIn("# Sara", command[command.index("--system-prompt") + 1])
        self.assertIn("lenz", command[command.index("--append-system-prompt") + 1])
        self.assertEqual(command[-2:], ["--name", "study"])
        self.assertTrue(child_env["PATH"].startswith(str(Path(sys.executable).parent)))


if __name__ == "__main__":
    unittest.main()
