# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Checks for the public port: exact prompts, the information boundary, shims."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from unittest import mock

from lenz_bench import isolation
from lenz_bench.encoding import Encoding
from lenz_bench.oracle_ledger import read_evaluations
from lenz_bench.oracle_protocol import SOCKET_MARKER, SOCKET_NAME
from lenz_bench.warm_oracle import serve


def _pair(variant: str) -> str:
    base = files("lenz_bench").joinpath("sara_variants", variant)
    system = base.joinpath("SYSTEM.md").read_text()
    reference = base.joinpath("LENZ_REFERENCE.md").read_text()
    return system + "\0" + reference


class _Sphere:
    def evaluate(
        self, config: Mapping[str, float], encoding: Encoding, seed: int | None = None
    ) -> dict[str, float]:
        return {"y": sum(float(v) ** 2 for v in config.values())}


class PromptIdentityTest(unittest.TestCase):
    def test_paper_prompt_pairs_match_recorded_hashes(self) -> None:
        # sara_runner provenance hash (sha1) recorded by the ICLR/rebuttal cohorts.
        self.assertEqual(
            "6a66b32fce72", hashlib.sha1(_pair("v10_5").encode()).hexdigest()[:12]
        )
        # JAHS runner provenance hash (sha256) recorded by the archived JAHS cohorts.
        self.assertEqual(
            "7831c181c971",
            hashlib.sha256(_pair("v10_5_nodiagnostics").encode()).hexdigest()[:12],
        )


class IsolationTest(unittest.TestCase):
    def test_agent_env_with_benchmark_package_is_rejected(self) -> None:
        # This test environment has lenz_bench installed, so it must be refused.
        with self.assertRaisesRegex(ValueError, "must import lenz but not lenz_bench"):
            isolation.check_agent_env(Path(sys.prefix))

    def test_missing_bwrap_fails_closed(self) -> None:
        with mock.patch("lenz_bench.isolation.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "isolation cannot be weakened"):
                isolation.bwrap_command([], Path("/s"), Path("/h"), Path("/a"))

    def test_namespace_launches_resolved_pi_symlink_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package, bin_dir = root / "package", root / "bin"
            package.mkdir()
            bin_dir.mkdir()
            target = package / "cli.js"
            target.write_text("// entrypoint")
            (bin_dir / "pi").symlink_to(target)
            agent = root / "agent"
            (agent / "bin").mkdir(parents=True)
            (agent / "bin/python").symlink_to(sys.executable)
            which = {"bwrap": "/usr/bin/bwrap", "node": "/usr/bin/node",
                     "pi": str(bin_dir / "pi")}
            with mock.patch("lenz_bench.isolation.shutil.which", side_effect=which.get):
                argv = isolation.bwrap_command([], root / "workspace", root / "home", agent)
            self.assertEqual(argv[argv.index("--") + 1], str(target))
            self.assertIn(str(package), argv)

    def test_namespace_mounts_only_workspace_agent_env_and_pi(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sandbox, home, agent = root / "sandbox", root / "home", root / "agent"
            for path in (sandbox, agent / "bin"):
                path.mkdir(parents=True)
            (agent / "bin" / "python").symlink_to(sys.executable)
            which = {"bwrap": "/usr/bin/bwrap", "node": "/usr/bin/node", "pi": "/usr/bin/pi"}
            with mock.patch(
                "lenz_bench.isolation.shutil.which", side_effect=which.get
            ):
                argv = isolation.bwrap_command(["--print", "task"], sandbox, home, agent)
            settings = json.loads((home / ".pi/agent/settings.json").read_text())
        self.assertEqual("/usr/bin/bwrap", argv[0])
        self.assertIn("--unshare-all", argv)
        self.assertIn("--cap-drop", argv)
        bind = argv.index(str(sandbox))
        self.assertEqual(["--bind", str(sandbox), "/workspace"], argv[bind - 1 : bind + 2])
        self.assertIn(str(agent), argv)
        self.assertEqual(["/usr/bin/pi", "--print", "task"], argv[argv.index("--") + 1 :])
        for name in isolation._SCRUBBED_ENV:
            self.assertIn(name, argv)
        self.assertTrue(settings["quietStartup"])


class SocketOnlyClientTest(unittest.TestCase):
    def test_staged_evaluate_client_uses_warm_oracle_and_budget(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sandbox = Path(directory)
            isolation.stage_client(
                sandbox,
                "evaluate",
                Path(str(files("lenz_bench").joinpath("oracle_protocol.py"))),
            )
            ledger = sandbox.parent / f"{sandbox.name}.ledger.jsonl"
            with serve(
                socket_path=sandbox / SOCKET_NAME,
                count_path=sandbox.parent / f"{sandbox.name}.count",
                evaluation_log_path=ledger,
                problem=_Sphere(),
                encoding=Encoding.UNIT,
                seed=0,
                budget=1,
            ):
                (sandbox / SOCKET_MARKER).write_text(SOCKET_NAME)
                run = [sys.executable, "./evaluate"]
                first = subprocess.run(
                    [*run, '{"x0": 0.5, "x1": 0.5}'],
                    cwd=sandbox, capture_output=True, text=True,
                )
                second = subprocess.run(
                    [*run, '{"x0": 0.1, "x1": 0.1}'],
                    cwd=sandbox, capture_output=True, text=True,
                )
            records = read_evaluations(ledger)
            ledger.unlink()
        self.assertEqual(0, first.returncode, first.stderr)
        self.assertEqual({"y": 0.5}, json.loads(first.stdout))
        self.assertEqual(1, second.returncode)
        self.assertEqual({"error": "budget exhausted"}, json.loads(second.stdout))
        self.assertEqual(1, len(records))
        self.assertEqual({"x0": 0.5, "x1": 0.5}, records[0]["config"])


class RuntimeHistoryTest(unittest.TestCase):
    def test_sobol_prefix_reproduces_archived_configuration_mapping(self) -> None:
        from lenz_bench.jahs.runtime_history import sobol_configs

        configs = sobol_configs()
        self.assertEqual(128, len(configs))
        # First archived observation (sobol_index:0); the values are pure Sobol
        # output mapped to the search space, independent of JAHS data.
        self.assertEqual(
            {
                "Activation": 2,
                "LearningRate": 0.9637664428963966,
                "N": 5,
                "Op1": 1,
                "Op2": 1,
                "Op3": 0,
                "Op4": 2,
                "Op5": 2,
                "Op6": 1,
                "Resolution": 0.25,
                "TrivialAugment": 1,
                "W": 16,
                "WeightDecay": 0.002701537536055122,
            },
            configs[0],
        )


# Fingerprints of the public LCBench evaluator under constraints-tested.txt
# (scikit-learn 1.6.1). Internal runs used a different scikit-learn build whose
# forests differ; see docs/reproduction.md.
_PUBLIC_MODEL_SHA256 = {
    "covertype": "7522209fdb855cdc3bf183de9b9740b8c356efa46fb2a41f5174a50a3d021290",
    "dionis": "d3112d19436e736fd0aefaada9f0a48a4945735418eddd1f489601138a4e5958",
}
_LCBENCH_CACHE = Path("~/.cache/ax_benchmark_data/LCBenchLite").expanduser()


class LCBenchFingerprintTest(unittest.TestCase):
    def test_pinned_public_evaluator_fingerprint(self) -> None:
        import sklearn

        if sklearn.__version__ != "1.6.1":
            self.skipTest("fingerprints are for constraints-tested.txt")
        from lenz_bench.registry import get_problem

        for dataset, expected in _PUBLIC_MODEL_SHA256.items():
            if not (_LCBENCH_CACHE / dataset / "metrics.parquet.gzip").is_file():
                self.skipTest(f"LCBench data for {dataset} not downloaded")
            model = get_problem(f"lcbench_{dataset}")._native.test_function.metric_surrogate
            digest = hashlib.sha256()
            for _, transform, columns in model[0].transformers_:
                if not columns:
                    continue
                digest.update(json.dumps(columns).encode())
                scaler = transform[-1] if hasattr(transform, "steps") else transform
                for name in ("scale_", "min_"):
                    digest.update(getattr(scaler, name).tobytes())
            for tree in model[-1].regressor_.estimators_:
                for name in ("children_left", "children_right", "feature", "threshold", "value"):
                    digest.update(getattr(tree.tree_, name).tobytes())
            with self.subTest(dataset=dataset):
                self.assertEqual(expected, digest.hexdigest())


if __name__ == "__main__":
    unittest.main()
