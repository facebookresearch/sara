# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Bubblewrap information boundary for SARA runs.

Public port of the namespace used by the rebuttal matched-context and JAHS
cohorts. Pi (and therefore every bash command the agent runs) executes in a
namespace that sees only:

- read-only system directories (``/usr``, ``/etc``, ``/lib64`` ...);
- the run workspace, mounted at ``/workspace``, holding the task, a socket-only
  client (``evaluate`` or ``train``) and the warm-server socket;
- a separate *agent environment* -- a virtualenv with ``lenz`` installed but not
  ``lenz_bench`` -- plus the Pi/node installation, all read-only;
- a fresh, empty ``$HOME`` and private ``/tmp``.

The host keeps the evaluator, oracle ledger, token metadata, results and this
repository; none are mounted. Network is shared so Pi can reach the provider
the user configured (credentials pass through the environment, e.g.
``ANTHROPIC_API_KEY``). Meta-internal launchers, gateways and credential mounts
from the original cohorts are intentionally not reproduced.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from importlib.resources import files
from pathlib import Path

WORKSPACE = "/workspace"
# Pi flags used for every isolated (and native) run: no discovered context files,
# extensions, MCP, skills or prompt templates. Explicit ``-e`` paths still load.
PI_RESTRICTIONS: tuple[str, ...] = (
    "--no-context-files",
    "--no-extensions",
    "--no-mcp",
    "--no-skills",
    "--no-prompt-templates",
)
_SYSTEM_DIRS = ("usr", "etc", "lib64")
_MERGED_DIRS = ("bin", "sbin", "lib")
_SCRUBBED_ENV = (
    "PYTHONPATH",
    "PYTHONHOME",
    "LD_LIBRARY_PATH",
    "VIRTUAL_ENV",
    "LENZ_BENCH_ROOT",
    "LENZ_JAHS_PYTHON",
    "LENZ_JAHS_DATA",
)


def _under_system(path: Path) -> bool:
    return any(path.is_relative_to(f"/{name}") for name in _SYSTEM_DIRS)


def _prefix_of(executable: str) -> Path:
    """Installation prefix of an executable (``<prefix>/bin/<exe>``)."""
    found = shutil.which(executable)
    if found is None:
        raise RuntimeError(f"`{executable}` is not on PATH")
    return Path(found).resolve().parent.parent


def _package_root(script: Path) -> Path:
    for parent in script.parents:
        if (parent / "package.json").is_file():
            return parent
    return script.parent


def check_agent_env(agent_env: Path) -> Path:
    """Fail closed unless ``agent_env`` has lenz and lacks the benchmark package."""
    python = agent_env / "bin" / "python"
    lenz = agent_env / "bin" / "lenz"
    if not (python.is_file() and lenz.is_file()):
        raise ValueError(f"agent env {agent_env} must contain bin/python and bin/lenz")
    probe = subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            "import importlib.util as u, json; "
            "print(json.dumps([m for m in ('lenz', 'lenz_bench', 'ax') "
            "if u.find_spec(m) is not None]))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    found = json.loads(probe.stdout)
    if "lenz" not in found or "lenz_bench" in found or "ax" in found:
        raise ValueError(
            f"agent env {agent_env} must import lenz but not lenz_bench or ax; "
            f"found {found}"
        )
    return agent_env.resolve()


def stage_client(sandbox: Path, client: str, protocol_source: Path) -> None:
    """Replace the native client with a socket-only script plus its transport."""
    target = sandbox / client
    if target.exists() or target.is_symlink():
        target.unlink()
    target.write_bytes(files("lenz_bench").joinpath("shims", client).read_bytes())
    target.chmod(0o755)
    shutil.copyfile(protocol_source, sandbox / protocol_source.name)


def bwrap_command(
    pi_args: list[str], sandbox: Path, home: Path, agent_env: Path
) -> list[str]:
    """Full argv running ``pi *pi_args`` inside the namespace."""
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        raise RuntimeError("bubblewrap (bwrap) is required; isolation cannot be weakened")
    args = [
        bwrap,
        "--unshare-all",
        "--share-net",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/dev/shm",
    ]
    for name in _SYSTEM_DIRS:
        if Path(f"/{name}").is_dir():
            args += ["--ro-bind", f"/{name}", f"/{name}"]
    for name in _MERGED_DIRS:
        path = Path(f"/{name}")
        if path.is_symlink():
            args += ["--symlink", os.readlink(path), f"/{name}"]
        elif path.is_dir():
            args += ["--ro-bind", f"/{name}", f"/{name}"]
    home.mkdir(parents=True, exist_ok=True)
    (home / ".pi" / "agent").mkdir(parents=True, exist_ok=True)
    (home / ".pi" / "agent" / "settings.json").write_text(
        json.dumps({"quietStartup": True, "enableInstallTelemetry": False})
    )
    user_home = os.path.expanduser("~")
    args += ["--bind", str(home), user_home, "--bind", str(sandbox), WORKSPACE]
    pi = shutil.which("pi")
    if pi is None:
        raise RuntimeError("`pi` is not on PATH; see https://pi.dev/docs/quickstart")
    pi_root = _package_root(Path(pi).resolve())
    mounts = {agent_env, _prefix_of("node"), pi_root}
    agent_python = (agent_env / "bin" / "python").resolve()
    mounts.add(agent_python.parent.parent)
    for mount in sorted(mounts):
        if not _under_system(mount):
            args += ["--ro-bind", str(mount), str(mount)]
    path = [str(agent_env / "bin"), str(_prefix_of("node") / "bin")]
    path.append(str(Path(pi).parent))
    path += ["/usr/local/bin", "/usr/bin", "/bin"]
    for name in _SCRUBBED_ENV:
        args += ["--unsetenv", name]
    args += [
        "--setenv",
        "HOME",
        user_home,
        "--setenv",
        "PATH",
        ":".join(path),
        "--setenv",
        "TMPDIR",
        "/tmp",
        "--chdir",
        WORKSPACE,
        "--",
        str(Path(pi).resolve()),
        *pi_args,
    ]
    return args
