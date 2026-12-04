# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Run SARA (the lenz agent on pi) as a benchmark competitor.

Per (problem, seed[, arm]): build an opaque sandbox -- a random-token directory
holding only the task, a `.token`, and an `evaluate` symlink to the oracle.
Launch pi headless, then harvest two artifacts:

- the ``RunLog`` -- the same rich schema as the baselines, plotted in the SARA
  slot. SARA's oracle returns the noiseless value, so her reported metrics are the
  ``oracle`` outcomes; the optimum is attached here, never shown to SARA.
- pi's session trace (jsonl) in ``results/sara_traces`` (also a leakage audit).

The whole run is driven by ``Problem.agent_spec(encoding)`` -- one code path for
single-objective, constrained, and multi-objective problems:
- no-prior arm (UNIT): a neutral cube ``x0..xd`` + metric ``y`` (leakage shield).
- with-prior arm (NATIVE): the real parameter names/ranges/scales, the real
  objective/constraint names, and any domain context inline. The task lists
  the search space first, then the prior context (SARA gets bash only, no `read`).

    lenz-bench-sara --agent-env /path/to/agent-venv --model provider/model \
      --problem branin --arm prior
    lenz-bench-sara --agent-env /path/to/agent-venv --model provider/model \
      --problem lcbench_dionis --arm prior --seed 0

``--isolation bwrap`` (default) runs Pi in the namespace from
``lenz_bench.isolation``; ``--isolation none`` reproduces the original native
runner, whose only boundary is the opaque token directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import uuid
from enum import Enum
from pathlib import Path
from importlib.resources import files
from typing import Any

from lenz_bench import isolation
from lenz_bench.encoding import Encoding
from lenz_bench.oracle_ledger import read_evaluations
from lenz_bench.oracle_protocol import SOCKET_MARKER, SOCKET_NAME
from lenz_bench.paths import bench_root, variant_dir
from lenz_bench.problem import AgentSpec, Problem, ProblemMeta
from lenz_bench.registry import get_problem
from lenz_bench.runlog import RunLog, Trial, write_log
from lenz_bench.sandbox_resources import (
    reference_bundle_names,
    stage_evaluate_only_extension,
    stage_reference_bundle,
)
from lenz_bench.warm_oracle import serve

# The SARA prompt pair lives per-variant under the packaged sara_variants/<tag>/
# (or any directory passed as the variant). Each variant is one
# (SYSTEM.md, LENZ_REFERENCE.md) pair; results are written to runs/<tag>/.
_DEFAULT_VARIANT = "v10_5"

# Public pi model routes (provider/id). Pass a short alias below or any full pi
# pattern (optionally with ":thinking"); always prefix the provider.
# pi thinking/effort levels, passed through via --thinking. On Opus 4.x these map
# to Anthropic's effort enum. Default "high"; drop to "off" for the no-think ablation.
_THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh")


class _ToolMode(Enum):
    SHELL = "shell"
    EVALUATE_ONLY = "evaluate_only"


_MODELS: dict[str, str] = {
    "opus-4-8": "anthropic/claude-opus-4-8",
    "opus-4-7": "anthropic/claude-opus-4-7",
    "gpt-5.5": "openai/gpt-5.5",
    "sonnet-4-6": "anthropic/claude-sonnet-4-6",
    "haiku-4-5": "anthropic/claude-haiku-4-5",
    "gemini-3.1-pro": "google/gemini-3.1-pro-preview",
}


def _variant_dir(variant: str) -> Path:
    """A packaged variant tag, or a directory holding a prompt pair."""
    if Path(variant).is_dir():
        return Path(variant)
    base = Path(str(files("lenz_bench").joinpath("sara_variants", variant)))
    if not (base / "SYSTEM.md").is_file():
        raise ValueError(f"unknown prompt variant {variant!r}")
    return base


def _prompt_paths(variant: str) -> tuple[Path, Path]:
    """The (system prompt, lenz reference) file paths for a prompt variant."""
    base = _variant_dir(variant)
    return base / "SYSTEM.md", base / "LENZ_REFERENCE.md"

_DIRECTION_WORD: dict[str, str] = {"min": "minimize", "max": "maximize"}

# Reusable algorithmic hints injected into the PROBLEM task (not the system prompt)
# via --task-hint-name. Add entries here to make a hint a named, version-controlled
# lever; --task-hint <raw text> still works for ad-hoc one-offs.
_TASK_HINTS: dict[str, str] = {
    "diverse3": (
        "Instead of finding a single best configuration, find the three best "
        "configurations whose pairwise normalized Euclidean distance is at least 0.3."
    ),
    "turbo": (
        "Note: in high-dimensional search spaces like this one, trust-region methods "
        "such as TuRBO -- which keep a local region around the incumbent and shrink or "
        "expand it based on recent progress -- are known to perform particularly well; "
        "a local, trust-region-style search is often more effective here than global "
        "surrogate modeling."
    ),
    "optional-reference": "Optional reference material may be available in ./references",
    "colleague-paper": (
        "A colleague suggested that the ideas in this paper might be useful here."
    ),
}


def _root() -> Path:
    path = bench_root() / "sara" / "_tokens"
    path.mkdir(parents=True, exist_ok=True)
    return path.parent


def _slug(model: str) -> str:
    """Filesystem-safe model tag, e.g. anthropic/claude-opus-4-7 -> anthropic-claude-opus-4-7."""
    return model.replace("/", "-").replace(":", "-")


def _param_line(name: str, lower: float, upper: float, log: bool, integer: bool) -> str:
    notes = []
    if log:
        notes.append("log-scale")
    if integer:
        notes.append("integer")
    suffix = f" ({', '.join(notes)})" if notes else ""
    return f"- {name}: real in [{lower:g}, {upper:g}]{suffix}"


def _render_task(
    spec: AgentSpec,
    budget: int,
    tool_mode: _ToolMode = _ToolMode.SHELL,
    ref_point: list[float] | None = None,
    task_hint: str | None = None,
) -> str:
    """The problem-specific task text: search space first, then (optionally) the
    prior context inline. For MOO, ``ref_point`` is aligned to objectives."""
    objectives = list(spec.objectives.items())
    lines: list[str] = []
    if len(objectives) == 1:
        name, direction = objectives[0]
        lines.append(
            f"{_DIRECTION_WORD[direction].capitalize()} a black-box objective "
            f"`{name}` over the search space below."
        )
    else:
        parts = [f"{_DIRECTION_WORD[d]} `{n}`" for n, d in objectives]
        suffix = (
            " -- map the Pareto front."
            if tool_mode is _ToolMode.EVALUATE_ONLY
            else " -- map the Pareto front (configure lenz with multiple objectives)."
        )
        lines.append("Multi-objective problem: " + " and ".join(parts) + suffix)
        if ref_point is not None and tool_mode is not _ToolMode.EVALUATE_ONLY:
            ref_json = json.dumps(dict(zip(spec.objectives, ref_point)))
            lines.append(
                f"Use this hypervolume reference point (the worst value per "
                f"objective): {ref_json}. Set it explicitly when you create the "
                f"problem -- pass `--reference-point '{ref_json}'` to `lenz create` "
                f"(or run `lenz set-reference-point --state ./state.json "
                f"--reference-point '{ref_json}'`) so hypervolume is measured "
                f"against it, not inferred from the observed data."
            )
    lines += ["", "Search space:"]
    lines += [
        _param_line(p.name, p.lower, p.upper, p.log_scale, p.integer)
        for p in spec.params
    ]
    if spec.constraints:
        joined = ", ".join(f"`{c}`" for c in spec.constraints)
        lines += [
            "",
            f"Constraints: keep {joined} >= 0 (that is the feasible region).",
        ]
    config_keys = ", ".join(f'"{p.name}": <v>' for p in spec.params)
    outcome_keys = ", ".join(
        f'"{n}": <number>' for n in [*spec.objectives, *spec.constraints]
    )
    if tool_mode is _ToolMode.EVALUATE_ONLY:
        lines += [
            "",
            f"Evaluate a candidate with the `evaluate` tool (config `{{{config_keys}}}`) "
            f"-> `{{{outcome_keys}}}` (all outcomes returned on every call).",
        ]
    else:
        lines += [
            "",
            f"Evaluate a candidate from this directory: `./evaluate '{{{config_keys}}}'` "
            f"-> `{{{outcome_keys}}}` (all outcomes are returned on every call).",
        ]
    if spec.prior:
        context = "Problem context (describes the parameters and the problem):"
        if tool_mode is not _ToolMode.EVALUATE_ONLY:
            context = (
                "Problem context (describes the parameters and what is known about the "
                "problem; define your lenz problem from it):"
            )
        lines += [
            "",
            context,
            "",
            spec.prior,
        ]
    if task_hint:
        lines += ["", task_hint]
    budget_line = f"Budget: {budget} evaluations."
    if tool_mode is not _ToolMode.EVALUATE_ONLY:
        budget_line += " Keep your lenz state in ./state.json."
    lines += ["", budget_line]
    return "\n".join(lines)


class _Setup:
    """Everything that distinguishes a run, derived from the problem's agent spec:
    the task text, oracle token metadata, the pi tool allowlist, and the metadata
    the harvest needs to build a structure-correct RunLog."""

    def __init__(
        self,
        problem_key: str,
        seed: int,
        arm: str,
        tool_mode: _ToolMode = _ToolMode.SHELL,
        task_hint: str | None = None,
        budget: int | None = None,
    ) -> None:
        problem = get_problem(problem_key)
        if budget is not None and not 1 <= budget <= problem.num_trials:
            raise ValueError(
                f"--budget must be between 1 and {problem.num_trials} for "
                f"{problem_key}, got {budget}"
            )
        self.oracle_problem: Problem = problem
        encoding = Encoding.NATIVE if arm == "prior" else Encoding.UNIT
        self.problem: str = problem_key
        self.seed: int = seed
        self.encoding: Encoding = encoding
        self.spec: AgentSpec = problem.agent_spec(encoding)
        # Structure / reference point / optimum are numeric and name-independent,
        # so they come from the native Ax problem regardless of the arm's naming.
        self.meta: ProblemMeta = problem.meta(Encoding.NATIVE)
        self.budget: int = problem.num_trials if budget is None else budget
        self.method: str = "sara_prior" if arm == "prior" else "sara"
        # The prior context is embedded in the task text (see _render_task), not a
        # file to read -- so SARA never needs the `read` tool. bash-only, both arms.
        self.tools: str = "bash"
        # Observation-noise fraction (0 = noiseless), pinned into the token so the
        # oracle serves noisy values to SARA while the harvest re-evaluates noiseless
        # for scoring. Set via the LENZ_NOISE env at launch.
        self.noise_fraction: float = float(os.environ.get("LENZ_NOISE", "0") or "0")
        self.token_meta: dict[str, Any] = {
            "problem": problem_key,
            "encoding": encoding.value,
            "budget": self.budget,
            # For seeded problems (per-seed shifted synthetics) the oracle must
            # apply the same shift the baselines used for this seed.
            "seed": seed,
            "noise_fraction": self.noise_fraction,
        }
        self.task: str = _render_task(
            self.spec, self.budget, tool_mode, self.meta.ref_point, task_hint
        )


def _harvest(
    setup: _Setup,
    evaluation_log_path: Path,
    model: str,
    variant: str,
    prompt_hash: str,
    thinking: str,
    task_hint: str | None,
    reference_bundle: str | None,
    reference_hashes: dict[str, str],
) -> RunLog:
    """Build a structure-correct ``RunLog`` from the oracle-owned ledger."""
    if not evaluation_log_path.exists():
        raise RuntimeError(
            f"no oracle ledger at {evaluation_log_path}: the agent produced no "
            "successful or failed evaluations. No RunLog written."
        )
    objective_names = list(setup.spec.objectives)
    constraint_names = setup.spec.constraints

    trials: list[Trial] = []
    for record in read_evaluations(evaluation_log_path):
        if record["status"] != "ok":
            continue
        metrics = record["result"]
        if not all(
            name in metrics and isinstance(metrics[name], (int, float))
            for name in objective_names
        ):
            continue
        outcomes = {
            name: float(metrics[name])
            for name in (*objective_names, *constraint_names)
            if name in metrics and isinstance(metrics[name], (int, float))
        }
        raw_config = record["config"]
        config = {
            name: float(value)
            for name, value in raw_config.items()
            if isinstance(value, (int, float))
        }
        # observed is exactly what the oracle returned to the agent; oracle is the
        # noiseless truth for scoring. With noise on, re-evaluate the exact config
        # through the problem (default noise_fraction=0 -> noiseless).
        oracle = outcomes
        if setup.noise_fraction > 0.0 and config:
            try:
                true = get_problem(setup.problem).evaluate(
                    config, setup.encoding, seed=setup.seed
                )
                oracle = {
                    name: float(true[name])
                    for name in (*objective_names, *constraint_names)
                    if name in true
                }
            except (KeyError, ValueError, TypeError):
                oracle = outcomes
        feasible = all(oracle.get(name, 0.0) >= 0.0 for name in constraint_names)
        trials.append(
            Trial(
                i=int(record["i"]),
                config=config,
                observed=outcomes,
                oracle=oracle,
                feasible=feasible,
            )
        )
        if len(trials) >= setup.budget:
            break

    log = RunLog(
        problem=setup.problem,
        method=setup.method,
        seed=setup.seed,
        structure=setup.meta.structure,
        dim=setup.meta.dim,
        num_trials=setup.budget,
        objectives=setup.spec.objectives,
        constraints=constraint_names,
        ref_point=setup.meta.ref_point,
        optimum=setup.meta.optimum,
        trials=trials,
        model=model,
        n_init=None,
        variant=variant,
        prompt_hash=prompt_hash,
        thinking=thinking,
        task_hint=task_hint,
        reference_bundle=reference_bundle,
        reference_hashes=reference_hashes,
    )
    write_log(log, directory=variant_dir(variant))
    return log


def run_sara(
    problem: str,
    seed: int,
    oracle: str,
    timeout_s: float,
    model: str,
    arm: str,
    variant: str = _DEFAULT_VARIANT,
    thinking: str = "high",
    task_hint: str | None = None,
    output_variant: str | None = None,
    budget: int | None = None,
    reference_bundle: str | None = None,
    isolate: bool = True,
    agent_env: str | None = None,
) -> RunLog:
    if not oracle:
        raise ValueError("no oracle executable: install lenz-bench-oracle or pass --oracle")
    oracle_path = Path(oracle).expanduser().resolve()
    if not oracle_path.is_file() or not os.access(oracle_path, os.X_OK):
        raise ValueError(f"--oracle must be an executable, got {oracle_path}")
    agent_prefix = None
    if isolate:
        if agent_env is None:
            raise ValueError("--isolation bwrap requires --agent-env")
        agent_prefix = isolation.check_agent_env(Path(agent_env).expanduser())

    # Evaluate-only variants carry an allowlist containing exactly `evaluate` and run
    # without Pi's builtin tools. Variants without an allowlist use shell mode.
    system_path, reference_path = _prompt_paths(variant)
    result_variant = output_variant or variant
    allowlist_path = _variant_dir(variant) / "tools_allowlist.txt"
    selected_tools: tuple[str, ...] = ()
    tool_mode = _ToolMode.SHELL
    if allowlist_path.exists():
        selected_tools = tuple(
            name.strip()
            for name in allowlist_path.read_text().split(",")
            if name.strip()
        )
        if not selected_tools:
            raise ValueError(f"empty tools allowlist: {allowlist_path}")
        if selected_tools != ("evaluate",):
            raise ValueError(
                "unsupported tools allowlist; only evaluate-only mode is maintained"
            )
        tool_mode = _ToolMode.EVALUATE_ONLY
    setup = _Setup(
        problem,
        seed,
        arm,
        tool_mode=tool_mode,
        task_hint=task_hint,
        budget=budget,
    )

    # Prompt pair for this variant + a content hash (provenance in the RunLog).
    system_text = system_path.read_text()
    reference_text = reference_path.read_text()
    prompt_hash = hashlib.sha1(
        (system_text + "\0" + reference_text).encode()
    ).hexdigest()[:12]

    token = uuid.uuid4().hex[:12]
    sandbox = _root() / f"run_{token}"
    sandbox.mkdir(parents=True, exist_ok=True)
    (sandbox / ".token").write_text(token)
    evaluate = sandbox / "evaluate"
    if evaluate.exists() or evaluate.is_symlink():
        evaluate.unlink()
    evaluate.symlink_to(oracle_path)
    if agent_prefix is not None:
        # The host oracle is invisible inside the namespace; the sandbox gets a
        # socket-only client instead (the warm server is the only oracle path).
        isolation.stage_client(
            sandbox, "evaluate", Path(str(files("lenz_bench").joinpath("oracle_protocol.py")))
        )
    (sandbox / "task.md").write_text(setup.task)
    reference_hashes = (
        stage_reference_bundle(sandbox, reference_bundle)
        if reference_bundle is not None
        else {}
    )

    # A fresh session per run: a stale trace at this path makes pi RESUME the old
    # session (wrong cwd, spent budget), so remove it first. Traces live under the
    # variant's run dir so versions never collide.
    traces = variant_dir(result_variant) / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    stem = f"{setup.problem}__{setup.method}__{_slug(model)}__seed{seed}"
    trace = traces / f"{stem}.jsonl"
    if trace.exists():
        trace.unlink()
    oracle_logs = variant_dir(result_variant) / "oracle_logs"
    oracle_logs.mkdir(parents=True, exist_ok=True)
    evaluation_log_path = oracle_logs / f"{stem}.jsonl"
    if evaluation_log_path.exists():
        raise RuntimeError(f"refusing to overwrite oracle ledger {evaluation_log_path}")
    setup.token_meta["evaluation_log"] = str(evaluation_log_path)
    (_root() / "_tokens" / f"{token}.json").write_text(json.dumps(setup.token_meta))

    if tool_mode is _ToolMode.EVALUATE_ONLY:
        extension = stage_evaluate_only_extension(sandbox)
        tool_flags = [
            "--no-builtin-tools",
            "-e",
            str(extension),
            "--tools",
            ",".join(selected_tools),
        ]
    else:
        tool_flags = ["--tools", setup.tools]
    session = f"{isolation.WORKSPACE}/trace.jsonl" if agent_prefix else str(trace)
    if agent_prefix is not None and tool_mode is _ToolMode.EVALUATE_ONLY:
        tool_flags[tool_flags.index(str(extension))] = (
            f"{isolation.WORKSPACE}/{extension.name}"
        )
    pi_args = [
        "--print",
        *isolation.PI_RESTRICTIONS,
        "--model",
        model,
        "--thinking",
        thinking,
        *tool_flags,
        "--system-prompt",
        system_text,
        "--append-system-prompt",
        reference_text,
        "--session",
        session,
        setup.task,
    ]
    cmd = ["pi", *pi_args]
    if agent_prefix is not None:
        cmd = isolation.bwrap_command(
            pi_args, sandbox, _root() / "_homes" / token, agent_prefix
        )
    # Seed lenz's Sobol warm-up per replication so each seed gets a distinct init.
    # LENZ_SEED varies the Sobol warm-up per replication; LENZ_OPLOG turns on lenz's
    # per-call op-log (writes lenz_ops.jsonl into the sandbox next to state.json).
    env = {**os.environ, "LENZ_SEED": str(seed), "LENZ_OPLOG": "1"}
    socket_path = sandbox / SOCKET_NAME
    count_path = _root() / "_tokens" / f"{token}.count"
    socket_marker = sandbox / SOCKET_MARKER
    with serve(
        socket_path=socket_path,
        count_path=count_path,
        evaluation_log_path=evaluation_log_path,
        problem=setup.oracle_problem,
        encoding=setup.encoding,
        seed=setup.seed,
        budget=setup.budget,
    ):
        socket_marker.write_text(SOCKET_NAME)
        try:
            subprocess.run(
                cmd,
                cwd=str(sandbox),
                timeout=timeout_s,
                check=False,
                env=env,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            # A slow agent that hit the wall still gets harvested -- whatever
            # trials it observed are recorded rather than losing the whole run.
            pass
        finally:
            socket_marker.unlink(missing_ok=True)
            if agent_prefix is not None and (sandbox / "trace.jsonl").exists():
                shutil.copy2(sandbox / "trace.jsonl", trace)

    log = _harvest(
        setup,
        evaluation_log_path,
        model,
        result_variant,
        prompt_hash,
        thinking,
        task_hint,
        reference_bundle,
        reference_hashes,
    )
    # Collect lenz's per-call op-log (written into the sandbox when LENZ_OPLOG is set)
    # next to the runlog, named canonically so it maps to (problem, method, model, seed).
    oplog = sandbox / "lenz_ops.jsonl"
    if oplog.exists():
        oplog_dir = variant_dir(result_variant) / "oplogs"
        oplog_dir.mkdir(parents=True, exist_ok=True)
        (oplog_dir / f"{stem}.jsonl").write_text(oplog.read_text())
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--problem",
        required=True,
        help="problem key (e.g. branin, scaling, branin_currin, lcbench_dionis)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--arm",
        choices=("noprior", "prior"),
        default="prior",
        help="'prior' reveals real names/bounds + inline domain context; 'noprior' is the unit cube",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="model: a short alias (" + ", ".join(_MODELS) + ") or any full pi "
        "pattern (provider/id, optional :thinking). Aliases resolve to provider "
        "routes; bare ids without a provider will misroute.",
    )
    parser.add_argument(
        "--variant",
        default=_DEFAULT_VARIANT,
        help="packaged prompt variant tag (default v10_5, the ICLR-submission pair) or a "
        "directory with SYSTEM.md + LENZ_REFERENCE.md; writes runs/<tag>/",
    )
    parser.add_argument(
        "--output-variant",
        default=None,
        help="optional result tag: read prompts from --variant but write the RunLog, "
        "trace, and op-log under runs/<output-variant>/",
    )
    parser.add_argument(
        "--thinking",
        choices=_THINKING_LEVELS,
        default="high",
        help="pi thinking/effort level (default high); use 'off' for the no-think ablation",
    )
    parser.add_argument(
        "--oracle",
        default=shutil.which("lenz-bench-oracle"),
        help="oracle executable (default: the installed lenz-bench-oracle)",
    )
    parser.add_argument(
        "--isolation",
        choices=("bwrap", "none"),
        default="bwrap",
        help="'bwrap' (default) runs pi in a bubblewrap namespace without host "
        "evaluator/repository access; 'none' is the original native runner",
    )
    parser.add_argument(
        "--agent-env",
        default=None,
        help="virtualenv with lenz (but not lenz_bench) mounted for the agent; "
        "required with --isolation bwrap",
    )
    parser.add_argument("--timeout-s", type=float, default=3600.0)
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="optional evaluation budget override, capped at the problem default",
    )
    parser.add_argument(
        "--task-hint",
        default=None,
        help="extra text appended to the problem task (both arms) -- e.g. an "
        "algorithmic hint. Goes in the PROBLEM prompt, not the system prompt.",
    )
    parser.add_argument(
        "--task-hint-name",
        default=None,
        choices=sorted(_TASK_HINTS),
        help="use a named, version-controlled hint from _TASK_HINTS (e.g. 'turbo'). "
        "Appended to the PROBLEM task. --task-hint (raw text) overrides this.",
    )
    parser.add_argument(
        "--reference-bundle",
        choices=reference_bundle_names(),
        default=None,
        help="stage a named, version-controlled information treatment under "
        "./references and record its file hashes in the RunLog",
    )
    args = parser.parse_args()
    model = _MODELS.get(args.model, args.model)  # resolve alias, else pass through
    # Raw --task-hint wins; else resolve the named hint (if any) from the registry.
    task_hint = args.task_hint or (
        _TASK_HINTS[args.task_hint_name] if args.task_hint_name else None
    )
    log = run_sara(
        args.problem,
        args.seed,
        args.oracle,
        args.timeout_s,
        model,
        args.arm,
        args.variant,
        args.thinking,
        task_hint,
        args.output_variant,
        args.budget,
        args.reference_bundle,
        args.isolation == "bwrap",
        args.agent_env,
    )
    result_variant = args.output_variant or args.variant
    print(
        f"{args.problem} {log.method}[{model}] prompt_variant={args.variant} "
        f"output_variant={result_variant} "
        f"thinking={args.thinking} seed={args.seed} "
        f"structure={log.structure} budget={log.num_trials} evals={len(log.trials)}"
    )


if __name__ == "__main__":
    main()
