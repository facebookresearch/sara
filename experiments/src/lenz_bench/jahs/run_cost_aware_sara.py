# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Run Sara on full-training JAHS with known, hidden, or learned runtime costs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone
from enum import Enum
from importlib import resources
from pathlib import Path
from typing import Any

from lenz_bench import isolation
from lenz_bench.jahs.full_training import JahsTrainingEvaluator
from lenz_bench.jahs.training import (
    CostVisibility,
    TrainingRecord,
    TrainingSpec,
    TrainingStudy,
)
from lenz_bench.jahs.training_protocol import SOCKET_MARKER, SOCKET_NAME
from lenz_bench.jahs.training_server import serve_training
from lenz_bench.paths import bench_root, variant_dir
from lenz_bench.runlog import Optimum, RunLog, Trial, write_log

# Prompt pair recorded (sha256 prefix 7831c181c971) by the archived JAHS cohorts.
_DEFAULT_PROMPT_VARIANT = "v10_5_nodiagnostics"
_MODEL = "anthropic/claude-opus-4-8"
_TASK = "cifar10"
_TASKS: tuple[str, ...] = (
    "cifar10",
    "fashion_mnist",
    "colorectal_histology",
)
_SARA_METRICS: tuple[str, ...] = (
    "FLOPS",
    "latency",
    "runtime",
    "size_MB",
    "train-acc",
    "valid-acc",
)
_THINKING_LEVELS: tuple[str, ...] = (
    "off",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
)


class TaskContext(str, Enum):
    """How much domain context the training task exposes to Sara."""

    SOURCE = "source"
    PARAMETERS_ONLY = "parameters_only"


class FeedbackMetrics(str, Enum):
    ALL = "all"
    OBJECTIVE_RUNTIME = "objective_runtime"

    @property
    def metrics(self) -> tuple[str, ...]:
        if self is FeedbackMetrics.OBJECTIVE_RUNTIME:
            return ("runtime", "valid-acc")
        return _SARA_METRICS


def _root() -> Path:
    root = bench_root() / "sara_cost"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _slug(value: str) -> str:
    return value.replace("/", "-").replace(":", "-")


def problem_name(task: str) -> str:
    """Return the canonical cost-aware problem name for a supported task."""
    if task not in _TASKS:
        raise ValueError(f"unknown JAHS task {task!r}; have {list(_TASKS)}")
    return f"jahs_{task}_cost"


def training_source() -> str:
    """Return the anonymous, outcome-free training source shown to Sara."""
    return (
        resources.files("lenz_bench.jahs").joinpath("training_program.txt").read_text()
    )


def runtime_history_source(task: str = _TASK) -> str:
    """Return the task-specific runtime-only Lenz initial dataset.

    The histories are generated locally from separately downloaded JAHS
    surrogates (see README) into ``$LENZ_JAHS_RUNTIME_HISTORY``; they are not
    distributed with this package.
    """
    problem_name(task)
    name = f"runtime_history_{task}_128.json"
    directory = os.environ.get("LENZ_JAHS_RUNTIME_HISTORY")
    if directory is None:
        raise FileNotFoundError(
            f"set LENZ_JAHS_RUNTIME_HISTORY to the directory holding {name}"
        )
    return (Path(directory).expanduser() / name).read_text()


def _task_introduction(task_context: TaskContext) -> list[str]:
    if task_context is TaskContext.SOURCE:
        return ["Optimize a full image-classification training pipeline."]
    return [
        "Optimize a black-box training pipeline.",
        "This is a black-box study. The only model information available is the parameter names and domains below. Do not inspect the opaque `train` executable.",
    ]


def _search_space_lines(task_context: TaskContext) -> list[str]:
    lines = [
        "- `N`: one of [1, 3, 5] (number of repeated cells)",
        "- `W`: one of [4, 8, 16] (base channel width)",
        "- `Op1` ... `Op6`: each one of [0, 1, 2, 3, 4]",
        "- `Resolution`: one of [0.25, 0.5, 1.0] (input-resolution multiplier)",
        "- `TrivialAugment`: one of [0, 1]",
        "- `Activation`: 0=ReLU, 1=Hardswish, 2=Mish",
        "- `LearningRate`: real in [0.001, 1.0], log scale",
        "- `WeightDecay`: real in [0.00001, 0.01], log scale",
        "The optimizer is fixed to SGD and is not a configurable key.",
    ]
    if task_context is TaskContext.SOURCE:
        lines.append(
            "The actual model/training recipe is available as `training_program.py`. You are explicitly allowed to read it for domain context. It contains no evaluator, measurements, or hidden outcomes; do not inspect the opaque `train` executable.",
        )
    return lines


def render_task(
    spec: TrainingSpec,
    task_context: TaskContext = TaskContext.SOURCE,
    feedback_metrics: FeedbackMetrics = FeedbackMetrics.ALL,
) -> str:
    """Render the complete agent contract without naming the benchmark."""
    if spec.cost_visibility is CostVisibility.KNOWN:
        cost_lines = [
            "Before launching a configuration you may call `./train quote '<config-json>'`.",
            "It returns the predicted epoch-200 training time and does not consume a launch.",
        ]
    elif spec.cost_visibility is CostVisibility.SURROGATE:
        cost_lines = [
            "Exact training time is unknown before launch, but `runtime_history.json` contains historical observations of the `training_time_seconds` metric from the same search space; load these observations into your Lenz state.",
        ]
    else:
        cost_lines = [
            "Training time is unknown before launch: `./train quote` is unavailable.",
            "You learn a run's training time only when that run completes.",
        ]
    feedback_lines = [
        "Each completed run returns all six signals:",
        "- `validation_accuracy` (maximize; the only scored objective)",
        "- `training_accuracy`",
        "- `training_time_seconds` (cumulative through epoch 200)",
        "- `inference_latency_seconds`",
        "- `flops_millions_per_example`",
        "- `model_size_mb`",
        "You may decide which auxiliary signals to record or track, but always observe validation accuracy.",
    ]
    if feedback_metrics is FeedbackMetrics.OBJECTIVE_RUNTIME:
        feedback_lines = [
            "Each completed run returns only these two signals:",
            "- `validation_accuracy` (maximize; the only scored objective)",
            "- `training_time_seconds` (cumulative through epoch 200)",
            "You may decide whether to record or track training time, but always observe validation accuracy.",
        ]
    lines = [
        *_task_introduction(task_context),
        "Every launch always runs all 200 epochs; early stopping is not available in this study.",
        "Maximize `validation_accuracy`. This is the only optimization objective.",
        "",
        "Search space (JSON keys and exact allowed values):",
        *_search_space_lines(task_context),
        "",
        *feedback_lines,
        "For every signal you do record, forward the returned numeric value verbatim at full precision; do not round or retype it.",
        "",
        f"Resources: {spec.workers} parallel workers, a {spec.deadline_seconds:g}-second simulated training deadline, and at most {spec.max_launches} launches.",
        "`./train wait` advances the simulated clock directly to the next completion or deadline; it does not sleep in real time. Every response includes `time_remaining_seconds`, the nonnegative simulated time left until the deadline.",
        "The scheduler is asynchronous and work-conserving: do not wait for all jobs in a wave. After each `wait`, observe every returned completion and immediately launch replacements on every available worker before calling `wait` again, whenever a valid run can still be launched and scored before the deadline.",
        "The deadline stops scoring and new launches. Runs already in flight must be drained with `wait` and observed in Lenz; a completion after the deadline is marked `late` and excluded from the benchmark score.",
        *cost_lines,
        "",
        "Training CLI (JSON in, JSON out):",
        "- `./train describe` -- resource and disclosure contract",
        "- `./train quote '<config-json>'` -- known-cost arm only",
        "- `./train launch '<config-json>'` -- occupy a free worker",
        "- `./train status` -- running and previously completed runs",
        "- `./train wait` -- reveal the next completion(s)",
        "There is no queue: if all workers are occupied, call `wait` before launching again.",
        "Keep the mapping between each Lenz trial and training `run_id`. Submit a Lenz trial before launching it, and observe it only after its completed metrics are returned.",
        "Keep Lenz state in `./state.json`. Use bash for both Lenz and the training CLI.",
    ]
    return "\n".join(lines)


def method_name(
    visibility: CostVisibility,
    task_context: TaskContext = TaskContext.SOURCE,
    feedback_metrics: FeedbackMetrics = FeedbackMetrics.ALL,
) -> str:
    """Return the artifact method name for one experimental arm."""
    method = f"sara_cost_{visibility.value}"
    if task_context is TaskContext.PARAMETERS_ONLY:
        method = f"{method}_parameters_only"
    if feedback_metrics is FeedbackMetrics.OBJECTIVE_RUNTIME:
        method = f"{method}_objective_runtime"
    return method


def run_stem(
    visibility: CostVisibility,
    seed: int,
    model: str,
    task: str = _TASK,
    task_context: TaskContext = TaskContext.SOURCE,
    feedback_metrics: FeedbackMetrics = FeedbackMetrics.ALL,
) -> str:
    """Return the stable artifact stem for one Sara run."""
    return (
        f"{problem_name(task)}__{method_name(visibility, task_context, feedback_metrics)}__"
        f"{_slug(model)}__seed{seed}"
    )


def _completed_trials(records: tuple[TrainingRecord, ...]) -> list[Trial]:
    completed = sorted(
        (record for record in records if record.status == "completed"),
        key=lambda record: (
            record.completed_at_seconds
            if record.completed_at_seconds is not None
            else float("inf"),
            record.run_id,
        ),
    )
    trials: list[Trial] = []
    for index, record in enumerate(completed):
        config = {
            name: float(value)
            for name, value in record.config.items()
            if isinstance(value, (int, float))
        }
        outcomes = {name: float(value) for name, value in record.metrics.items()}
        trials.append(
            Trial(
                i=index,
                config=config,
                observed=outcomes,
                oracle=outcomes,
                feasible=True,
            )
        )
    return trials


def _write_summary(
    *,
    path: Path,
    task: str,
    records: tuple[TrainingRecord, ...],
    spec: TrainingSpec,
    model: str,
    seed: int,
    variant: str,
    prompt_hash: str,
    task_hash: str,
    task_context: TaskContext,
    feedback_metrics: FeedbackMetrics,
    thinking: str,
    real_elapsed_seconds: float,
    pi_exit_code: int | None,
    timed_out: bool,
    sandbox: Path,
    trace: Path,
    ledger: Path,
    virtual_time_seconds: float,
) -> None:
    completed = [record for record in records if record.status == "completed"]
    late = [record for record in records if record.status == "late"]
    running = [record for record in records if record.status == "running"]
    summary: dict[str, Any] = {
        "problem": problem_name(task),
        "task": task,
        "method": method_name(spec.cost_visibility, task_context, feedback_metrics),
        "cost_visibility": spec.cost_visibility.value,
        "task_context": task_context.value,
        "seed": seed,
        "model": model,
        "thinking": thinking,
        "variant": variant,
        "prompt_hash": prompt_hash,
        "task_hash": task_hash,
        "feedback_metrics": feedback_metrics.value,
        "official_metrics": list(feedback_metrics.metrics),
        "workers": spec.workers,
        "deadline_seconds": spec.deadline_seconds,
        "max_launches": spec.max_launches,
        "target_epoch": spec.target_epoch,
        "launches": len(records),
        "completed": len(completed),
        "expired": 0,
        "late": len(late),
        "running_at_exit": len(running),
        "virtual_time_seconds": virtual_time_seconds,
        "real_elapsed_seconds": real_elapsed_seconds,
        "pi_exit_code": pi_exit_code,
        "timed_out": timed_out,
        "sandbox": str(sandbox),
        "trace": str(trace),
        "ledger": str(ledger),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if spec.cost_visibility is CostVisibility.SURROGATE:
        history = runtime_history_source(task)
        summary["runtime_history"] = str(sandbox / "runtime_history.json")
        summary["runtime_history_sha256"] = hashlib.sha256(history.encode()).hexdigest()
        summary["runtime_history_observations"] = len(
            json.loads(history)["observations"]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def run_sara(
    *,
    train_par: Path,
    cost_visibility: CostVisibility,
    seed: int,
    variant: str,
    prompt_dir: Path,
    timeout_seconds: float,
    workers: int = 4,
    deadline_seconds: float = 360_000.0,
    max_launches: int = 80,
    model: str = _MODEL,
    thinking: str = "high",
    task: str = _TASK,
    task_context: TaskContext = TaskContext.SOURCE,
    feedback_metrics: FeedbackMetrics = FeedbackMetrics.ALL,
    agent_env: Path | None = None,
) -> RunLog:
    """Run one SARA arm and persist its trace, schedule, summary, and RunLog.

    With ``agent_env`` set, Pi runs inside the bubblewrap namespace from
    ``lenz_bench.isolation`` and ``./train`` is a socket-only client.
    """
    if thinking not in _THINKING_LEVELS:
        raise ValueError(
            f"thinking must be one of {list(_THINKING_LEVELS)}, got {thinking!r}"
        )
    problem = problem_name(task)
    executable = train_par.expanduser().resolve()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(f"--train must be an executable, got {executable}")
    agent_prefix = (
        isolation.check_agent_env(agent_env.expanduser()) if agent_env else None
    )
    system_path = prompt_dir / "SYSTEM.md"
    reference_path = prompt_dir / "LENZ_REFERENCE.md"
    system_text = system_path.read_text()
    reference_text = reference_path.read_text()
    prompt_hash = hashlib.sha256(
        (system_text + "\0" + reference_text).encode()
    ).hexdigest()[:12]
    spec = TrainingSpec(
        workers=workers,
        deadline_seconds=deadline_seconds,
        max_launches=max_launches,
        target_epoch=200,
        cost_visibility=cost_visibility,
    )

    token = uuid.uuid4().hex[:12]
    sandbox = _root() / "sandboxes" / f"run_{token}"
    sandbox.mkdir(parents=True)
    train = sandbox / "train"
    shutil.copy2(executable, train)
    if agent_prefix is not None:
        isolation.stage_client(
            sandbox,
            "train",
            Path(str(resources.files("lenz_bench.jahs").joinpath("training_protocol.py"))),
        )
    task_text = render_task(spec, task_context, feedback_metrics)
    task_hash = hashlib.sha256(task_text.encode()).hexdigest()[:12]
    (sandbox / "task.md").write_text(task_text + "\n")
    if task_context is TaskContext.SOURCE:
        (sandbox / "training_program.py").write_text(training_source())
    if cost_visibility is CostVisibility.SURROGATE:
        (sandbox / "runtime_history.json").write_text(runtime_history_source(task))

    output_dir = variant_dir(variant)
    stem = run_stem(cost_visibility, seed, model, task, task_context, feedback_metrics)
    traces = output_dir / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    trace = traces / f"{stem}.jsonl"
    trace.unlink(missing_ok=True)
    ledgers = output_dir / "ledgers"
    ledger = ledgers / f"{stem}.jsonl"
    ledger.unlink(missing_ok=True)
    summaries = output_dir / "summaries"
    summary_path = summaries / f"{stem}.json"
    summary_path.unlink(missing_ok=True)
    stdout_path = traces / f"{stem}.stdout.txt"

    evaluator = JahsTrainingEvaluator(task=task, metrics=feedback_metrics.metrics)
    study = TrainingStudy(evaluator, spec, ledger_path=ledger)
    socket_path = sandbox / SOCKET_NAME
    marker = sandbox / SOCKET_MARKER
    pi_args = [
        "--print",
        *isolation.PI_RESTRICTIONS,
        "--model",
        model,
        "--thinking",
        thinking,
        "--tools",
        "bash",
        "--system-prompt",
        system_text,
        "--append-system-prompt",
        reference_text,
        "--session",
        f"{isolation.WORKSPACE}/trace.jsonl" if agent_prefix else str(trace),
        task_text,
    ]
    command = ["pi", *pi_args]
    if agent_prefix is not None:
        command = isolation.bwrap_command(
            pi_args, sandbox, _root() / "homes" / f"run_{token}", agent_prefix
        )
    environment = {**os.environ, "LENZ_SEED": str(seed), "LENZ_OPLOG": "1"}
    timed_out = False
    exit_code: int | None = None
    final_status: dict[str, object] = {}
    started = time.monotonic()
    try:
        with serve_training(socket_path=socket_path, study=study):
            marker.write_text(SOCKET_NAME)
            try:
                with stdout_path.open("w") as output:
                    completed_process = subprocess.run(
                        command,
                        cwd=str(sandbox),
                        env=environment,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        timeout=timeout_seconds,
                        check=False,
                    )
                exit_code = completed_process.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                marker.unlink(missing_ok=True)
                if agent_prefix is not None and (sandbox / "trace.jsonl").exists():
                    shutil.copy2(sandbox / "trace.jsonl", trace)
    finally:
        records = study.history()
        final_status = study.status()
        study.write_ledger()
        study.close()
    real_elapsed = time.monotonic() - started

    log = RunLog(
        problem=problem,
        method=method_name(cost_visibility, task_context, feedback_metrics),
        seed=seed,
        structure="soo",
        dim=13,
        num_trials=max_launches,
        objectives={"validation_accuracy": "max"},
        constraints=[],
        ref_point=None,
        optimum=Optimum(value=None),
        trials=_completed_trials(records),
        model=model,
        n_init=None,
        variant=variant,
        prompt_hash=prompt_hash,
        thinking=thinking,
    )
    write_log(log, directory=output_dir)
    _write_summary(
        path=summary_path,
        task=task,
        records=records,
        spec=spec,
        model=model,
        seed=seed,
        variant=variant,
        prompt_hash=prompt_hash,
        task_hash=task_hash,
        task_context=task_context,
        feedback_metrics=feedback_metrics,
        thinking=thinking,
        real_elapsed_seconds=real_elapsed,
        pi_exit_code=exit_code,
        timed_out=timed_out,
        sandbox=sandbox,
        trace=trace,
        ledger=ledger,
        virtual_time_seconds=float(final_status["virtual_time_seconds"]),
    )
    oplog = sandbox / "lenz_ops.jsonl"
    if oplog.exists():
        oplog_dir = output_dir / "oplogs"
        oplog_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(oplog, oplog_dir / f"{stem}.jsonl")
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        type=Path,
        default=shutil.which("lenz-bench-train"),
        help="training CLI executable (default: the installed lenz-bench-train)",
    )
    parser.add_argument("--task", choices=_TASKS, default=_TASK)
    parser.add_argument(
        "--task-context",
        choices=tuple(context.value for context in TaskContext),
        default=TaskContext.SOURCE.value,
    )
    parser.add_argument(
        "--feedback-metrics",
        choices=tuple(mode.value for mode in FeedbackMetrics),
        default=FeedbackMetrics.ALL.value,
    )
    parser.add_argument(
        "--cost-visibility",
        choices=tuple(visibility.value for visibility in CostVisibility),
        required=True,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--deadline-seconds", type=float, default=360_000.0)
    parser.add_argument("--max-launches", type=int, default=80)
    parser.add_argument("--timeout-seconds", type=float, default=28_800.0)
    parser.add_argument("--model", default=_MODEL)
    parser.add_argument(
        "--thinking",
        choices=_THINKING_LEVELS,
        default="high",
    )
    parser.add_argument(
        "--prompt-dir",
        type=Path,
        default=Path(
            str(resources.files("lenz_bench").joinpath("sara_variants", _DEFAULT_PROMPT_VARIANT))
        ),
        help="directory containing SYSTEM.md and LENZ_REFERENCE.md "
        f"(default: packaged {_DEFAULT_PROMPT_VARIANT}, the archived JAHS pair)",
    )
    parser.add_argument(
        "--isolation",
        choices=("bwrap", "none"),
        default="bwrap",
        help="'bwrap' (default) runs pi in a bubblewrap namespace; 'none' is the "
        "original native runner",
    )
    parser.add_argument(
        "--agent-env",
        type=Path,
        default=None,
        help="virtualenv with lenz (but not lenz_bench) for the agent; required "
        "with --isolation bwrap",
    )
    parser.add_argument("--variant", default=None)
    args = parser.parse_args()
    visibility = CostVisibility(args.cost_visibility)
    task_context = TaskContext(args.task_context)
    variant = args.variant or f"v10-jahs-{visibility.value}"
    if args.train is None:
        parser.error("lenz-bench-train not found; pass --train")
    if args.isolation == "bwrap" and args.agent_env is None:
        parser.error("--isolation bwrap requires --agent-env")
    log = run_sara(
        train_par=args.train,
        cost_visibility=visibility,
        seed=args.seed,
        variant=variant,
        prompt_dir=args.prompt_dir,
        timeout_seconds=args.timeout_seconds,
        workers=args.workers,
        deadline_seconds=args.deadline_seconds,
        max_launches=args.max_launches,
        model=args.model,
        thinking=args.thinking,
        task=args.task,
        task_context=task_context,
        feedback_metrics=FeedbackMetrics(args.feedback_metrics),
        agent_env=args.agent_env if args.isolation == "bwrap" else None,
    )
    print(
        f"{log.problem} {log.method}[{log.model}] seed={log.seed} "
        f"completed={len(log.trials)}"
    )


if __name__ == "__main__":
    main()
