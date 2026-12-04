# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""lenz CLI command dispatcher used by the shell and warm-daemon transports.

Each command loads the state file, applies one Frame operation, persists, and
returns a JSON envelope. ``submit`` records in-flight work; ``observe``,
``fail``, and ``withdraw`` resolve it. v1 runs no evaluator — outcomes are
reported in. The
lightweight entry point normally executes this dispatcher inside a per-state
warm daemon.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from lenz.acquisition_contract import default_acqf
from lenz.adapters import oplog
from lenz.adapters.envelope import error, ok
from lenz.contract import (
    CommandParseError,
    CommandSpec,
    get_command_spec,
    parse_command_args,
    visible_command_specs,
)
from lenz.frame import Frame
from lenz.space import Space
from lenz.state import load, save
from lenz.types import (
    Constraint,
    KernelPolicy,
    Objective,
    OutcomeDataset,
    OutcomeObservation,
    Shelf,
)


def dispatch(argv: list[str], *, log_operations: bool | None = None) -> dict[str, Any]:
    """Run one CLI command (``argv[0]`` + flags) and return a JSON envelope.
    Domain/argument errors are returned as ``ok: false`` rather than raising.
    Every call is recorded to the op-log unless ``LENZ_OPLOG`` disables it."""
    start = time.perf_counter()
    args: argparse.Namespace | None = None
    nosurr = bool(os.environ.get("LENZ_NOSURROGATE"))
    visible = [spec.name for spec in visible_command_specs(nosurr)]
    command = argv[0] if argv else "<none>"
    try:
        spec = get_command_spec(command)
    except KeyError:
        spec = None
    if spec is not None and command not in visible:
        envelope = error(
            command,
            f"command '{command}' is disabled in no-surrogate mode",
            error_code="command_disabled",
        )
    elif spec is None:
        envelope = error(
            command,
            f"unknown command '{command}'; available: {visible}",
            error_code="unknown_command",
            details={"available": visible},
        )
    else:
        try:
            args = parse_command_args(spec, argv[1:])
            envelope = ok(command, resolve_command_handler(spec)(args))
        except CommandParseError as e:
            envelope = error(
                command,
                str(e),
                error_code="invalid_arguments",
            )
        except CommandHandlerResolutionError as e:
            envelope = error(
                command,
                str(e),
                error_code="internal_error",
            )
        except (
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            FileNotFoundError,
            json.JSONDecodeError,
        ) as e:
            error_code = {
                json.JSONDecodeError: "invalid_json",
                FileNotFoundError: "file_not_found",
                KeyError: "missing_key",
                ValueError: "invalid_value",
                TypeError: "invalid_value",
                AttributeError: "invalid_value",
            }.get(type(e), "error")
            details = (
                {"line": e.lineno, "column": e.colno}
                if isinstance(e, json.JSONDecodeError)
                else None
            )
            envelope = error(
                command,
                f"{type(e).__name__}: {e}",
                error_code=error_code,
                details=details,
            )
        except Exception as e:
            envelope = error(
                command,
                f"{type(e).__name__}: {e}",
                error_code="internal_error",
            )
    if log_operations is None:
        log_operations = oplog.enabled()
    if log_operations:
        oplog.record(argv, args, envelope, (time.perf_counter() - start) * 1000.0)
    return envelope


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: dispatch, print the JSON envelope, return the exit code."""
    result = dispatch(argv if argv is not None else sys.argv[1:])
    print(json.dumps(result))
    return 0 if result["ok"] else 1


# --- handler resolution -----------------------------------------------------


CommandHandler = Callable[[argparse.Namespace], Any]


class CommandHandlerResolutionError(RuntimeError):
    """A command specification names an unavailable handler."""


def resolve_command_handler(spec: CommandSpec) -> CommandHandler:
    """Resolve and validate a command's lazy ``module:function`` handler key."""

    module_name, separator, attribute_name = spec.handler.partition(":")
    if not separator or not module_name or not attribute_name:
        raise CommandHandlerResolutionError(
            f"command '{spec.name}' has invalid handler key '{spec.handler}'"
        )
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise CommandHandlerResolutionError(
            f"command '{spec.name}' handler module '{module_name}' could not be loaded"
        ) from error
    handler = getattr(module, attribute_name, None)
    if not callable(handler):
        raise CommandHandlerResolutionError(
            f"command '{spec.name}' handler '{spec.handler}' is not callable"
        )
    return cast(CommandHandler, handler)


# --- handlers ----------------------------------------------------------------


def _objectives_from_map(raw: dict[str, str]) -> list[Objective]:
    """Parse a {metric: "minimize"|"maximize"} map (insertion-ordered) into
    Objectives. Direction must be explicit — the agent has to resolve it."""
    if not raw:
        raise ValueError("objectives must name at least one metric")
    objs: list[Objective] = []
    for metric, direction in raw.items():
        if direction not in ("minimize", "maximize"):
            raise ValueError(
                f"objective '{metric}': direction must be 'minimize' or 'maximize', "
                f"got '{direction}'"
            )
        objs.append(Objective(metric, minimize=direction == "minimize"))
    return objs


def _shelf_from(
    objs: list[Objective],
    constraints: list[Constraint],
    acqf: str | None,
    reference_point: dict[str, float] | None = None,
    tracked_metrics: list[str] | None = None,
    kernel: KernelPolicy | None = None,
) -> Shelf:
    """A Shelf from the parsed objectives (one is single-objective, two or more
    is multi-objective)."""
    return Shelf(
        objectives=objs,
        acqf=(acqf if acqf is not None else default_acqf(is_moo=len(objs) > 1)),
        constraints=constraints,
        tracked_metrics=tracked_metrics or [],
        kernel=kernel,
        reference_point=reference_point,
    )


def _tracked_metrics_from_json(raw: str | None) -> list[str]:
    if raw is None:
        return []
    value = json.loads(raw)
    if not isinstance(value, list):
        raise ValueError("tracked_metrics must be a JSON array of metric names")
    metrics = cast(list[Any], value)
    if any(not isinstance(metric, str) or not metric for metric in metrics):
        raise ValueError("tracked metric names must be non-empty strings")
    if len(set(metrics)) != len(metrics):
        raise ValueError("tracked metric names must be unique")
    return cast(list[str], metrics)


def _kernel_policy_from_json(raw: str | None) -> KernelPolicy | None:
    if raw is None:
        return None
    value = json.loads(raw)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("kernel must be a JSON object or null")
    payload = cast(dict[str, Any], value)
    is_policy = "by_outcome" in payload or (
        "default" in payload and "composition" not in payload
    )
    if not is_policy:
        return KernelPolicy(default=dict(payload))
    unknown = set(payload) - {"default", "by_outcome"}
    if unknown:
        raise ValueError(f"kernel policy has unknown fields: {sorted(unknown)}")
    default = payload.get("default")
    by_outcome = payload.get("by_outcome", {})
    if default is not None and not isinstance(default, dict):
        raise ValueError("kernel.default must be a JSON object or null")
    if not isinstance(by_outcome, dict) or any(
        not isinstance(name, str) or not isinstance(expression, dict)
        for name, expression in by_outcome.items()
    ):
        raise ValueError("kernel.by_outcome must map outcome names to JSON objects")
    return KernelPolicy(
        default=dict(default) if isinstance(default, dict) else None,
        by_outcome={
            str(name): dict(cast(dict[str, Any], expression))
            for name, expression in by_outcome.items()
        },
    )


def _resolve_seed(arg_seed: int | None) -> int:
    """Sobol warm-up seed: explicit --seed wins, else $LENZ_SEED, else 42. Lets a
    harness vary the init per replication without the agent having to reason about
    it (set LENZ_SEED in the env); --seed stays available for explicit control."""
    if arg_seed is not None:
        return arg_seed
    env = os.environ.get("LENZ_SEED")
    return int(env) if env is not None else 42


def _validate_config(space: Space, config: dict[str, Any], context: str) -> None:
    invalid_names = [repr(name) for name in config if not isinstance(name, str)]
    if invalid_names:
        raise ValueError(f"{context} has non-string parameter names {invalid_names}")
    expected = set(space.names)
    actual = set(config)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(
            f"{context} must contain exactly the space parameters; "
            f"missing {missing}, unexpected {unexpected}"
        )

    spec = space.to_spec()
    for name in space.names:
        parameter = spec[name]
        value = config[name]
        if parameter["kind"] == "choice":
            values = cast(list[object], parameter["values"])
            if value not in values:
                raise ValueError(f"{context}.{name}={value!r} is not one of {values!r}")
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{context}.{name} must be a finite number")
        lower = float(cast(float, parameter["lower"]))
        upper = float(cast(float, parameter["upper"]))
        numeric = float(value)
        if numeric < lower or numeric > upper:
            raise ValueError(
                f"{context}.{name}={numeric} is outside [{lower}, {upper}]"
            )
        if parameter.get("type") == "int" and not numeric.is_integer():
            raise ValueError(f"{context}.{name}={numeric} must be an integer")
        step = parameter.get("step")
        if step is not None:
            offset = (numeric - lower) / float(cast(float, step))
            if not math.isclose(offset, round(offset), abs_tol=1e-9):
                raise ValueError(
                    f"{context}.{name}={numeric} is not aligned to step {step}"
                )


def _optional_source(value: Any, context: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{context} must be a string or null")
    return value


def _read_initial_dataset(path: str, frame: Frame) -> tuple[str, OutcomeDataset]:
    try:
        raw = json.loads(Path(path).read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: invalid JSON: {error.msg}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: initial dataset must be a JSON object")
    payload = cast(dict[str, Any], raw)
    if payload.get("version") != 1:
        raise ValueError(f"{path}: version must be 1")
    metric = payload.get("metric")
    if not isinstance(metric, str) or not metric:
        raise ValueError(f"{path}: metric must be one non-empty string")
    declared = {objective.metric for objective in frame.config.objective_specs()}
    declared.update(constraint.metric for constraint in frame.config.constraints)
    declared.update(frame.config.tracked_metrics)
    if metric not in declared:
        raise ValueError(
            f"{path}: metric '{metric}' is not declared as an objective, "
            f"constraint, or tracked metric; declared metrics: {sorted(declared)}"
        )
    raw_observations = payload.get("observations")
    if not isinstance(raw_observations, list):
        raise ValueError(f"{path}: observations must be a JSON array")

    observations: list[OutcomeObservation] = []
    for index, raw_observation in enumerate(raw_observations):
        context = f"{path}: metric '{metric}' observations[{index}]"
        if not isinstance(raw_observation, dict):
            raise ValueError(f"{context} must be a JSON object")
        observation = cast(dict[str, Any], raw_observation)
        raw_config = observation.get("config")
        if not isinstance(raw_config, dict):
            raise ValueError(f"{context}.config must be a JSON object")
        config = cast(dict[str, Any], raw_config)
        _validate_config(frame.space, config, f"{context}.config")
        value = observation.get("value")
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{context}.value must be a finite number")
        observations.append(
            OutcomeObservation(
                config=dict(config),
                value=float(value),
                source=_optional_source(observation.get("source"), f"{context}.source"),
            )
        )
    return metric, OutcomeDataset(
        observations=observations,
        source=_optional_source(payload.get("source"), f"{path}: source"),
    )


def _load_initial_datasets(paths: list[str], frame: Frame) -> dict[str, OutcomeDataset]:
    datasets: dict[str, OutcomeDataset] = {}
    for path in paths:
        metric, dataset = _read_initial_dataset(path, frame)
        if metric in datasets:
            raise ValueError(
                f"{path}: duplicate initial dataset for metric '{metric}'; "
                "combine its observations into one file"
            )
        datasets[metric] = dataset
    return datasets


def _create(args: argparse.Namespace) -> dict[str, Any]:
    seed = _resolve_seed(args.seed)
    tracked_metrics = _tracked_metrics_from_json(args.tracked_metrics)
    kernel = _kernel_policy_from_json(args.kernel)
    space = Space.from_spec(json.loads(args.space))
    objs = _objectives_from_map(json.loads(args.objectives))
    cons = [Constraint(**c) for c in json.loads(args.constraints or "[]")]
    ref = json.loads(args.reference_point) if args.reference_point else None
    frame = Frame(
        space,
        _shelf_from(
            objs,
            cons,
            args.acqf,
            ref,
            tracked_metrics=tracked_metrics,
            kernel=kernel,
        ),
    )
    initial_datasets = _load_initial_datasets(args.initial_datasets, frame)
    if initial_datasets:
        frame = Frame(
            frame.space,
            frame.config,
            initial_datasets=initial_datasets,
        )
    frame.config.sobol_seed = seed
    save(frame, args.state)
    # echo the canonical, normalized space back so the agent/human can verify it
    return {**_summary(frame), "space": frame.space.to_spec(), "sobol_seed": seed}


def _suggest(args: argparse.Namespace) -> list[dict[str, Any]]:
    # suggest is a pure read — all overrides apply to this call only.
    frame = load(args.state)
    if args.around is not None:
        spec = json.loads(args.around) if args.around else None
        suggestions = frame.suggest_around(
            radius=args.radius,
            spec=spec,
            q=args.q,
            shape=args.around_shape,
            acqf=args.acqf,
            beta=args.beta,
        )
    elif args.bounds:
        suggestions = frame.suggest(
            q=args.q,
            bounds=json.loads(args.bounds),
            acqf=args.acqf,
            beta=args.beta,
        )
    else:
        suggestions = frame.suggest(q=args.q, acqf=args.acqf, beta=args.beta)
    return [asdict(s) for s in suggestions]


def _submit(args: argparse.Namespace) -> dict[str, Any]:
    frame = load(args.state)
    config = json.loads(args.config)
    trial = frame.submit(config)
    save(frame, args.state)
    return asdict(trial)


def _observe(args: argparse.Namespace) -> dict[str, Any]:
    frame = load(args.state)
    trial = frame.observe(json.loads(args.config), json.loads(args.metrics))
    save(frame, args.state)
    return asdict(trial)


def _fail(args: argparse.Namespace) -> dict[str, Any]:
    frame = load(args.state)
    trial = frame.fail(json.loads(args.config), kind=args.kind)
    save(frame, args.state)
    return asdict(trial)


def _withdraw(args: argparse.Namespace) -> dict[str, Any]:
    frame = load(args.state)
    trial = frame.withdraw(args.trial_id)
    save(frame, args.state)
    return asdict(trial)


def _query_configs(args: argparse.Namespace, frame: Frame) -> list[dict[str, Any]]:
    if args.config is not None:
        raw_config = json.loads(args.config)
        if not isinstance(raw_config, dict):
            raise ValueError("--config must be a JSON object")
        config = cast(dict[str, Any], raw_config)
        _validate_config(frame.space, config, "--config")
        return [config]

    raw_configs = json.loads(args.configs)
    if not isinstance(raw_configs, list) or not raw_configs:
        raise ValueError(
            "--configs must be a non-empty JSON array of configuration objects; "
            "use --config for one configuration"
        )
    configs: list[dict[str, Any]] = []
    for index, raw_config in enumerate(raw_configs):
        if not isinstance(raw_config, dict):
            raise ValueError(f"--configs[{index}] must be a JSON object")
        config = cast(dict[str, Any], raw_config)
        _validate_config(frame.space, config, f"--configs[{index}]")
        configs.append(config)
    return configs


def _predict(args: argparse.Namespace) -> list[dict[str, Any]]:
    frame = load(args.state)
    configs = _query_configs(args, frame)
    metrics = json.loads(args.metrics) if args.metrics else None
    return [asdict(p) for p in frame.predict(configs, metrics=metrics)]


def _score(args: argparse.Namespace) -> list[dict[str, float]]:
    frame = load(args.state)
    configs = _query_configs(args, frame)
    acqfs = args.acqf.split(",") if args.acqf else None
    return frame.score(configs, acqfs)


def _incumbent(args: argparse.Namespace) -> dict[str, Any]:
    return asdict(load(args.state).incumbent(within_bounds=args.in_bounds))


def _pareto(args: argparse.Namespace) -> list[dict[str, Any]]:
    return [asdict(t) for t in load(args.state).pareto_front()]


def _trials(args: argparse.Namespace) -> list[dict[str, Any]]:
    # the full trial log (all statuses), for analysis / plotting / audit
    return [asdict(t) for t in load(args.state).trials]


def _diagnostics(args: argparse.Namespace) -> dict[str, Any]:
    frame = load(args.state)
    if args.num_sobol is not None:
        return frame.diagnostics(num_sobol_samples=args.num_sobol, outcome=args.outcome)
    return frame.diagnostics(outcome=args.outcome)


def _status(args: argparse.Namespace) -> dict[str, Any]:
    frame = load(args.state)
    selected = args.kernel or args.outcomes or args.trials
    if args.outcome and not (args.kernel or args.outcomes):
        raise ValueError("status --outcome requires --kernel or --outcomes")
    if not selected:
        return _summary(frame)
    result: dict[str, Any] = {}
    if args.kernel:
        result["kernel"] = frame.kernel_status(outcome=args.outcome)
    if args.outcomes:
        result["outcomes"] = frame.outcome_status(outcome=args.outcome)
    if args.trials:
        statuses = [trial.status for trial in frame.trials]
        result["trials"] = {
            "total": len(statuses),
            "observed": statuses.count("observed"),
            "submitted": statuses.count("submitted"),
            "failed": statuses.count("failed"),
            "withdrawn": statuses.count("withdrawn"),
        }
    return result


def _set_acqf(args: argparse.Namespace) -> dict[str, Any]:
    frame = load(args.state)
    params = {"beta": args.beta} if args.beta is not None else {}
    frame.set_acqf(args.acqf, **params)
    save(frame, args.state)
    return _summary(frame)


def _set_bounds(args: argparse.Namespace) -> dict[str, Any]:
    frame = load(args.state)
    frame.set_bounds(json.loads(args.bounds))
    save(frame, args.state)
    return _summary(frame)


def _set_kernel(args: argparse.Namespace) -> dict[str, Any]:
    frame = load(args.state)
    expression = json.loads(args.kernel)
    if expression is not None and not isinstance(expression, dict):
        raise ValueError("kernel must be a JSON object or null")
    result = frame.set_kernel(expression, outcome=args.outcome)
    result["saved"] = not args.dry_run
    if not args.dry_run:
        save(frame, args.state)
    return result


def _set_tracked_metrics(args: argparse.Namespace) -> dict[str, Any]:
    frame = load(args.state)
    before = list(frame.config.tracked_metrics)
    frame.set_tracked_metrics(_tracked_metrics_from_json(args.metrics))
    save(frame, args.state)
    return {
        "changed": before != frame.config.tracked_metrics,
        "tracked_metrics": list(frame.config.tracked_metrics),
    }


def _set_objectives(args: argparse.Namespace) -> dict[str, Any]:
    # same {metric: "minimize"|"maximize"} map as `create --objectives`
    frame = load(args.state)
    frame.set_objectives(_objectives_from_map(json.loads(args.objectives)))
    save(frame, args.state)
    return _summary(frame)


def _set_constraints(args: argparse.Namespace) -> dict[str, Any]:
    frame = load(args.state)
    frame.set_constraints([Constraint(**c) for c in json.loads(args.constraints)])
    save(frame, args.state)
    return _summary(frame)


def _set_reference_point(args: argparse.Namespace) -> dict[str, Any]:
    frame = load(args.state)
    frame.set_reference_point(json.loads(args.reference_point))
    save(frame, args.state)
    return _summary(frame)


def _summary(frame: Frame) -> dict[str, Any]:
    statuses = [t.status for t in frame.trials]
    cfg = frame.config
    return {
        "objective": cfg.objective,
        "minimize": cfg.minimize,
        "objectives": [
            {"metric": o.metric, "minimize": o.minimize} for o in cfg.objective_specs()
        ],
        "is_moo": cfg.is_moo,
        "acqf": cfg.acqf,
        "bounds": cfg.bounds,
        "constraints": [
            {"metric": c.metric, "lower": c.lower, "upper": c.upper}
            for c in cfg.constraints
        ],
        "tracked_metrics": list(cfg.tracked_metrics),
        "kernel": frame.kernel_status(),
        "reference_point": cfg.reference_point,
        "initial_datasets": {
            metric: len(dataset.observations)
            for metric, dataset in frame.initial_datasets.items()
        },
        "trials": len(statuses),
        "observed": statuses.count("observed"),
        "submitted": statuses.count("submitted"),
        "failed": statuses.count("failed"),
        "withdrawn": statuses.count("withdrawn"),
    }
