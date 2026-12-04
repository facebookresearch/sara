# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Frame — the live BO session the agent drives.

Holds State (model-only startup datasets + raw trial log in original units + the
current mutable config) plus an in-memory fitted-model cache. No policy: it
proposes candidates on demand (``suggest`` — a pure read), commits points
(``submit``), resolves them (``observe``/``fail``/``withdraw``), answers queries
(``predict``/``incumbent``/``pareto_front``), and exposes logged mutators
(``set_bounds``/``set_acqf``/``set_objectives``/``set_constraints``).

The agent contract is suggest → submit → observe: explore with ``suggest``
(records nothing), commit the exact point you'll evaluate with ``submit`` (it
enters ``X_pending``), then ``observe`` that same config.

The model cache keys each outcome on its own (X, Y, cat_dims, bounds), so an acqf
swap never refits and updating one outcome leaves the other child GPs reusable.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from botorch.models import ModelListGP
from botorch.models.model import Model
from lenz.acquisition_contract import acqf_after_mode_change, validate_acqf
from lenz.core.acquisition import (
    build_acqf,
    build_constrained_acqf,
    build_moo_acqf,
    constraint_callables,
    probability_of_feasibility,
)
from lenz.core.diagnostics import cv_r2, hyperparameters, sobol_sensitivity
from lenz.core.kernel import resolve_kernel, resolve_kernel_policy, ResolvedKernelPlan
from lenz.core.model import (
    condition_on_crashes,
    CRASH_CONSTRAINT_GAMMA,
    fit as fit_model,
)
from lenz.core.multi_objective import (
    infer_ref_point,
    maximization_objective_Y,
    pareto_mask,
)
from lenz.core.optimize import Ellipsoid, optimize
from lenz.core.predict import predict as predict_posterior
from lenz.space import Space
from lenz.types import (
    Config,
    Constraint,
    Event,
    FAILED,
    FAILURE_KIND_CRASH,
    FAILURE_KIND_OTHER,
    FAILURE_KINDS,
    KernelExpression,
    KernelPolicy,
    Metrics,
    Objective,
    OBSERVED,
    OutcomeDataset,
    OutcomeObservation,
    Prediction,
    Shelf,
    SUBMITTED,
    Suggestion,
    Trial,
    WITHDRAWN,
)
from torch import Tensor
from torch.quasirandom import SobolEngine

_MIN_FIT_POINTS = 2
_OMITTED: object = object()  # sentinel: a dim absent from an --around spec is pinned
_FEASIBILITY_SOBOL_POOL = 512


class Frame:
    """The live BO session the agent drives.

    Construct with a ``Space`` and an optional ``Shelf`` (objective name,
    direction, acqf, bounds overrides, constraints). Drive it with ``suggest`` /
    ``submit`` / ``observe`` / ``fail`` / ``withdraw`` / ``predict`` / ``incumbent`` /
    ``diagnostics`` and reshape it with the logged mutators (``set_acqf`` /
    ``set_bounds`` / ``set_objective`` / ``set_constraints``). State is the raw
    trial log plus the current config; derived artifacts (encoding, Y, fitted GP)
    are recomputed per fit.
    """

    def __init__(
        self,
        space: Space,
        config: Shelf | None = None,
        *,
        initial_datasets: dict[str, OutcomeDataset] | None = None,
    ) -> None:
        """Initialize a study from its space, policy shelf, and startup data.

        Args:
            space: Search space for candidate configurations.
            config: Mutable study policy and modeled outcomes.
            initial_datasets: Optional model-only evidence keyed by outcome.
        """
        self.space = space
        self._config: Shelf = config or Shelf()
        self._config.kernel = self._canonicalize_kernel_policy(self._config.kernel)
        self._trials: list[Trial] = []
        self._events: list[Event] = []
        self._cache: dict[object, Model] = {}
        self._fit_calls: int = 0
        self._initial_datasets = self._copy_initial_datasets(initial_datasets or {})
        self._validate_initial_datasets()
        self._validate_declared_model_state()

    @property
    def trials(self) -> list[Trial]:
        """The raw trial log (the source of truth), in creation order."""
        return self._trials

    @property
    def events(self) -> list[Event]:
        """The logged config mutations — the agent's loop-editing trajectory."""
        return self._events

    @property
    def config(self) -> Shelf:
        """The current (mutable) config: objective, direction, acqf, bounds,
        constraints."""
        return self._config

    @property
    def initial_datasets(self) -> dict[str, OutcomeDataset]:
        """Model-only startup observations, keyed by outcome metric."""
        return self._initial_datasets

    def _copy_initial_datasets(
        self, datasets: dict[str, OutcomeDataset]
    ) -> dict[str, OutcomeDataset]:
        return {
            metric: OutcomeDataset(
                observations=[
                    OutcomeObservation(
                        config=dict(observation.config),
                        value=observation.value,
                        source=observation.source,
                    )
                    for observation in dataset.observations
                ],
                source=dataset.source,
            )
            for metric, dataset in datasets.items()
        }

    def _validate_initial_datasets(self) -> None:
        declared = set(self._modeled_outcome_names())
        for metric, dataset in self._initial_datasets.items():
            if metric not in declared:
                raise ValueError(
                    f"initial dataset metric '{metric}' is not a declared objective "
                    f"constraint, or tracked metric; declared outcomes: "
                    f"{sorted(declared)}"
                )
            if not dataset.observations:
                raise ValueError(f"initial dataset '{metric}' has no observations")
            if dataset.source is not None and not isinstance(dataset.source, str):
                raise ValueError(f"initial dataset '{metric}' source must be a string")
            for i, observation in enumerate(dataset.observations):
                value = observation.value
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError(
                        f"initial dataset '{metric}' observation {i} value must be "
                        f"a finite number; got {value!r}"
                    )
                if observation.source is not None and not isinstance(
                    observation.source, str
                ):
                    raise ValueError(
                        f"initial dataset '{metric}' observation {i} source must be "
                        "a string"
                    )
                try:
                    self._validate_config(observation.config)
                except ValueError as error:
                    raise ValueError(
                        f"initial dataset '{metric}' observation {i}: {error}"
                    ) from error

    def _validate_config(self, config: Config) -> None:
        """Validate against the original domain, not a narrowed search box."""
        if not isinstance(config, Mapping) or set(config) != set(self.space.names):
            raise ValueError(
                f"config must contain exactly {sorted(self.space.names)}. "
                "Pass the suggestion's config field, not the whole suggestion."
            )
        for name, value in config.items():
            if not self.space.is_choice(name) and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise ValueError(f"config value for '{name}' must be a number")
        try:
            encoded = self.space.encode(config)
        except (AssertionError, OverflowError, TypeError, ValueError) as error:
            raise ValueError(f"invalid config: {error}") from error
        if not bool(torch.isfinite(encoded).all()):
            raise ValueError("config values must be finite")
        bounds = self.space.model_bounds()
        if bool(((encoded < bounds[0]) | (encoded > bounds[1])).any()):
            raise ValueError("config is outside the search space")
        for dim, allowed in self.space.discrete_levels().items():
            if not any(
                math.isclose(float(encoded[dim]), level, abs_tol=1e-9)
                for level in allowed
            ):
                raise ValueError(
                    f"config value for '{self.space.names[dim]}' is off-grid"
                )

    # --- ingestion -----------------------------------------------------------

    def submit(self, config: Config) -> Trial:
        """Commit an in-flight point to the frame.

        The point enters ``X_pending`` so later ``suggest`` calls stay diverse. It
        remains ``SUBMITTED`` with no metrics until ``observe`` or ``fail``
        resolves the exact config, or ``withdraw`` resolves its trial ID.

        The agent contract: submit the *exact* config you will evaluate, then
        ``observe`` or ``fail`` that same config, or ``withdraw`` its trial ID if
        it will not be evaluated.
        """
        self._validate_config(config)
        trial = Trial(
            trial_id=self._next_id(),
            config=dict(config),
            status=SUBMITTED,
            metrics={},
        )
        self._trials.append(trial)
        return trial

    def observe(
        self,
        config: Config,
        metrics: Metrics,
    ) -> Trial:
        """Resolve a submitted point with its outcome.

        Finds the ``SUBMITTED`` trial whose config matches ``config`` exactly and
        flips it to ``OBSERVED``. Raises (with an agent-readable message) if no
        submitted point matches: in lenz a point must be ``submit``-ted — the
        exact config you evaluate — before it is observed. ``metrics`` is metric
        name → value in original units.
        """
        self._require_declared_metrics(metrics)
        target = self._require_submitted(config, "observe")
        target.metrics = dict(metrics)
        target.status = OBSERVED
        return target

    def fail(
        self,
        config: Config,
        *,
        kind: str = FAILURE_KIND_OTHER,
    ) -> Trial:
        """Resolve an exact submitted config as ``FAILED`` with no metrics."""
        if kind not in FAILURE_KINDS:
            raise ValueError(
                f"failure kind must be one of {list(FAILURE_KINDS)}; got {kind!r}"
            )
        target = self._require_submitted(config, "fail")
        target.status = FAILED
        target.metrics = {}
        target.failure_kind = kind
        return target

    def withdraw(self, trial_id: str) -> Trial:
        """Resolve an unevaluated submitted trial as ``WITHDRAWN``.

        Withdrawal is keyed by trial ID because multiple submitted trials may
        have the same configuration. The retained trial remains auditable but no
        longer contributes to ``X_pending``.
        """
        target = next(
            (trial for trial in self._trials if trial.trial_id == trial_id), None
        )
        if target is None:
            outstanding = [trial.trial_id for trial in self._submitted_trials()]
            raise ValueError(
                f"withdraw: trial_id {trial_id!r} was not found. "
                f"Outstanding submitted trial IDs: {outstanding}."
            )
        if target.status != SUBMITTED:
            raise ValueError(
                f"withdraw: trial_id {trial_id!r} has status {target.status!r}; "
                "only submitted trials can be withdrawn."
            )
        target.status = WITHDRAWN
        target.metrics = {}
        return target

    def _require_declared_metrics(self, metrics: Metrics) -> None:
        """Reject a metrics dict missing a declared objective or constraint metric.

        Without this, an agent that renames or transforms the reported key (e.g.
        observing ``log_y`` when the objective is ``y``) records an OBSERVED
        trial with no usable outcome, which is then silently dropped downstream.
        """
        declared = [o.metric for o in self._config.objective_specs()]
        declared += [c.metric for c in self._config.constraints]
        missing = [m for m in declared if m not in metrics]
        if missing:
            raise ValueError(
                f"metrics missing declared outcome(s) {missing}; got "
                f"{sorted(metrics)}. Report each metric under the exact key from "
                "create — do not rename, rescale, or transform the objective or "
                "constraint keys."
            )

    # --- candidate production ------------------------------------------------

    def _resolve_suggest_acquisition(
        self, acqf: str | None, beta: float | None
    ) -> tuple[str, float]:
        if acqf is None:
            if beta is not None:
                raise ValueError("--beta requires --acqf ucb")
            return (
                self._config.acqf,
                self._config.acqf_params.get("beta", 2.0),
            )

        name = acqf.lower()
        validate_acqf(
            name,
            is_moo=self._config.is_moo,
            has_constraints=bool(self._config.constraints),
        )
        if beta is not None and name != "ucb":
            raise ValueError("--beta requires --acqf ucb")
        effective_beta = 2.0 if beta is None else beta
        if name == "ucb" and (
            not math.isfinite(effective_beta) or effective_beta < 0.0
        ):
            raise ValueError(
                f"--beta must be finite and non-negative, got {effective_beta}"
            )
        return name, effective_beta

    def suggest(
        self,
        q: int = 1,
        *,
        bounds: dict[str, list[float]] | None = None,
        acqf: str | None = None,
        beta: float | None = None,
        num_restarts: int | None = None,
        raw_samples: int | None = None,
        sequential: bool | None = None,
        _fixed_levels: dict[int, list[float]] | None = None,
        _ellipsoid: Ellipsoid | None = None,
    ) -> list[Suggestion]:
        """Produce ``q`` candidate configs from the current model and config.

        A pure read: it fits (or reuses the cached) GP on the observed trials,
        feeds submitted (in-flight) points as ``X_pending``, builds the configured
        acquisition function (the constrained two-phase scheme when constraints are
        set), optimizes it, and returns candidates — **recording nothing**. The
        agent explores with ``suggest`` and only commits via ``submit``.

        ``bounds`` is an ephemeral per-call search-box override (a subset of the
        original domain, merged on top of any persistent ``set_bounds``); it does
        not mutate the config, so suggest stays a pure read. ``acqf`` and ``beta``
        likewise override acquisition policy for this call only. ``num_restarts`` /
        ``raw_samples`` / ``sequential`` override the optimizer (unset ⇒ Ax defaults).
        """
        if bounds is not None:
            self._validate_bounds(bounds)
        acqf_name, effective_beta = self._resolve_suggest_acquisition(acqf, beta)
        # Sobol points instead of optimizing a model, in two cases: the agent
        # explicitly selected the "sobol" acqf (deliberate exploration after a task
        # change), or warm-up — there aren't enough fittable observations yet
        # (uniform across all modes).
        warming_up = self._fittable_count() < self._effective_n_init()
        finding_feasibility = bool(
            self._config.constraints and not self._feasible_trials()
        )
        if acqf_name == "sobol" or warming_up or finding_feasibility:
            if self._constraint_models_ready():
                return self._feasibility_weighted_sobol_suggestions(
                    q, bounds, _fixed_levels
                )
            return self._sobol_suggestions(q, bounds, _fixed_levels)
        # The GP normalizes on the fixed original domain; bounds overrides only
        # restrict where the acquisition is optimized (the search box). So a
        # set_bounds never refits — the model depends on (X, Y, model_cfg) only.
        # The MOO and constrained branches load their own multi-output data and
        # run their own min-fit checks.
        x_pending = self._pending_x()
        # The acqf optimizer's search box (persistent set_bounds + any per-call
        # override / fixed levels), computed up front so qmes draws its candidate
        # set over the same box the acqf is optimized on.
        opt_bounds, levels = self._optimizer_inputs(bounds, _fixed_levels)
        if self._config.is_moo:
            acquisition = self._moo_acqf(acqf_name, x_pending)
        elif self._config.constraints:
            acquisition = self._constrained_acqf(acqf_name, x_pending)
        else:
            X_baseline, Y_baseline = self._observed_xy()
            if X_baseline.shape[0] < _MIN_FIT_POINTS:
                raise ValueError(
                    f"need >= {_MIN_FIT_POINTS} observed trials to fit; "
                    f"have {X_baseline.shape[0]} (submit and observe more points "
                    "or use a Policy)"
                )
            model = self._fit_outcomes_cached(
                [self._primary_objective().metric], self._fit_bounds()
            )
            acquisition = build_acqf(
                model,
                acqf_name,
                X_baseline=X_baseline,
                y_train=Y_baseline,
                beta=effective_beta,
                maximize=not self._config.minimize,
                x_pending=x_pending,
                q=q,
                bounds=opt_bounds,
            )
        # Unset overrides inherit optimize()'s Ax defaults (incl. sequential
        # fantasy batching for q>1).
        overrides: dict[str, object] = {}
        if num_restarts is not None:
            overrides["num_restarts"] = num_restarts
        if raw_samples is not None:
            overrides["raw_samples"] = raw_samples
        if sequential is not None:
            overrides["sequential"] = sequential
        candidates, values = optimize(
            acquisition,
            opt_bounds,
            discrete_levels=levels,
            cat_dims=self.space.cat_dims,
            q=q,
            ellipsoid=_ellipsoid,
            **overrides,
        )
        return [
            Suggestion(
                config=self.space.decode(row),
                acquisition_values={acqf_name: float(values.max())},
                acqf=acqf_name,
            )
            for row in candidates
        ]

    def suggest_around(
        self,
        radius: float = 0.1,
        q: int = 1,
        *,
        spec: dict[str, object] | None = None,
        shape: str = "box",
        acqf: str | None = None,
        beta: float | None = None,
        num_restarts: int | None = None,
        raw_samples: int | None = None,
        sequential: bool | None = None,
    ) -> list[Suggestion]:
        """Suggest in a neighborhood of the incumbent — local refinement.

        Scalar mode (``spec=None``): every range dim gets a box of half-width
        ``radius`` × (modeled domain width) around the incumbent — log-scale dims
        use log width — and every choice is pinned at the incumbent. ``radius`` is a
        fraction in (0, 1].

        Per-dim mode (``spec`` = ``{name: directive}``):
        - a number (or ``{"radius": r}``) → that radius for a range dim;
        - ``{"fix": v}`` → pin the dim at ``v`` (any value, not just the incumbent);
        - a list → restrict a choice to those values;
        - any omitted dim → pinned at the incumbent.

        A pure read that leaves the persistent config untouched. Pinning a dim
        (continuous included) is expressed as a single-level grid, so it needs no
        special optimizer path. Shrink radii across calls to tighten in.

        ``shape`` (default ``"box"``) sets the region geometry: ``"ellipsoid"``
        constrains the free continuous dims to an axis-aligned ellipsoid (semi-axes
        = the box half-widths) via a nonlinear constraint on the acqf optimizer —
        rounder, no box-corner bias. Discrete/pinned dims are unaffected; a region
        with no free continuous dims falls back to the box.
        """
        if shape not in ("box", "ellipsoid"):
            raise ValueError(
                f"--around-shape must be 'box' or 'ellipsoid', got {shape!r}"
            )
        base = self.incumbent().config
        bounds_over: dict[str, list[float]] = {}
        fixed_levels: dict[int, list[float]] = {}
        radius_by_name: dict[str, float] = {}
        for name in self.space.names:
            i = self.space.index(name)
            directive = radius if spec is None else spec.get(name, _OMITTED)
            if spec is None and self.space.is_choice(name):
                directive = _OMITTED  # scalar mode pins choices at the incumbent
            if directive is _OMITTED:
                fixed_levels[i] = [self.space.encode_scalar(name, base[name])]
            elif isinstance(directive, dict) and "fix" in directive:
                fixed_levels[i] = [self.space.encode_scalar(name, directive["fix"])]
            elif isinstance(directive, dict) and "radius" in directive:
                bounds_over[name] = self._radius_box(
                    name, base[name], directive["radius"]
                )
                radius_by_name[name] = float(directive["radius"])
            elif isinstance(directive, list):
                if not self.space.is_choice(name):
                    raise ValueError(
                        f"--around '{name}': a list restricts a choice, but '{name}' "
                        f"is a range — use a number (radius) or {{'fix': v}}"
                    )
                fixed_levels[i] = [self.space.encode_scalar(name, v) for v in directive]
            elif isinstance(directive, bool) or not isinstance(directive, (int, float)):
                raise ValueError(
                    f"--around '{name}': bad directive {directive!r}; use a number "
                    f"(radius), {{'fix': v}}, or a list of choice values"
                )
            elif self.space.is_choice(name):
                raise ValueError(
                    f"--around '{name}': a radius applies to a range dim; '{name}' is "
                    f"a choice — pass a list of values or {{'fix': v}}"
                )
            else:
                bounds_over[name] = self._radius_box(name, base[name], directive)
                radius_by_name[name] = float(directive)
        ellipsoid = (
            self._build_ellipsoid(base, radius_by_name)
            if shape == "ellipsoid"
            else None
        )
        return self.suggest(
            q=q,
            bounds=bounds_over or None,
            acqf=acqf,
            beta=beta,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            sequential=sequential,
            _fixed_levels=fixed_levels or None,
            _ellipsoid=ellipsoid,
        )

    def _build_ellipsoid(
        self, base: Config, radius_by_name: dict[str, float]
    ) -> Ellipsoid | None:
        """An axis-aligned ellipsoid (model units) over the free continuous dims
        that received a radius. Per-dim semi-axis = radius fraction x model-domain
        width (matching ``box_around``); the center is the incumbent encoding. Dims
        on a discrete grid (stepped ranges) keep grid semantics and are excluded, so
        an --around over only pinned/discrete dims yields no ellipsoid (box path)."""
        grid = set(self.space.discrete_levels())
        model_bounds = self.space.model_bounds()
        center = self.space.encode(base)
        dims: list[int] = []
        radii: list[float] = []
        for name, frac in radius_by_name.items():
            i = self.space.index(name)
            if i in grid:
                continue
            width = float(model_bounds[1, i] - model_bounds[0, i])
            dims.append(i)
            radii.append(frac * width)
        if not dims:
            return None
        return Ellipsoid(
            dims=dims, center=center, radius=torch.tensor(radii, dtype=torch.double)
        )

    def _radius_box(self, name: str, center: float, radius: object) -> list[float]:
        r = float(radius)
        if not 0.0 < r <= 1.0:
            raise ValueError(f"--around '{name}': radius must be in (0, 1], got {r}")
        return self.space.box_around(name, center, r)

    def predict(
        self, configs: list[Config], metrics: list[str] | None = None
    ) -> list[Prediction]:
        """Posterior mean and variance (original units) at each config, for every
        fit-ready modeled outcome, or for the explicitly requested ``metrics``.

        When every constraint outcome is fit-ready, each ``Prediction`` also carries
        ``prob_feasible`` — P(all constraints hold) at that config, in ``[0, 1]`` —
        from the same feasibility definition ``suggest`` optimizes."""
        all_names = self._modeled_outcome_names()
        if metrics is None:
            names = [
                name
                for name in all_names
                if self._outcome_xy(name)[0].shape[0] >= _MIN_FIT_POINTS
            ]
            if not names:
                self._require_fittable_outcomes(all_names, "predict")
        else:
            if not metrics:
                raise ValueError("predict metrics must not be empty")
            if len(set(metrics)) != len(metrics):
                raise ValueError("predict metrics must be unique")
            unknown = [name for name in metrics if name not in all_names]
            if unknown:
                raise ValueError(
                    f"predict metrics are not modeled: {unknown}; modeled outcomes: "
                    f"{all_names}"
                )
            names = list(metrics)
            self._require_fittable_outcomes(names, "predict")
        fit_names = list(names)
        constraints_ready = self._constraint_models_ready()
        if constraints_ready:
            for constraint in self._config.constraints:
                if constraint.metric not in fit_names:
                    fit_names.append(constraint.metric)
        model = self._fit_outcomes_cached(fit_names, self._fit_bounds())
        query = self.space.encode_batch(configs)
        mean, variance = predict_posterior(model, query)
        # invariant: one posterior column per modeled outcome (objectives +
        # constraint metrics). Turns any future drift into a loud failure.
        assert mean.shape[-1] == len(fit_names), (
            f"posterior has {mean.shape[-1]} outputs but {len(fit_names)} outcome names"
        )
        index_of = {name: i for i, name in enumerate(fit_names)}
        pof = (
            self._prob_feasible(model, query, fit_names) if constraints_ready else None
        )
        return [
            Prediction(
                mean={name: float(mean[i, index_of[name]]) for name in names},
                variance={name: float(variance[i, index_of[name]]) for name in names},
                prob_feasible=(float(pof[i]) if pof is not None else None),
            )
            for i in range(len(configs))
        ]

    def _prob_feasible(
        self, model: Model, query: Tensor, outcome_names: list[str]
    ) -> Tensor:
        """P(all constraints hold) at each row of ``query`` — the constraint
        callables (feasible when < 0) evaluated through the shared PoF acqf."""
        index_of = {name: i for i, name in enumerate(outcome_names)}
        calls = constraint_callables(self._config.constraints, index_of)
        return probability_of_feasibility(model, calls, query)

    def score(
        self, configs: list[Config], acqfs: list[str] | None = None
    ) -> list[dict[str, float]]:
        """Acquisition value of each config under one or more acqfs.

        Where ``suggest`` *optimizes* the acquisition to propose a point and
        ``predict`` gives the posterior, ``score`` evaluates the acquisition
        *utility* at candidate configs you supply — to rank your own candidates.
        ``acqfs`` defaults to the current acqf; returns one dict per config,
        keyed by acqf name.

        Single-objective only. With constraints, it returns the single constrained
        acquisition ``suggest`` optimizes (the point-utility menu ``ucb``/``qpi`` has
        no constrained form) — keyed by the acqf actually built: the constrained EI
        once a feasible point exists, ``prob_feasibility`` before then. MOO is
        refused (the hypervolume acqfs are set-based, not point utilities).
        """
        if self._config.is_moo:
            raise ValueError(
                "score is single-objective (v1); the multi-objective (hypervolume) "
                "acquisitions are set-based, not point utilities — use suggest / "
                "pareto instead"
            )
        names = acqfs or [self._config.acqf]
        if "sobol" in names:
            raise ValueError(
                "sobol has no acquisition value to score — it is a space-filling "
                "sampler, not a utility; pass a real acqf (e.g. --acqf logei,ucb,qpi)"
            )
        if self._config.constraints:
            return self._score_constrained(configs, names)
        X_baseline, Y_baseline = self._observed_xy()
        if X_baseline.shape[0] < _MIN_FIT_POINTS:
            raise ValueError("need observed trials before score")
        model = self._fit_outcomes_cached(
            [self._primary_objective().metric], self._fit_bounds()
        )
        query = self.space.encode_batch(configs).unsqueeze(1)  # (n, q=1, d)
        cols: dict[str, list[float]] = {}
        for name in names:
            acqf = build_acqf(
                model,
                name,
                X_baseline=X_baseline,
                y_train=Y_baseline,
                beta=self._config.acqf_params.get("beta", 2.0),
                maximize=not self._config.minimize,
                bounds=self._fit_bounds(),
            )
            with torch.no_grad():
                values = acqf(query)
            cols[name] = [float(v) for v in values]
        return [{name: cols[name][i] for name in names} for i in range(len(configs))]

    def _score_constrained(
        self, configs: list[Config], names: list[str]
    ) -> list[dict[str, float]]:
        """Score the constrained acqf ``suggest`` optimizes at each config.

        One column only: the constrained problem has a single acqf (the point
        utilities ``ucb``/``qpi`` have no constrained form), so an explicit ``acqfs``
        must be exactly the configured one. The value is the raw (log/model-frame)
        acqf output; the key names what was actually built — the constrained EI once
        a feasible point exists, ``prob_feasibility`` before then. The value tracks
        ``suggest``'s Monte-Carlo acqf, so it carries MC noise; for a stable,
        deterministic feasibility number use ``predict``'s ``prob_feasible``.
        """
        if names != [self._config.acqf]:
            raise ValueError(
                "with constraints, score evaluates only the configured constrained "
                f"acqf ({self._config.acqf!r}); the ucb/qpi point utilities have no "
                f"constrained form — drop --acqf or pass exactly {self._config.acqf!r} "
                "(and use suggest to propose points)."
            )
        # No X_pending: score reports per-config marginal value under persisted policy.
        acqf = self._constrained_acqf(self._config.acqf, None)
        feasible = len(self._feasible_trials()) > 0
        query = self.space.encode_batch(configs).unsqueeze(1)  # (n, q=1, d)
        with torch.no_grad():
            values = acqf(query)
        key = self._config.acqf if feasible else "prob_feasibility"
        return [{key: float(values[i])} for i in range(len(configs))]

    def diagnostics(
        self,
        num_sobol_samples: int = 1024,
        *,
        outcome: str | None = None,
    ) -> dict[str, object]:
        """A model report for the agent: fit quality and per-parameter structure.

        Fits the objective GP on the observed data and returns:
        - ``cv_r2`` — leave-one-out cross-validation R² (fit quality; ≤ 1).
        - ``noise`` / ``outputscale`` — GP hyperparameters.
        - ``lengthscales`` — per-parameter lengthscale (smaller ⇒ faster-varying).
        - ``sensitivity`` — per-parameter first-order Sobol index, signed by the
          direction of effect (which knobs matter, and which way).
        """
        metric = outcome or self._primary_objective().metric
        if metric not in self._modeled_outcome_names():
            raise ValueError(
                f"diagnostics outcome '{metric}' is not modeled; modeled outcomes: "
                f"{self._modeled_outcome_names()}"
            )
        X, Y = self._outcome_xy(metric)
        if X.shape[0] < _MIN_FIT_POINTS:
            raise ValueError("need observed trials before diagnostics")
        model = self._fit_outcomes_cached([metric], self._fit_bounds())
        base_model = self._fit_outcomes_cached(
            [metric], self._fit_bounds(), condition_crashes=False
        )
        names = self.space.names
        hp = hyperparameters(base_model)
        raw_ls = hp.get("lengthscales")
        lengthscales = (
            {names[i]: raw_ls[i] for i in range(min(len(raw_ls), len(names)))}
            if isinstance(raw_ls, list)
            else None
        )
        sens = sobol_sensitivity(
            model, self._fit_bounds(), num_samples=num_sobol_samples
        )
        raw_components = hp.get("kernel_components")
        kernel_components = None
        if isinstance(raw_components, list):
            kernel_components = []
            for raw_component in raw_components:
                if not isinstance(raw_component, dict):
                    continue
                component = dict(raw_component)
                active_dims = component.pop("active_dims", [])
                component["dimensions"] = [names[int(index)] for index in active_dims]
                kernel_components.append(component)
        return {
            "objective": self._primary_objective().metric,
            "outcome": metric,
            "n_observed": int(X.shape[0]),
            "cv_r2": cv_r2(base_model),
            "noise": hp.get("noise"),
            "outputscale": hp.get("outputscale"),
            "lengthscales": lengthscales,
            "kernel_components": kernel_components,
            "sensitivity": {names[i]: sens[i] for i in range(len(names))},
        }

    def incumbent(self, within_bounds: bool = False) -> Trial:
        """The best observed trial for the current direction. With constraints,
        the best *feasible* trial (raises if none is feasible yet).

        ``within_bounds=True`` restricts the candidates to trials lying inside the
        current active search box (the ``set_bounds`` overrides) — the answer to
        "what is the best I've found *in the region I'm searching now*?" after the
        agent has narrowed the box. With no override set it equals the all-time
        incumbent. A pure log lookup; no refit.

        Undefined for multi-objective studies — there is no single best point;
        call ``pareto_front`` instead.
        """
        if self._config.is_moo:
            raise ValueError(
                "no single incumbent in multi-objective mode; use pareto_front()"
            )
        observed = self._observed_trials()
        if not observed:
            raise ValueError("no observed trials")
        # with constraints, the incumbent is the best FEASIBLE observation
        candidates = self._feasible_trials() if self._config.constraints else observed
        if within_bounds:
            candidates = [t for t in candidates if self._in_active_bounds(t)]
        if not candidates:
            if within_bounds:
                raise ValueError(
                    "no observed trials within the active bounds "
                    f"{self._config.bounds}; widen the box or drop --in-bounds for "
                    "the all-time incumbent"
                )
            raise ValueError("no feasible observed trials")
        name = self._primary_objective().metric
        key = min if self._primary_objective().minimize else max
        return key(candidates, key=lambda t: t.metrics[name])

    def _in_active_bounds(self, trial: Trial) -> bool:
        """Whether a trial's config lies inside the current ``set_bounds`` box
        (every overridden dim within [lo, hi]); unbounded dims don't constrain."""
        for name, (lo, hi) in self._config.bounds.items():
            value = trial.config.get(name)
            if value is None or not (lo <= float(value) <= hi):
                return False
        return True

    def pareto_front(self) -> list[Trial]:
        """The non-dominated observed trials (the Pareto front).

        With constraints, only feasible trials are considered. In single-objective
        mode this is just the incumbent (a one-element list, or empty if none).
        Order follows the trial log.
        """
        rows = self._multi_rows()
        if self._config.constraints:
            rows = [t for t in rows if self._is_feasible(t)]
        if not rows:
            return []
        indices, signs = self._objective_indices_signs()
        Y = self._rows_to_Y(rows)
        obj_Y = maximization_objective_Y(Y, indices, signs)
        mask = pareto_mask(obj_Y)
        return [t for t, keep in zip(rows, mask.tolist()) if keep]

    # --- logged mutators -----------------------------------------------------

    def set_bounds(self, overrides: dict[str, list[float]]) -> None:
        """Restrict the acquisition search box. Each override must be a subset of
        the original domain — widening the domain is a human/out-of-loop action,
        not something the loop does."""
        self._validate_bounds(overrides)
        self._config.bounds = {**self._config.bounds, **overrides}
        self._log("set_bounds", {"overrides": overrides})

    def set_acqf(self, name: str, **params: float) -> None:
        """Swap the acquisition function (e.g. ``set_acqf("ucb", beta=0.5)``).
        Takes effect next ``suggest``; reuses the cached model (no refit)."""
        name = name.lower()
        validate_acqf(
            name,
            is_moo=self._config.is_moo,
            has_constraints=bool(self._config.constraints),
        )
        self._config.acqf = name
        self._config.acqf_params = dict(params)
        self._log("set_acqf", {"acqf": name, "params": params})

    def _adapt_acqf_to_objective_mode(self, previous_is_moo: bool) -> bool:
        """Select the new mode's default when the old acquisition is invalid."""

        updated = acqf_after_mode_change(
            self._config.acqf,
            previous_is_moo=previous_is_moo,
            is_moo=self._config.is_moo,
        )
        if updated == self._config.acqf:
            return False
        self._config.acqf = updated
        self._config.acqf_params = {}
        return True

    def set_objective(self, name: str, minimize: bool = False) -> None:
        """Set a single objective and direction, replacing any prior objective(s)
        — this flips a multi-objective frame back to single-objective. Cheap; the
        metric must be present on observed trials at fit time."""
        if self._config.reference_point is not None:
            raise ValueError(
                "cannot switch to a single objective while reference_point is set; "
                "clear it with set_reference_point(None) first"
            )
        previous = self._config.objectives
        previous_acqf = self._config.acqf
        previous_params = self._config.acqf_params
        previous_is_moo = self._config.is_moo
        self._config.objectives = [Objective(name, minimize)]
        try:
            acqf_changed = self._adapt_acqf_to_objective_mode(previous_is_moo)
            self._validate_declared_model_state()
        except ValueError:
            self._config.objectives = previous
            self._config.acqf = previous_acqf
            self._config.acqf_params = previous_params
            raise
        detail: dict[str, object] = {"objective": name, "minimize": minimize}
        if acqf_changed:
            detail["previous_acqf"] = previous_acqf
            detail["acqf"] = self._config.acqf
        self._log("set_objective", detail)

    def set_objectives(self, objectives: list[Objective]) -> None:
        """Set the objective(s). Two or more switches the frame to multi-objective
        BO (hypervolume improvement); exactly one is single-objective.

        This is the 'shelf' move behind constraint→objective promotion: pass a
        list that includes a metric currently used as a constraint and it becomes
        an objective (modeled once; keep a band ``Constraint`` on it if desired).
        """
        if not objectives:
            raise ValueError("set_objectives needs at least one objective")
        if self._config.reference_point is not None:
            expected = {o.metric for o in objectives}
            if len(objectives) < 2 or set(self._config.reference_point) != expected:
                raise ValueError(
                    "new objectives are incompatible with the configured "
                    "reference_point; clear it with set_reference_point(None) first"
                )
        previous = self._config.objectives
        previous_acqf = self._config.acqf
        previous_params = self._config.acqf_params
        previous_is_moo = self._config.is_moo
        self._config.objectives = list(objectives)
        try:
            acqf_changed = self._adapt_acqf_to_objective_mode(previous_is_moo)
            self._validate_declared_model_state()
        except ValueError:
            self._config.objectives = previous
            self._config.acqf = previous_acqf
            self._config.acqf_params = previous_params
            raise
        detail: dict[str, object] = {
            "objectives": [(o.metric, o.minimize) for o in objectives]
        }
        if acqf_changed:
            detail["previous_acqf"] = previous_acqf
            detail["acqf"] = self._config.acqf
        self._log(
            "set_objectives",
            detail,
        )

    def set_reference_point(self, reference_point: dict[str, float] | None) -> None:
        """Set a fixed MOO reference point in original metric units.

        ``None`` restores inference from the observed feasible Pareto front.
        """
        if reference_point is not None and not isinstance(reference_point, dict):
            raise ValueError(
                "reference_point must be a JSON object keyed by objective metric, "
                "or null to restore inference"
            )
        previous = self._config.reference_point
        self._config.reference_point = (
            dict(reference_point) if reference_point is not None else None
        )
        try:
            self._config.validate_reference_point()
        except ValueError:
            self._config.reference_point = previous
            raise
        self._log("set_reference_point", {"reference_point": reference_point})

    def set_constraints(self, constraints: list[Constraint]) -> None:
        """Set outcome constraints. With constraints, suggest runs the two-phase
        scheme (probability-of-feasibility until feasible, then constrained EI)."""
        previous = self._config.constraints
        self._config.constraints = list(constraints)
        try:
            self._validate_declared_model_state()
        except ValueError:
            self._config.constraints = previous
            raise
        self._log(
            "set_constraints",
            {"constraints": [(c.metric, c.lower, c.upper) for c in constraints]},
        )

    def set_tracked_metrics(self, metrics: list[str]) -> None:
        """Set prediction-only metrics without changing optimization behavior.

        Previously recorded trial values remain in the source-of-truth log, so a
        newly tracked metric can be modeled retroactively.
        """
        if any(not isinstance(metric, str) or not metric for metric in metrics):
            raise ValueError("tracked metric names must be non-empty strings")
        if len(set(metrics)) != len(metrics):
            raise ValueError("tracked metric names must be unique")
        if metrics == self._config.tracked_metrics:
            return
        previous = self._config.tracked_metrics
        self._config.tracked_metrics = list(metrics)
        try:
            self._validate_declared_model_state()
        except ValueError:
            self._config.tracked_metrics = previous
            raise
        self._log("set_tracked_metrics", {"tracked_metrics": list(metrics)})

    def set_kernel(
        self,
        expression: KernelExpression | None,
        *,
        outcome: str | None = None,
    ) -> dict[str, object]:
        """Set the default kernel or one outcome override.

        Passing ``None`` restores BoTorch defaults for the study default, or
        removes the named outcome override so it inherits that default.
        """
        if outcome is not None and outcome not in self._modeled_outcome_names():
            raise ValueError(
                f"kernel outcome '{outcome}' is not modeled; modeled outcomes: "
                f"{self._modeled_outcome_names()}"
            )
        canonical = (
            resolve_kernel(expression=expression, space=self.space).expression
            if expression is not None
            else None
        )
        policy = self._config.kernel or KernelPolicy()
        default = policy.default
        by_outcome = dict(policy.by_outcome)
        if outcome is None:
            default = canonical
        elif canonical is None:
            by_outcome.pop(outcome, None)
        else:
            by_outcome[outcome] = canonical
        updated = (
            KernelPolicy(default=default, by_outcome=by_outcome)
            if default is not None or by_outcome
            else None
        )
        if updated == self._config.kernel:
            return {"changed": False, **self.kernel_status(outcome=outcome)}
        self._config.kernel = updated
        self._log(
            "set_kernel",
            {"outcome": outcome, "kernel": canonical},
        )
        return {"changed": True, **self.kernel_status(outcome=outcome)}

    def kernel_status(self, outcome: str | None = None) -> dict[str, object]:
        """Canonical configured kernel policy without fitting any model."""
        policy = self._config.kernel
        if outcome is not None:
            if outcome not in self._modeled_outcome_names():
                raise ValueError(
                    f"kernel outcome '{outcome}' is not modeled; modeled outcomes: "
                    f"{self._modeled_outcome_names()}"
                )
            override = policy.by_outcome.get(outcome) if policy is not None else None
            expression = (
                override
                if override is not None
                else (policy.default if policy is not None else None)
            )
            source = (
                "override"
                if override is not None
                else ("default" if expression is not None else "botorch_default")
            )
            return {"outcome": outcome, "source": source, "kernel": expression}
        return {
            "default": policy.default if policy is not None else None,
            "by_outcome": dict(policy.by_outcome) if policy is not None else {},
            "resolved": {
                name: self.kernel_status(outcome=name)
                for name in self._modeled_outcome_names()
            },
        }

    def outcome_status(self, outcome: str | None = None) -> dict[str, object]:
        """Roles, evidence counts, and fit readiness for modeled outcomes."""
        names = self._modeled_outcome_names()
        if outcome is not None:
            if outcome not in names:
                raise ValueError(
                    f"outcome '{outcome}' is not modeled; modeled outcomes: {names}"
                )
            names = [outcome]
        objectives = {objective.metric for objective in self._config.objective_specs()}
        constraints = {constraint.metric for constraint in self._config.constraints}
        tracked = set(self._config.tracked_metrics)
        result: dict[str, object] = {}
        for name in names:
            roles: list[str] = []
            if name in objectives:
                roles.append("objective")
            if name in constraints:
                roles.append("constraint")
            if name in tracked:
                roles.append("tracked")
            count = int(self._outcome_xy(name)[0].shape[0])
            result[name] = {
                "roles": roles,
                "observations": count,
                "fit_ready": count >= _MIN_FIT_POINTS,
                "kernel_source": self.kernel_status(outcome=name)["source"],
            }
        return result

    # --- internals -----------------------------------------------------------

    def _primary_objective(self) -> Objective:
        """The first objective — the single-objective view (and the GP that
        ``diagnostics`` reports on in MOO mode)."""
        return self._config.objective_specs()[0]

    def _canonicalize_kernel_policy(
        self, policy: KernelPolicy | None
    ) -> KernelPolicy | None:
        if policy is None:
            return None
        default = (
            resolve_kernel(expression=policy.default, space=self.space).expression
            if policy.default is not None
            else None
        )
        by_outcome = {
            outcome: resolve_kernel(expression=expression, space=self.space).expression
            for outcome, expression in policy.by_outcome.items()
        }
        return (
            KernelPolicy(default=default, by_outcome=by_outcome)
            if default is not None or by_outcome
            else None
        )

    def _validate_declared_model_state(self) -> None:
        validate_acqf(
            self._config.acqf,
            is_moo=self._config.is_moo,
            has_constraints=bool(self._config.constraints),
        )
        declared = set(self._modeled_outcome_names())
        inactive_datasets = set(self._initial_datasets) - declared
        if inactive_datasets:
            raise ValueError(
                "initial datasets must remain declared as objectives, constraints, "
                f"or tracked metrics; inactive: {sorted(inactive_datasets)}"
            )
        overrides = (
            set(self._config.kernel.by_outcome)
            if self._config.kernel is not None
            else set()
        )
        inactive_overrides = overrides - declared
        if inactive_overrides:
            raise ValueError(
                "kernel overrides must name modeled outcomes; inactive: "
                f"{sorted(inactive_overrides)}"
            )

    def _kernel_plan(self, outcome: str) -> ResolvedKernelPlan | None:
        return resolve_kernel_policy(
            policy=self._config.kernel,
            space=self.space,
            outcome=outcome,
        )

    def _observed_trials(self) -> list[Trial]:
        name = self._primary_objective().metric
        return [t for t in self._trials if t.status == OBSERVED and name in t.metrics]

    def _observed_xy(self) -> tuple[Tensor, Tensor]:
        observed = self._observed_trials()
        if not observed:
            return torch.empty((0, self.space.dim), dtype=torch.double), torch.empty(
                (0, 1), dtype=torch.double
            )
        X = self.space.encode_batch([t.config for t in observed])
        name = self._primary_objective().metric
        Y = torch.tensor([[t.metrics[name]] for t in observed], dtype=torch.double)
        return X, Y

    def _outcome_xy(self, metric: str) -> tuple[Tensor, Tensor]:
        """All model evidence for one outcome: startup data plus actual trials."""
        dataset = self._initial_datasets.get(metric)
        initial = dataset.observations if dataset is not None else []
        trials = [
            trial
            for trial in self._trials
            if trial.status == OBSERVED and metric in trial.metrics
        ]
        configs = [observation.config for observation in initial]
        configs.extend(trial.config for trial in trials)
        values = [observation.value for observation in initial]
        values.extend(trial.metrics[metric] for trial in trials)
        if not configs:
            return torch.empty((0, self.space.dim), dtype=torch.double), torch.empty(
                (0, 1), dtype=torch.double
            )
        X = self.space.encode_batch(configs)
        Y = torch.tensor([[value] for value in values], dtype=torch.double)
        return X, Y

    def _constraint_names(self) -> list[str]:
        names: list[str] = []
        for constraint in self._config.constraints:
            if constraint.metric not in names:
                names.append(constraint.metric)
        return names

    def _require_fittable_outcomes(self, names: list[str], operation: str) -> None:
        insufficient = {
            name: int(self._outcome_xy(name)[0].shape[0])
            for name in names
            if self._outcome_xy(name)[0].shape[0] < _MIN_FIT_POINTS
        }
        if insufficient:
            raise ValueError(
                f"{operation} needs >= {_MIN_FIT_POINTS} observations per outcome; "
                f"insufficient: {insufficient}"
            )

    def _constraint_models_ready(self) -> bool:
        names = self._constraint_names()
        return bool(names) and all(
            self._outcome_xy(name)[0].shape[0] >= _MIN_FIT_POINTS for name in names
        )

    # --- multi-output (objectives + constraints) -----------------------------

    def _optimization_outcome_names(self) -> list[str]:
        """Objectives followed by unique constraint metrics, in model order."""
        names = [o.metric for o in self._config.objective_specs()]
        for c in self._config.constraints:
            if c.metric not in names:
                names.append(c.metric)
        return names

    def _outcome_names(self) -> list[str]:
        """Optimization outcomes in model order."""
        return self._optimization_outcome_names()

    def _modeled_outcome_names(self) -> list[str]:
        """Optimization outcomes followed by unique prediction-only metrics."""
        names = self._optimization_outcome_names()
        for metric in self._config.tracked_metrics:
            if metric not in names:
                names.append(metric)
        return names

    def _multi_rows(self) -> list[Trial]:
        """Observed trials carrying every modeled outcome metric."""
        names = self._optimization_outcome_names()
        return [
            t
            for t in self._trials
            if t.status == OBSERVED and all(n in t.metrics for n in names)
        ]

    def _rows_to_Y(self, rows: list[Trial]) -> Tensor:
        names = self._optimization_outcome_names()
        return torch.tensor(
            [[t.metrics[n] for n in names] for t in rows], dtype=torch.double
        )

    def _observed_multi(self) -> tuple[Tensor, Tensor]:
        """Trials observed with every modeled outcome, as (X, Y) with Y columns =
        the objectives (in order) then the constraint-only metrics."""
        names = self._optimization_outcome_names()
        rows = self._multi_rows()
        if not rows:
            return torch.empty((0, self.space.dim), dtype=torch.double), torch.empty(
                (0, len(names)), dtype=torch.double
            )
        X = self.space.encode_batch([t.config for t in rows])
        return X, self._rows_to_Y(rows)

    def _objective_indices_signs(self) -> tuple[list[int], list[float]]:
        """Output indices of the objectives and their maximization signs
        (+1 maximize, -1 minimize), aligned with optimization outcomes."""
        index_of = {n: i for i, n in enumerate(self._optimization_outcome_names())}
        specs = self._config.objective_specs()
        indices = [index_of[o.metric] for o in specs]
        signs = [(-1.0 if o.minimize else 1.0) for o in specs]
        return indices, signs

    def _moo_acqf(self, acqf_name: str, x_pending: Tensor | None) -> object:
        """Build the multi-objective acqf: fit the ModelListGP, infer the
        hypervolume reference point from the observed (feasible) objective front,
        and wire in any outcome constraints.

        With constraints this is two-phase, mirroring the single-objective path:
        until a feasible point is observed, push toward feasibility
        (``qLogProbabilityOfFeasibility``); once feasible, run hypervolume
        improvement with the reference point and EHVI partitioning built over the
        *feasible* front only (never over infeasible points).
        """
        X, Y = self._observed_multi()
        if X.shape[0] < _MIN_FIT_POINTS:
            raise ValueError(
                f"need >= {_MIN_FIT_POINTS} trials with all objectives "
                f"(and any constraint metrics); have {X.shape[0]}"
            )
        outcome_names = self._optimization_outcome_names()
        model = self._fit_outcomes_cached(outcome_names, self._fit_bounds())
        indices, signs = self._objective_indices_signs()
        obj_Y = maximization_objective_Y(Y, indices, signs)
        ref_Y = obj_Y
        constraints = None
        if self._config.constraints:
            index_of = {n: i for i, n in enumerate(outcome_names)}
            calls = constraint_callables(self._config.constraints, index_of)
            feasible = torch.tensor(
                [self._is_feasible(t) for t in self._multi_rows()], dtype=torch.bool
            )
            if not bool(feasible.any()):
                # phase 1: no feasible point yet — push toward feasibility. PoF
                # ignores the objectives, so reuse the single-objective builder.
                return build_constrained_acqf(
                    model,
                    acqf_name,
                    X_baseline=X,
                    constraints=calls,
                    feasible=False,
                    num_outcomes=Y.shape[-1],
                    x_pending=x_pending,
                )
            ref_Y = obj_Y[feasible]  # ref point + EHVI partitioning: feasible only
            constraints = calls
        if self._config.reference_point is None:
            ref_point = infer_ref_point(ref_Y)
        else:
            ref_point = torch.tensor(
                [
                    self._config.reference_point[o.metric]
                    * (-1.0 if o.minimize else 1.0)
                    for o in self._config.objective_specs()
                ],
                dtype=torch.double,
            )
        return build_moo_acqf(
            model,
            acqf_name,
            X_baseline=X,
            ref_point=ref_point,
            objective_indices=indices,
            objective_signs=signs,
            num_outcomes=Y.shape[-1],
            partition_Y=ref_Y,
            constraints=constraints,
            x_pending=x_pending,
        )

    def _is_feasible(self, trial: Trial) -> bool:
        return all(
            c.metric in trial.metrics and c.satisfied(trial.metrics[c.metric])
            for c in self._config.constraints
        )

    def _feasible_trials(self) -> list[Trial]:
        return [t for t in self._observed_trials() if self._is_feasible(t)]

    def _best_feasible_f(self) -> Tensor:
        """Incumbent objective among feasible points, in the MC objective frame
        (negated for minimize, matching the objective selector)."""
        obj = self._primary_objective()
        vals = [t.metrics[obj.metric] for t in self._feasible_trials()]
        best = min(vals) if obj.minimize else max(vals)
        return torch.tensor(-best if obj.minimize else best, dtype=torch.double)

    def _constrained_acqf(self, acqf_name: str, x_pending: Tensor | None) -> object:
        X, Y = self._observed_multi()
        if X.shape[0] < _MIN_FIT_POINTS:
            raise ValueError(
                f"need >= {_MIN_FIT_POINTS} trials with the objective and all "
                f"constraint metrics; have {X.shape[0]}"
            )
        outcome_names = self._optimization_outcome_names()
        model = self._fit_outcomes_cached(outcome_names, self._fit_bounds())
        index_of = {n: i for i, n in enumerate(outcome_names)}
        calls = constraint_callables(self._config.constraints, index_of)
        feasible = len(self._feasible_trials()) > 0
        return build_constrained_acqf(
            model,
            acqf_name,
            X_baseline=X,
            constraints=calls,
            feasible=feasible,
            num_outcomes=Y.shape[-1],
            objective_index=0,
            best_f=self._best_feasible_f() if feasible else None,
            maximize=not self._config.minimize,
            x_pending=x_pending,
        )

    def _validate_bounds(self, overrides: dict[str, list[float]]) -> None:
        """Each override must name a continuous range parameter and be a subset of
        its original domain. Shared by ``set_bounds`` (persistent) and
        ``suggest(bounds=…)`` (ephemeral)."""
        domain = self.space.domain()
        for name, bound in overrides.items():
            if name not in domain:
                raise ValueError(
                    f"bounds: '{name}' is not a continuous range parameter"
                )
            lower, upper = float(bound[0]), float(bound[1])
            if lower > upper:
                raise ValueError(
                    f"bounds: '{name}' lower {lower} exceeds upper {upper}"
                )
            d_lower, d_upper = domain[name]
            if lower < d_lower or upper > d_upper:
                raise ValueError(
                    f"bounds: '{name}' [{lower}, {upper}] is not a subset of the "
                    f"original domain [{d_lower}, {d_upper}]"
                )

    def _fittable_count(self) -> int:
        """Observed trials carrying every modeled outcome — the points a fit would
        use. Drives the Sobol warm-up gate (uniform across single/MOO/constrained)."""
        return len(self._multi_rows())

    def _effective_n_init(self) -> int:
        """Sobol warm-up size: configured ``n_init`` (default ``min(dim, 5)`` --
        one point per dimension, capped at five, since more init just spends
        budget the model could use in high dim), floored at the minimum needed to
        fit a GP afterwards."""
        default = min(self.space.dim, 5)
        n = self._config.n_init if self._config.n_init is not None else default
        return max(n, _MIN_FIT_POINTS)

    def _sobol_suggestions(
        self,
        q: int,
        bounds: dict[str, list[float]] | None,
        fixed_levels: dict[int, list[float]] | None = None,
    ) -> list[Suggestion]:
        """The next ``q`` points of the frame's Sobol sequence over the search box.

        A quasi-random space-filling design for the warm-up phase, before there are
        enough observations to fit. The sequence is reconstructed identically on
        every call (a fixed scramble seed) and advanced past the points already
        committed, so process-per-call invocations return the genuine *next* points
        — a real low-discrepancy sequence, never a repeated prefix.

        ``fixed_levels`` (from ``suggest_around``) pins dims: a dim ignores the box
        and snaps to its allowed level(s) — one level fixes it; a subset (a
        restricted choice) is indexed by that dim's own Sobol coordinate, so the
        pinned draw stays low-discrepancy and reproducible.
        """
        search = self._search_bounds(bounds)
        engine = SobolEngine(
            dimension=self.space.dim, scramble=True, seed=self._config.sobol_seed
        )
        position = len(self._trials)
        unit = engine.draw(position + q, dtype=torch.double)[position:]  # (q, dim)
        lower, upper = search[0], search[1]
        rows = lower + unit * (upper - lower)
        for i, levels in (fixed_levels or {}).items():
            if len(levels) == 1:
                rows[:, i] = levels[0]
            else:
                ordered = sorted(levels)
                k = len(ordered)
                for r in range(rows.shape[0]):
                    rows[r, i] = ordered[min(int(float(unit[r, i]) * k), k - 1)]
        return [
            Suggestion(
                config=self.space.decode(row), acquisition_values={}, acqf="sobol"
            )
            for row in rows
        ]

    def _feasibility_weighted_sobol_suggestions(
        self,
        q: int,
        bounds: dict[str, list[float]] | None,
        fixed_levels: dict[int, list[float]] | None = None,
    ) -> list[Suggestion]:
        """Space-filling warm-up sampled in proportion to predicted feasibility.

        The extra Sobol coordinate is a deterministic acceptance draw: a candidate
        ``x`` is accepted when ``u <= P(feasible | x)``. This preserves broad Sobol
        coverage inside the modeled feasible region instead of collapsing at the
        maximum-probability point.
        """
        constraint_names = self._constraint_names()
        self._require_fittable_outcomes(constraint_names, "feasibility warm-up")
        model = self._fit_outcomes_cached(constraint_names, self._fit_bounds())
        index_of = {name: i for i, name in enumerate(constraint_names)}
        calls = constraint_callables(self._config.constraints, index_of)

        search = self._search_bounds(bounds)
        engine = SobolEngine(
            dimension=self.space.dim + 1,
            scramble=True,
            seed=self._config.sobol_seed,
        )
        position = len(self._trials) * _FEASIBILITY_SOBOL_POOL
        if position:
            engine.fast_forward(position)
        unit = engine.draw(_FEASIBILITY_SOBOL_POOL, dtype=torch.double)
        lower, upper = search[0], search[1]
        rows = lower + unit[:, : self.space.dim] * (upper - lower)
        for i, levels in (fixed_levels or {}).items():
            ordered = sorted(levels)
            if len(ordered) == 1:
                rows[:, i] = ordered[0]
            else:
                k = len(ordered)
                for r in range(rows.shape[0]):
                    rows[r, i] = ordered[min(int(float(unit[r, i]) * k), k - 1)]

        configs = [self.space.decode(row) for row in rows]
        canonical = self.space.encode_batch(configs)
        probabilities = probability_of_feasibility(model, calls, canonical)
        accepted = [
            i
            for i in range(len(configs))
            if float(unit[i, -1]) <= float(probabilities[i])
        ]
        accepted_set = set(accepted)
        fallback = sorted(
            (i for i in range(len(configs)) if i not in accepted_set),
            key=lambda i: float(probabilities[i]),
            reverse=True,
        )
        chosen: list[int] = []
        seen: set[tuple[float, ...]] = set()
        for i in [*accepted, *fallback]:
            key = tuple(canonical[i].tolist())
            if key in seen:
                continue
            seen.add(key)
            chosen.append(i)
            if len(chosen) == q:
                break
        if len(chosen) < q:
            raise ValueError(
                f"could only draw {len(chosen)} distinct feasibility-weighted "
                f"Sobol points for q={q}; widen the bounds"
            )
        return [
            Suggestion(
                config=configs[i],
                acquisition_values={"prob_feasibility": float(probabilities[i])},
                acqf="sobol",
            )
            for i in chosen
        ]

    def _fit_bounds(self) -> Tensor:
        """The GP's input-Normalize bounds — the fixed original domain."""
        return self.space.model_bounds()

    def _optimizer_inputs(
        self,
        extra: dict[str, list[float]] | None = None,
        fixed_levels: dict[int, list[float]] | None = None,
    ) -> tuple[Tensor, dict[int, list[float]]]:
        """The (search-box, discrete-levels) pair for the acqf optimizer, kept
        consistent under bounds overrides: the discrete grid is filtered to the box.
        ``fixed_levels`` pins dims to an explicit level set — a one-element list to
        fix a dim at a value (continuous dims included, via a single-point grid) or
        a subset to restrict a choice. Every dim with levels then snaps its search
        bounds to the levels' span, so the optimizer's grid starts at the box edge."""
        overrides = (
            self._config.bounds if not extra else {**self._config.bounds, **extra}
        )
        levels = self.space.discrete_levels(overrides)  # filtered; raises if empty
        for i, vals in (fixed_levels or {}).items():
            levels[i] = vals  # pin a dim / restrict a choice (overrides natural grid)
        bounds = self.space.model_bounds(overrides=overrides)
        for i, lv in levels.items():
            bounds[0, i] = min(lv)
            bounds[1, i] = max(lv)
        return bounds, levels

    def _search_bounds(self, extra: dict[str, list[float]] | None = None) -> Tensor:
        """The acquisition optimizer's search box — original domain shrunk by the
        persistent ``set_bounds`` overrides, plus any per-call ``extra`` override
        (``suggest(bounds=…)`` / ``suggest_around``), which does not persist."""
        overrides = (
            self._config.bounds if not extra else {**self._config.bounds, **extra}
        )
        return self.space.model_bounds(overrides=overrides)

    def _submitted_trials(self) -> list[Trial]:
        """In-flight points — submitted but not yet observed (the X_pending set)."""
        return [t for t in self._trials if t.status == SUBMITTED]

    def _pending_x(self) -> Tensor | None:
        submitted = self._submitted_trials()
        if not submitted:
            return None
        return self.space.encode_batch([t.config for t in submitted])

    def _match_submitted(self, config: Config) -> Trial | None:
        """The submitted trial whose encoded config equals ``config`` exactly
        (so int-rounding / log-scale / choice representations are normalized).
        Exact by design — a perturbed point won't match and triggers a clear
        error, which is the whole point of the submit-then-observe contract."""
        query = self.space.encode_batch([config])
        for t in self._submitted_trials():
            if torch.equal(self.space.encode_batch([t.config]), query):
                return t
        return None

    def _require_submitted(self, config: Config, operation: str) -> Trial:
        target = self._match_submitted(config)
        if target is not None:
            return target
        outstanding = [trial.config for trial in self._submitted_trials()]
        raise ValueError(
            f"{operation}: config {config} matches no submitted point. "
            f"Outstanding submitted configs: {outstanding}."
        )

    def _crash_x(self) -> Tensor:
        crashes = [
            trial.config
            for trial in self._trials
            if trial.status == FAILED and trial.failure_kind == FAILURE_KIND_CRASH
        ]
        if not crashes:
            return torch.empty((0, self.space.dim), dtype=torch.double)
        return torch.unique(self.space.encode_batch(crashes), dim=0)

    def _objective_minimize(self, metric: str) -> bool | None:
        objective = next(
            (
                objective
                for objective in self._config.objective_specs()
                if objective.metric == metric
            ),
            None,
        )
        return objective.minimize if objective is not None else None

    def _fit_outcomes_cached(
        self,
        names: list[str],
        bounds: Tensor,
        *,
        condition_crashes: bool = True,
    ) -> Model:
        self._require_fittable_outcomes(names, "model fit")
        cat_dims = self.space.cat_dims or None
        models: list[Model] = []
        for name in names:
            X, Y = self._outcome_xy(name)
            kernel_plan = self._kernel_plan(name)
            base_key = (
                "base",
                name,
                tuple(X.flatten().tolist()),
                tuple(Y.flatten().tolist()),
                tuple(self.space.cat_dims),
                tuple(bounds.flatten().tolist()),
                kernel_plan.fingerprint if kernel_plan is not None else None,
                tuple(X.shape),
                tuple(Y.shape),
            )
            base_model = self._cache.get(base_key)
            if base_model is None:
                base_model = fit_model(
                    X,
                    Y,
                    cat_dims=cat_dims,
                    bounds=bounds,
                    kernel_plan=kernel_plan,
                )
                self._fit_calls += 1
                self._cache[base_key] = base_model
            minimize = self._objective_minimize(name)
            crash_X = self._crash_x()
            if not condition_crashes or minimize is None or crash_X.shape[0] == 0:
                model = base_model
            else:
                conditioned_key = (
                    "crash_conditioned",
                    base_key,
                    tuple(crash_X.flatten().tolist()),
                    tuple(crash_X.shape),
                    minimize,
                    CRASH_CONSTRAINT_GAMMA,
                )
                model = self._cache.get(conditioned_key)
                if model is None:
                    model = condition_on_crashes(
                        base_model,
                        crash_X,
                        Y,
                        minimize=minimize,
                    )
                    self._cache[conditioned_key] = model
            models.append(model)
        if len(models) == 1:
            return models[0]
        return ModelListGP(*models)

    def _next_id(self) -> str:
        return f"trial_{len(self._trials)}"

    def _log(self, kind: str, detail: dict[str, object]) -> None:
        self._events.append(
            Event(kind=kind, detail=detail, after_trials=len(self._trials))
        )
