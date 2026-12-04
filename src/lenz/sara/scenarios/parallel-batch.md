# Scenario: asynchronous parallel batches

This scenario exercises the part of the contract the synchronous demos never touch:
**`submit` as a real in-flight commitment** and **`observe` resolving a config when
its result lands later**. The experiment is wrapped in a stand-in *job runner*
(`sara/experiments/cluster.py`) so results come back asynchronously, out of order —
the agent must keep slots full, collect finished runs, and let the still-running
ones steer the next batch (they become `X_pending`).

## The experiment (async)

`cluster.py` wraps `train_run.py` (the same scaling objective) with launch + poll:

```
python3 cluster.py launch '<config json>'   # starts a run, returns a job id immediately
python3 cluster.py poll --wait              # blocks until >=1 run finishes
  → {"done": [{"job_id","config","metrics"}, ...], "running": [{"job_id","eta_s"}, ...]}
```

Each run reports `{"logloss","flops"}` and takes ~20–80s (deterministic per config,
and well above a single `lenz` call, so runs stay genuinely in flight and finish out
of order). Jobs and the lenz state both live in the launch directory.

## Task prompt (paste to Sara)

```markdown
You have a small training cluster — up to 4 runs can execute at once, and they finish asynchronously. Two commands are available:
- launch a run, returns a job id immediately: `python -m lenz.sara.experiments.cluster launch '<config json>'`
- collect finished runs, blocks until at least one is done: `python -m lenz.sara.experiments.cluster poll --wait` → `{"done":[{"job_id","config","metrics"}], "running":[{"job_id","eta_s"}]}`
Each run reports `{"logloss": <v>, "flops": <pflop>}` and takes tens of seconds; runs finish out of order, so collect with `poll --wait` as they land. Minimize validation logloss subject to flops ≤ 600 PFLOP. Knobs: `lr` float [1e-4, 1e-1] (log-scale), `embedding_dim` int [64, 1024] step 64, `n_layers` int [2, 32], `dropout` float [0, 0.5]. Budget ~24 runs; keep up to 4 in flight at once. Minimize `logloss` while staying feasible. Keep your lenz state in `./state.json`. Black box: don't read the experiment scripts.
```

## What to watch (for you, not Sara)

The point is whether she runs the async loop the way the contract intends:

- **`suggest --q 4`** for a batch (the warm-up batch is Sobol, since `n_init = dim = 4`).
- **`submit` each config in-flight** (no metrics) *before* launching it — so lenz's
  `X_pending` reflects what's running.
- **`cluster.py launch`** all four, then **`poll --wait`** and **`observe`** each
  finished config by its exact config.
- **Tops up slots**: launches the next as soon as one finishes, rather than waiting
  for the whole batch — and **suggests the next points while jobs are still in
  flight**, so the pending runs steer the new picks away from duplicates.
- Per `SYSTEM.md`, this is the *blessed* batch case — genuinely parallel, so
  committing the whole batch is right (the mirror of the sequential lesson).
