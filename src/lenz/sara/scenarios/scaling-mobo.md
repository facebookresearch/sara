# Scenario: logloss vs FLOPs scaling (single-objective → MOBO)

A second Sara scenario, richer than Branin: a fake "training run" with a genuine
two-objective trade-off, meant to be **started as single-objective constrained and
reframed into multi-objective on the fly** (the shelf move Sara is built for).

## The experiment

The packaged experiment module accepts a config and returns two metrics without
training a model:

```
python -m lenz.sara.experiments.train_run '{"lr": 0.01, "embedding_dim": 256, "n_layers": 8, "n_data": 2e9}'
→ {"logloss": 4.69, "flops": 75.5}
```

- **Knobs:** `lr` (float, ~[1e-4, 1e-1], log-scale), `embedding_dim` (int,
  [64, 1024] step 64), `n_layers` (int, [2, 32]), `dropout` (float, [0, 0.5],
  optional — defaults to 0.1), `n_data` (float, [1e8, 1e10], log-scale —
  training tokens D).
- **Outcomes:** `logloss` (validation cross-entropy, minimize) and `flops` (total
  training FLOPs in PFLOP = 1e15, minimize).
- **The trade-off (approx. Chinchilla):** params `N = 12·n_layers·embedding_dim²`,
  data `D = n_data`. Bigger N *and* more D lower the loss *floor*
  (`E + A/N^α + B/D^β`) but FLOPs ∝ N·D rise — so logloss and flops genuinely
  fight, and under a compute budget N and D also trade off against each other
  (Chinchilla allocation). On top of that, each model has an optimal `lr` (it
  drifts smaller as N grows) and a mild `dropout` optimum; missing the lr by a
  decade can cost more loss than a whole size step.

The scenario is a deterministic synthetic scaling-law problem. Phase 1 uses its
constrained single-objective form; Phase 2 reframes the same trials as a
multi-objective study.

For this scenario it's meant to be a **black box** — measure it by running it,
don't read its source. That's enforced by the task prompt below (not by Sara's
system prompt), since in real use she's free to read the repo.

## Phase 1 — single-objective, constrained (paste to Sara)

```markdown
Minimize the validation logloss of a training run, subject to a compute budget. Run the experiment as `python -m lenz.sara.experiments.train_run '<config json>'` — it returns `{"logloss": <v>, "flops": <pflop>}`. Knobs: `lr` float in [1e-4, 1e-1] (log-scale), `embedding_dim` int in [64, 1024] step 64, `n_layers` int in [2, 32], `dropout` float in [0, 0.5], `n_data` float in [1e8, 1e10] (log-scale). Constraint: `flops` ≤ 500 PFLOP. Budget ~20 evaluations. Minimize `logloss` while staying feasible. Keep your lenz state in `./state.json`. Treat the experiment as a black box: do not open or read the experiment module — measure it only by running it.
```

(The don't-read instruction lives in the *prompt*, not in Sara's system prompt:
in real use she can and should read the repo to understand what she's optimizing,
so opacity is the human's per-task choice. Drop that sentence if you'd rather let
her peek — she'll likely reverse-engineer the scaling law if she does.)

Sara runs `lenz create --space … --objectives '{"logloss":"minimize"}'
--constraints '[{"metric":"flops","upper":500}]'`, warm-starts, then loops.

## Phase 2 — reframe to MOBO, mid-run (say this when she's made progress)


```markdown
Actually, I want the whole trade-off after talking to my manager. I want the pareto of logloss and FLOPs between flops=200 and flops 700.
```

This is the promote-a-constraint-to-an-objective shelf move on the *same* trials:

```
lenz set-objectives  --state ./state.json --objectives '{"logloss":"minimize","flops":"minimize"}'
lenz set-constraints --state ./state.json --constraints '[]'   # or keep a band, e.g. flops in [50, 1500]
```

`suggest` now runs hypervolume BO (qLogNEHVI) over the data already collected.
`lenz pareto --state ./state.json` returns the front.

After the run, `lenz pareto --state ./state.json` returns the observed Pareto
front and `lenz trials --state ./state.json` returns the full trajectory.
