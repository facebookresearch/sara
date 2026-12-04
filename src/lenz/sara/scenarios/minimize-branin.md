# Scenario: minimize a black box (Branin)

The simplest Sara warm-up: a single-objective minimization of an opaque experiment
(`sara/experiments/evaluate.py` — Branin under the hood, reported as a neutral
metric `y`). Good for a first run to watch the suggest → submit loop and the Sobol
warm-up.

## Task prompt (paste to Sara)

```markdown
Minimize a black-box experiment. Run it as `python -m lenz.sara.experiments.evaluate '<config json>'`; it prints `{"y": <value>}`. Parameters: `x1` float in [-5, 10], `x2` float in [0, 15]. Budget ~20 evaluations. Find the minimum; keep your lenz state in `./state.json`.
```

Sara then runs `lenz create --space … --objectives '{"y":"minimize"}'` and loops
suggest → submit → observe. The true optimum (~0.3979) is hers to find, not given.
