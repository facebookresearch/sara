# SARA and Lenz

SARA is an optimization agent that uses [Pi](https://pi.dev) and the
BoTorch-based Lenz backend to choose configurations for expensive experiments.
You supply the search space, objective and evaluation command. SARA chooses
what to try next, runs the command, and records the measured results in Lenz.
You can also drive Lenz directly from Python or the command line.

## Install

In a Python 3.12+ virtual environment:

```bash
python -m pip install git+https://github.com/facebookresearch/sara.git
lenz --help
sara --help
```

The distribution is `sara-lenz`. See [installation and development](docs/distribution.md)
for working from a checkout.

## Python

```python
import lenz

space = lenz.Space({"x": lenz.Range(0.0, 1.0)})
frame = lenz.Frame(
    space,
    lenz.Shelf(objectives=[lenz.Objective("score", minimize=False)]),
)

config = frame.suggest()[0].config
frame.submit(config)
frame.observe(config, {"score": evaluate(config)})
```

For a runnable Python study, see [the Branin example](examples/branin.py).

The evaluation lifecycle is explicit:

1. `suggest` proposes without changing study state.
2. `submit` records the exact configuration being evaluated.
3. The caller runs the real experiment.
4. `observe`, `fail`, or `withdraw` resolves the submitted trial.

## Command line

Minimize the two-dimensional Branin function in 20 evaluations using Bash,
`jq`, and the installed package. Lenz suggests a point. The bundled Branin
evaluator measures it and returns a JSON object with one metric, `y`.
To optimize your own function, change the search space and evaluator command.

```bash
set -eo pipefail
state="$(mktemp -d)/study.json"
run_lenz() {
  lenz "$@" --state "$state" | jq -ce 'if .ok then .result else error(.error) end'
}

run_lenz create --seed 42 --acqf lognei --objectives '{"y":"minimize"}' \
  --space '{"x1":{"kind":"range","lower":-5,"upper":10},
            "x2":{"kind":"range","lower":0,"upper":15}}' >/dev/null

for ((trial = 1; trial <= 20; trial++)); do
  config=$(run_lenz suggest | jq -ce '.[0].config')
  run_lenz submit --config "$config" >/dev/null
  metrics=$(python -m lenz.sara.experiments.evaluate "$config")
  run_lenz observe --config "$config" --metrics "$metrics" >/dev/null
done

run_lenz trials | jq -r '.[].metrics.y' |
  awk 'NR == 1 || $1 < best { best = $1; printf "trial %2d  new best %.4f\n", NR, best }'
```

In this run, Lenz used two Sobol points to warm up, then picked 18 points
with the surrogate model. Trial 2 held the lead for 16 more evaluations.
Both of the last two trials improved it, in different parts of the space.

```text
x2                                  New best (lower is better)
15 |          o                    |  trial  1  new best 3.7157
   |    o                         o|  trial  2  new best 1.4197
   |   o o     o                   |  trial 19  new best 0.5586
   |o                              |  trial 20  new best 0.4362
   |                               |
   |     o    o   o         o      |
   |                 o          o  |
   |                *          oo o|
 0 |              o   o         o  |
    -5                            10  x1
```

Each `o` marks a cell containing one or more evaluations. The `*` marks the
best observed point, `(3.078, 2.189)`, where `y = 0.4362`. Branin's known
minimum is about `0.3979`. The seed fixes the Sobol opening. Later LogNEI
suggestions can vary between runs.

<details>
<summary>Draw this map</summary>

Run this in the same Bash session to plot your own trial log. The grid rounds
`x1` from [−5, 10] to 31 columns and `x2` from [0, 15] to nine rows.

```bash
run_lenz trials |
  jq -r 'min_by(.metrics.y).trial_id as $best | .[] |
    [.config.x1, .config.x2, (.trial_id == $best)] | @tsv' |
  awk '{
    x = int(2 * ($1 + 5) + 0.5)
    y = int(8 * $2 / 15 + 0.5)
    if (grid[y,x] != "*") grid[y,x] = ($3 == "true" ? "*" : "o")
  }
  END {
    print "x2"
    for (y = 8; y >= 0; y--) {
      printf "%2s |", (y == 8 ? "15" : y == 0 ? "0" : "")
      for (x = 0; x <= 30; x++) printf "%s", (grid[y,x] ? grid[y,x] : " ")
      print "|"
    }
    print "    -5                            10  x1"
  }'
```

</details>

You can also invoke the Lenz CLI as a Python module:

```bash
python -m lenz --help
```

Stateful commands emit one JSON envelope. The JSON state file remains the source
of truth; the optional warm daemon only avoids repeated Torch startup costs.
Each call also appends a compact record to `<state_dir>/lenz_ops.jsonl` by
default. Set `LENZ_OPLOG=0` to disable operation logging for a run.

## SARA with Pi

Install Pi (Node 22.19+), configure your model provider as described in the
[Pi quickstart](https://pi.dev/docs/quickstart), and run SARA in a fresh study
directory with your Python environment active:

```bash
npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.5.2
sara
```

The launcher loads the packaged system prompt and directs the agent to
`lenz help agent` for the optimizer's commands. Try the
[Branin walkthrough](src/lenz/sara/scenarios/minimize-branin.md), then
substitute your own evaluation command.

## License

SARA and Lenz are licensed under Creative Commons Attribution-NonCommercial 4.0
International (CC BY-NC 4.0). See [LICENSE](LICENSE) and
[third-party notices](THIRD_PARTY_NOTICES.md).
