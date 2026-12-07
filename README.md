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

```bash
lenz create --state state.json \
  --space '{"x":{"kind":"range","lower":0,"upper":1}}' \
  --objectives '{"score":"maximize"}'

lenz suggest --state state.json
lenz submit --state state.json --config '{"x":0.4}'
lenz observe --state state.json \
  --config '{"x":0.4}' --metrics '{"score":0.81}'
lenz incumbent --state state.json
```

The equivalent module form is:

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
