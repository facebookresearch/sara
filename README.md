# SARA and Lenz

This repository contains **Lenz**, a Bayesian optimization backend built for
agentic use, and **SARA**, the surrogate-augmented autoresearch agent that
drives it through [Pi](https://pi.dev). The SARA experiment harness and the
versioned paper recipes live under [`experiments/`](experiments/); see
[docs/reproduction.md](docs/reproduction.md).

> **Status:** release candidate prepared for internal review. Nothing here is a
> published release; the reproduction notes state exactly what has and has not
> been validated.

## Lenz

Lenz is a Bayesian optimization backend built for agentic use. It provides a
stateful Python interface, a JSON command-line interface, and an optional Sara
setup for Pi, with BoTorch powering the underlying models and acquisition
functions. Lenz proposes configurations but never runs the experiment; the
caller evaluates each configuration and reports its metrics.

## Install from this repository

For development:

```bash
uv sync --extra dev
uv run lenz --version
uv run pytest
```

To install the command into an isolated environment from a local checkout:

```bash
uv tool install .
lenz --help
```

A hosted Git repository does not require a manual clone for ordinary use:

```bash
uv tool install git+https://github.com/facebookresearch/sara.git
```

If the distribution is eventually published, the equivalent command is:

```bash
uv tool install botorch-lenz
```

The distribution name differs because `lenz` is already occupied on PyPI. The
Python package and executable remain `lenz` in every installation mode.

See [docs/distribution.md](docs/distribution.md) for all installation choices.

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

## Sara with Pi

Sara is the optional Pi configuration shipped with Lenz. Pi is not a Python
dependency.

```bash
npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.5.2  # needs Node >= 22.19
lenz-sara --model provider/model --thinking high
```

Follow the official Pi Quickstart for authentication and providers:
<https://pi.dev/docs/quickstart>.

Ready-to-use prompts and synthetic scenarios live under `src/lenz/sara/`. These
demonstrate SARA with Lenz; they are not the paper's evaluation protocol. The
packaged `SYSTEM.md` is a later generic prompt and differs from the paper's
versioned prompt pairs, which ship with the experiment harness.

## Project layout

```text
src/lenz/       Python package and CLI
tests/          behavioral and numerical tests
docs/           CLI, interaction, daemon, distribution and reproduction docs
examples/       one self-contained, non-visual Branin example
experiments/    sara-bench: SARA benchmark harness, paper prompts and recipes
```

The implementation under `core/`, `adapters/`, and `bench/` is intentionally
hidden behind the Python and CLI interfaces. Experiment execution stays outside
Lenz so local scripts, clusters, services, and agents can all drive the same
study lifecycle.

## License

Lenz and the SARA experiment harness are licensed under Creative Commons
Attribution-NonCommercial 4.0 International (CC BY-NC 4.0). See [LICENSE](LICENSE).
Third-party dependencies and separately downloaded benchmark assets keep their
own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
