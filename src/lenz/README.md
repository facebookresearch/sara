# Lenz

Lenz is a Bayesian optimization backend built for agentic use. It supports
Python callers and command-line workflows while leaving experiment execution to
the caller, with BoTorch powering the underlying optimization machinery.

Contributor: `pbrunzema`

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

## Command line

After installing Lenz, use the generated console command:

```bash
lenz --help
lenz create --state state.json \
  --space '{"x":{"kind":"range","lower":0,"upper":1}}' \
  --objectives '{"score":"maximize"}'
lenz suggest --state state.json
```

The equivalent module form is available without the console-script wrapper:

```bash
python -m lenz --help
```

Both entry points expose the same command registry, JSON envelopes, state format,
and warm-daemon behavior. On platforms without POSIX Unix-domain socket support,
commands transparently use the existing in-process path.
