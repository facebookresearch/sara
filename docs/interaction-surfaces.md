# lenz — Interaction Surfaces

> Living doc. Every way a user or agent can drive the BO engine. Update when a surface is added, promoted from "later" to "shipped", or changes contract.

Last updated: 2026-06-23

## Principle

The BO engine (`core/`, `Frame`) only ever sees `X`, `Y`, `space`, `objectives` —
never a benchmark name or a shell command. **The engine never runs your
experiment**; you (or the agent) commit work with `submit`, report results with
`observe`, and resolve failed or unevaluated work with `fail` or `withdraw`. The
CLI constructs studies from explicit `space` and `objectives` specifications.
The `bench/` layer remains a programmatic example registry; running the experiment
is the caller's job. This boundary keeps the engine pure and portable.

State is a **JSON file** (`--state s.json`): the trial log, the current `Shelf`, and
the mutation events. There is no separate opaque run handle — the state file *is*
the run; the warm daemon accelerates dispatch without replacing that source of truth.

## Surfaces

| Surface | Audience | How the problem is given | State lives | Status | Leakage control |
|---|---|---|---|---|---|
| Python SDK (`Frame`) | authors, benchmarks | `Space` + `Shelf`, or a benchmark spec | in-process | **shipped** | trusted (none) |
| `Policy` + `run`/`step` | fixed automation | as above + a Python evaluator | in-process | **shipped** | trusted |
| CLI + JSON envelope (`lenz <cmd> --state s.json`) | scripts, bash-driven agents | `--space '<json>' --objectives '{...}'` | disk, per-call | **shipped** | opacity is honor-system (see below) |
| Sara on Pi (`src/lenz/sara/`) | LLM tool-calling agents | a task prompt: the space + how to run the experiment | disk (`./state.json` in the run dir) | **shipped** | benchmark name withheld in the prompt (honor-system) |
| Warm daemon | CLI callers wanting low latency | same CLI arguments | state file + warm process | **shipped** | same as CLI |
| MCP | LLM agents wanting a standard protocol | run bound at session start | TBD | later | server digests the spec |
| Spec runner (`lenz run spec.yaml`) | external users, one-liner | a benchmark spec file | disk run dir | later | spec visibility |

The CLI is the transport Sara drives today. Its entry point uses the warm daemon
automatically; a future MCP adapter can preserve the same command semantics.

## How the experiment is run (shipped agent flow)

lenz proposes `x`; the agent runs the real job and returns `y`. The job is anything
the agent can invoke from its tools — e.g. a script taking a config and printing
metrics:

    python3 experiment.py '{"x1": -3.14, "x2": 12.27}'   →   {"y": 0.40}

The agent passes those metrics to `observe` after `submit`. lenz does **not** invoke the
experiment, so there is no built-in evaluator ABI in this path — the contract is
just "config in, metrics dict back." (A formal `evaluation.command` spec ABI —
JSON on stdin, `{"metrics": …, "status": "ok"}` on stdout, nonzero exit ⇒ failure —
is the planned **spec runner** surface, deferred.)

## Visibility (honest statement)

For black-box experiments, the benchmark's identity is withheld from the agent by
the *task prompt* (give the space and the run command, never the name) — not by
hard isolation. With Bash and on-disk files this is an honor-system protocol: a
sufficiently curious agent can read the experiment's source or infer the benchmark
from a recognizable domain (e.g. `[-5,10]×[0,15]` is Branin). For rigorous
black-box runs, sandbox the agent's filesystem, neutralize the space, or state the
limitation explicitly. Do not imply isolation that isn't enforced.
