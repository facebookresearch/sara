# The interaction model — what we have in mind

`lenz` is a **lens**. You point it at an optimization landscape and look: you
compose the view through a **`Frame`**, you swap the knobs that shape what you're
looking for on its **`Shelf`**, and you lay down trials as you climb toward the
good regions. The whole library exists to make one stance practical:

> **The agent is the policy.** Classical BO asks you to compile a strategy up
> front (which model, which acquisition, how to explore) and then only vary the
> data. An agent inverts that: it *stays inside the loop* and edits it — swap the
> acquisition, shrink the search box, flip a direction, add a constraint, promote
> a constraint to an objective — turn by turn, as its understanding grows.

Two pictures below: the **standard loop** the agent runs, and the **shelf** it
reconfigures mid-run.

## The loop: suggest → submit → observe, fail, or withdraw

Five verbs, and they mean five different things:

- **`suggest`** — *what's worth considering?* A pure read of the current model. It
  proposes candidates and **records nothing**, so the agent can call it as often
  as it likes to compare options — including with an ephemeral search box
  (`suggest(bounds=…)`, or `suggest_around` the incumbent for local refinement) or
  a different acqf, none of which touch the persistent config.
- **`submit`** — *I'm committing to evaluate this point.* It records the exact
  config as in-flight (it enters `X_pending`, so the next `suggest` stays diverse).
- **`observe`** — *here's the outcome.* It resolves a submitted point by its
  config. If you observe a point you never submitted, it raises and tells you so.
- **`fail`** — *the evaluation did not complete.* It resolves a submitted point
  without metrics so it is no longer in-flight.
- **`withdraw`** — *this submitted work will not be evaluated.* It resolves one
  submitted trial by the trial ID returned from `submit`, retains the record
  without metrics, and removes it from `X_pending`.

lenz never runs your experiment — like BoTorch, it hands out `x` and you return
`y`. Evaluation happens **outside** the lens.

```mermaid
flowchart LR
    A(["agent = live policy"])
    C["candidate config(s)"]
    F[("Frame<br/>startup datasets + trial log + Shelf + model cache")]
    R["outcome y"]

    A -->|"suggest(q) · pure read, no state"| C
    C -->|"choose / perturb"| A
    A -->|"submit(config) · in-flight"| F
    F -.->|"run it · agent / human / system"| R
    R -->|"observe(config, y) · resolve"| F
    A -->|"fail(config) · attempted evaluation failed"| F
    A -->|"withdraw(trial_id) · not evaluated"| F
    F -->|"refit GP only on new data"| F
    F -->|"incumbent · pareto_front · predict · score · diagnostics"| A
    A -->|"next turn"| C
```

The dashed arrow is the report-in boundary. Startup datasets are loaded once at
creation and condition only their named outcome GPs. Later, a new `observe`
updates trial evidence; policy changes reuse cached fits.

In code:

```python
config = frame.suggest()[0].config            # ask (records nothing)
frame.submit(config)                          # commit the exact point you'll run
y = run_my_experiment(config)                 # you evaluate (outside lenz)
frame.observe(config, {"loss": y})            # resolve it
```

A point you already evaluated (a warm start, another agent's result) still uses
the same explicit trial lifecycle:

```python
config = {"x": 0.2, "lr": 1e-3}
frame.submit(config)
frame.observe(config, {"loss": 0.9})
```

Why mandatory `submit`? It buys a strict invariant an agent can't corrupt:
*every point in the frame was explicitly committed, and `X_pending` is exactly the
set of trials whose current status is submitted.* A sloppy or parallel agent can't desync the
in-flight set or sneak a point in through a side door. It also makes the trajectory
legible: **`suggest` = considered, `submit` = decided, `observe` = learned,
`fail` = attempted but unresolved by metrics, `withdraw` = committed but not
evaluated.**

### Aiming `suggest`: ephemeral vs persistent

`suggest` takes a per-call search box that does **not** persist:
`suggest(bounds={"x": [lo, hi]})` restricts this one call to a subset of the
domain, and `suggest_around(radius=R)` boxes a neighborhood around the incumbent
for local refinement (shrink `R` as the run matures). Both are pure reads —
nothing logged, nothing to undo. When a region has earned trust as the new working
domain, make it stick with the `set_bounds` shelf move below. Rule of thumb:
**`suggest(bounds=…)` to compare, `set_bounds` to commit.**

## The shelf: swap any knob mid-run

The agent doesn't hand lenz a frozen plan. It keeps a **shelf of swappable knobs**
(`frame.config`, the `Shelf`) and reconfigures the live `Frame` between turns. Each
pick is a logged mutator and takes effect on the next `suggest` with no rebuild.

```mermaid
flowchart TB
    agent(["agent = live policy"])
    frame[("Frame<br/>trials + Shelf + model cache")]

    subgraph shelf["The Shelf — swap any of these mid-run"]
        direction LR
        acqf["acquisition<br/>set_acqf: logei · lognei · qpi · ucb · logehvi · lognehvi"]
        bnds["search box<br/>set_bounds (⊆ domain)"]
        obj["objective(s) + direction<br/>set_objective · set_objectives"]
        con["constraints<br/>set_constraints"]
    end

    agent -->|"pick &amp; flip (logged event)"| shelf
    shelf -->|"current config"| frame
    frame -->|"suggest"| agent
    frame -->|"diagnostics: CV R² · sensitivity · hyperparams"| agent

    human["human"] -->|submit| frame
    other["another agent"] -->|submit| frame
    warm["system / warm-start"] -->|submit| frame
```

The diagnostics arrow is what lets the agent choose well: `frame.diagnostics()`
returns CV R² (is the surrogate trustworthy yet?), per-parameter Sobol sensitivity
(which knobs matter, and which way), and the GP hyperparameters.

### Reframing: a constraint becomes an objective

The sharpest shelf move is changing *what you're optimizing for* without throwing
away data. A metric can be both an objective and a constraint — lenz models it
once — so mid-run the agent can promote a constraint to an objective on the **same
frame**:

```mermaid
flowchart LR
    P1["Phase 1<br/>minimize loss<br/>s.t. flops ≤ budget"]
    P2["Phase 2 — reframe<br/>Pareto(loss, flops)<br/>flops in a band"]
    P1 -->|"set_objectives([loss, flops])<br/>set_constraints([flops in band])"| P2
```

Phase 1 is single-objective constrained BO; Phase 2 is multi-objective
hypervolume BO over the *same* trials. This is the "shelf" idea at full strength:
the agent reframes the problem as it learns what the trade-off actually is.

### The trajectory is an artifact

Because every shelf-pick is logged, the agent's sequence of moves is itself
inspectable — a record of *how* it steered, not just where it landed:

```python
frame.set_bounds({"x": [0.4, 0.6]})                        # event: set_bounds
frame.set_acqf("ucb", beta=0.5)                            # event: set_acqf
frame.set_constraints([Constraint("latency", upper=100)])  # event: set_constraints
# frame.events -> [set_bounds, set_acqf, set_constraints, ...]
```

## See also

- `interaction-surfaces.md` — every concrete surface (SDK, CLI, future MCP) and
  the problem-handle boundary.
- `daemon.md` — how CLI calls are routed through the warm per-state process.
```
