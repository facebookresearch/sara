# lenz warm daemon

How the CLI got ~5x faster per call, and how the server is set up. For the
per-call transport contract see `docs/interaction-surfaces.md`; this document is
about *where the time went* and the process model that removes it.

## The problem: we were paying the import tax 90 times a run

lenz is driven by an LLM agent that calls the `lenz` CLI once per operation
(`suggest`, `submit`, …). Each call was a fresh Python process. Measured on the
Sara traces (Branin, 50 evaluations):

- A `suggest` call that returns a **Sobol** point — no GP fit, no BO math at all —
  still took **~7 seconds**. That 7s is pure interpreter startup plus importing
  `torch` / `botorch` / `gpytorch`.
- The GP fit itself, on a 2-D problem with a few dozen points, is *milliseconds*.

So a whole study — roughly 90 `lenz` process spawns for a 50-eval run — spent
~90 × 7s ≈ **10 minutes almost entirely in `import torch`**, and essentially none
of it in Bayesian optimization. The optimizer was never slow; Python was starting
up ninety times.

## The fix: pay the import once per study, not once per call

A warm daemon holds the imported ML stack in a long-lived process, one per study.
The `lenz` binary is now a thin, **torch-free client** that forwards the command
to that process over a Unix socket and prints the same JSON envelope it always
did. The contract on stdout is unchanged — nothing calling `lenz` had to change.

```
lenz suggest --state run/state.json
  │  (client: no torch import — just stdlib)
  ├─ compute socket path from abspath(state.json)
  ├─ connect;  if no server, spawn one (detached) and wait for it
  ├─ send {"argv": [...]} over the Unix socket
  └─ print the JSON envelope the server returns  →  exit 0/1
```

### One server per study

The socket is keyed by the state file's absolute path
(`/tmp/lenz-<uid>/<sha1(abspath)>.sock`). Each Sara run already lives in its own
`run_<hash>/state.json` directory, so **parallel studies get independent servers
for free** — they never share a process or block each other, and each has its own
lifecycle. This is the property that matters when many Sara runs execute at once.

### The server is stateless beyond the warm imports

The server does not (yet) hold a fitted model in memory. It just runs the same
`cli.dispatch` the plain CLI would — load state, do the op, save state — but in a
process where `torch` is already imported. Consequences:

- The **state file stays the sole source of truth.** There is no in-memory cache
  to invalidate, no risk of the server and an external editor disagreeing.
- Correctness is identical to the old process-per-call path — this is purely a
  startup-cost optimization.
- Keeping the fitted `Frame` warm in memory (to skip the reload+refit too) is a
  later, drop-in upgrade *behind the same socket*; it only starts to matter at
  LCBench scale where the fit itself is no longer free.

### Robustness

- **Autostart.** The client spawns the server on connection failure and waits for
  the socket, so the first call to a cold study pays one import (~7s) and every
  call after is fast. No manual daemon management.
- **`flock`.** A server takes an exclusive lock on its study before binding, so
  two clients racing to autostart the same study can't produce two servers. The
  lock releases automatically if the server dies — nothing to clean up.
- **Idle timeout.** A server that sees no calls for `LENZ_DAEMON_IDLE` seconds
  (default 300) shuts down and frees its memory. Important when dozens of studies
  come and go on a shared box.
- **Safety net.** *Any* transport failure — can't spawn, socket stale, timeout —
  falls back to running the command in-process, exactly like the old CLI. The
  daemon can only make things faster, never break them. `LENZ_NO_DAEMON=1` forces
  the old path outright.

### One prerequisite: a lazy package import

`lenz/__init__.py` used to eagerly `from lenz.frame import Frame`, which pulled in
torch the moment *anything* in the package was imported — including the torch-free
client. It's now lazy (PEP 562 `__getattr__`): `from lenz import Frame` still
works, but the import only happens when a heavy name is actually accessed. Without
this the client paid the full import and the daemon bought nothing.

## Results

Branin, opt build, single-threaded, warm steady-state (N=6, `suggest`/`submit`):

| | process-per-call (today) | warm daemon (new) | speedup |
|---|---|---|---|
| per-call latency | 6.82 s | 1.35 s | **5.0x** |
| projected per 50-eval study (~96 calls) | ~10.9 min | ~2.3 min | **~4.7x** |

The residual **1.35s per call is Python/PAR process startup**, not torch — the
client still launches a fresh interpreter per call. Removing that too (a
persistent client, or an in-process transport) is the next ceiling; it's a bigger
change for a smaller remaining win.

## Operational notes

- **Thread oversubscription.** N parallel studies × torch grabbing all cores will
  thrash. When running many Sara studies at once, cap threads per server
  (`OMP_NUM_THREADS` / `torch.set_num_threads`). The old process-per-call model
  hid this because processes were short-lived; warm servers make it real.
- **Sockets & locks** live in `/tmp/lenz-<uid>/`. A leftover `.sock` from a
  crashed server is harmless — the next client treats connection-refused as "no
  server" and respawns; the new server unlinks the stale socket under its lock.
- **Never** blanket-kill with `pkill -f __serve` or `rm -rf /tmp/lenz-<uid>` on a
  shared box — that clobbers other live studies. To stop one study's server, let
  it idle out, or target its specific pid.

## Files

- `src/lenz/adapters/entry.py` — torch-free entry point; routes client vs
  `__serve` mode. The installed `lenz` console script points here.
- `src/lenz/adapters/daemon.py` — socket transport, autostart client, and the
  server loop. Stdlib-only at import time.
- `src/lenz/__init__.py` — lazy (PEP 562) package exports.
- `tests/test_daemon.py` — transport round-trip, warm client path, two-study
  isolation, crash-isolation, idle-timeout cleanup, and the in-process fallback.
