# Reproducing the SARA experiments

The `experiments/` directory is a separate distribution, **`sara-bench`**
(import name `lenz_bench`). It contains the benchmark problems, the warm oracle
and its evaluation ledger, the SARA and JAHS runners, the paper's versioned
prompt pairs, a bubblewrap information boundary, and a generator for the JAHS
runtime-history inputs. Baseline implementations, archived results, agent traces,
datasets and surrogate models are **not** included.

Running SARA requires an LLM provider supported by Pi and is billed by that
provider. Every full recipe below launches one agent session per seed and arm.

## 1. Install

You need Python ≥ 3.12, Node ≥ 22.19 for Pi, and bubblewrap (`bwrap`) for
the default information boundary (`apt install bubblewrap`, `dnf install
bubblewrap`). Use two virtual environments: one for the harness, and one
containing only lenz, which is the only Python environment the agent can see.

```bash
git clone https://github.com/facebookresearch/sara.git && cd sara

python3.12 -m venv .venv-bench               # harness: lenz + sara-bench + Ax
.venv-bench/bin/pip install . ./experiments

python3.12 -m venv .venv-agent               # agent: lenz only
.venv-agent/bin/pip install .

npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.5.2
export ANTHROPIC_API_KEY=...                 # or another provider Pi supports
export LENZ_BENCH_ROOT="$PWD/lenz-bench-runs"   # outputs; default ~/lenz_bench
```

`experiments/constraints-tested.txt` pins the exact versions validated for this
release (see §6). To use them, add `-c experiments/constraints-tested.txt
--extra-index-url https://download.pytorch.org/whl/cpu` to both `pip install`
commands; the CPU-only torch build is pinned.

## 2. Information boundary

The paper's questions depend on what the agent can see. The agent is told only
the task text. It evaluates candidates through `./evaluate` (or `./train` for
JAHS) and must not have access to the problem's identity, its optimum, or the
evaluator.

- **`--isolation bwrap` (default).** Pi and every bash command it runs execute
  in a namespace. The namespace sees read-only system directories, the run
  workspace at `/workspace`, the agent environment, the Pi/node installation,
  and a fresh empty `$HOME`. The workspace holds the task, a socket-only client
  and the oracle socket. The host keeps the evaluator, the token metadata, the
  oracle ledger, all results and this repository; none are mounted. The runner
  refuses an agent environment in which `lenz_bench` or `ax` is importable, and
  fails if `bwrap` is missing. Network is shared so Pi can reach the provider.
  Credentials reach Pi only through the environment variables you export.
  This ports the boundary used for the rebuttal matched-context and JAHS
  cohorts, minus the Meta-internal launcher, gateway and credential handling.
- **`--isolation none`.** This is the original native runner. The sandbox is
  an opaque token directory, but nothing stops a bash-capable agent from
  reading sibling directories, the oracle executable or the installed sources.
  Use it only to reproduce runs made that way.

In both modes, Pi runs with `--no-context-files --no-extensions --no-mcp
--no-skills --no-prompt-templates` and stdin from `/dev/null`. Public Pi
otherwise loads built-in extensions such as MCP and codemode that were not
part of the evaluated tool surface. Evaluate-only variants still load their
explicit `-e` extension.

**Evaluation ledger.** Each `./evaluate` call atomically reserves the next
evaluation id against the budget. The oracle then evaluates and appends the
configuration and result to an fsynced JSONL ledger before replying. Failed
evaluations consume budget and are recorded as `failed`. The run log is built
only from this oracle-owned ledger, truncated at the budget, never from the
agent's own Lenz state. Seeds reach Lenz as `LENZ_SEED`, which seeds the Sobol
warm-up.

## 3. Prompt pairs and recipe versions

Prompt pairs are package data under `lenz_bench/sara_variants/`. Runs record a
`prompt_hash`.

| Variant | Recorded hash | Used by |
|---|---|---|
| `v10_5` | `6a66b32fce72` (sara_runner: sha1 of SYSTEM + NUL + REFERENCE) | ICLR 2027 submission SARA results and the rebuttal LCBench cohort |
| `v10_5_nodiagnostics` | `7831c181c971` (JAHS runner: sha256 of the same) | archived JAHS cost-aware cohorts |

The generic prompt shipped with `lenz-sara` (`src/lenz/sara/SYSTEM.md`) is a
different, later prompt. It is not a paper recipe.

**Paper versions are distinct.** Do not mix them.

- **arXiv v1 (July 2026).** That version used earlier prompts, an earlier
  Lenz backend, the earlier chemistry definition (registered here as the
  `*_yield_old` problems) and a DTLZ2 placeholder. Its exact prompt variant and
  backend snapshot are **not** part of this release, so no arXiv-v1
  reproduction recipe is provided.
- **ICLR 2027 submission.** Variant `v10_5`, the current problem definitions,
  and the JAHS study. Recipes A and C.
- **Rebuttal additions.** These use the same prompts, the canonical LCBench
  feature order and the bubblewrap boundary. Recipe B.

## 4. Recipes

All recipes use `anthropic/claude-opus-4-8` with `--thinking high` and seeds
0–9, unless the paper section says otherwise. Budgets default to each
problem's `num_trials`. List them with:

```bash
.venv-bench/bin/python -c "from lenz_bench.registry import build_registry as b; [print(k, p.num_trials) for k, p in sorted(b().items())]"
```

**Smoke test (not a paper result):**

```bash
.venv-bench/bin/lenz-bench-sara --agent-env .venv-agent \
  --model anthropic/claude-opus-4-8 --problem branin --arm prior --seed 0 --budget 5
```

**A. ICLR-submission SARA runs (synthetic, LCBench, reaction yield).**
`--arm prior` exposes real names and ranges plus inline context. `--arm
noprior` exposes an anonymous unit cube.

```bash
for seed in $(seq 0 9); do for arm in prior noprior; do
  .venv-bench/bin/lenz-bench-sara --isolation none \
    --model anthropic/claude-opus-4-8 --thinking high --variant v10_5 \
    --problem lcbench_covertype --arm "$arm" --seed "$seed"
done; done
```

`--isolation none` mirrors how these runs appear to have been produced. The
selected runner contains no namespace code, and the namespace was added later
by the rebuttal overlays. This is an inference from the sources, not a recorded
fact; the authors should confirm it. The LCBench evaluator caveat in §6 applies.

**B. Rebuttal matched-context LCBench cohort.** `lcbench_covertype` and
`lcbench_dionis`, both arms, seeds 0–9, budget 80, noiseless, `v10_5`, with the
canonical feature order and the default bubblewrap boundary:

```bash
.venv-bench/bin/lenz-bench-sara --agent-env .venv-agent \
  --model anthropic/claude-opus-4-8 --thinking high --variant v10_5 \
  --problem lcbench_dionis --arm noprior --seed 0
```

**C. JAHS-Bench-201 cost-aware study.** First prepare the external JAHS
environment and data, then regenerate the runtime histories:

```bash
uv venv --python 3.9 jahs-env
uv pip install --python jahs-env/bin/python jahs-bench==1.1.0 ConfigSpace==0.4.21 \
  joblib==1.1.1 numpy==1.23.5 pandas==1.3.5 scikit-learn==1.0.2 scipy==1.13.1 xgboost==1.5.2
jahs-env/bin/python -m jahs_bench.download --target surrogates --save_dir jahs-data
sha256sum jahs-data/assembled_surrogates.tar   # bca7e3e82dadab24a3109c760778de0b93d8f550d7ae8696e9639504610ca232

export LENZ_JAHS_PYTHON="$PWD/jahs-env/bin/python" LENZ_JAHS_DATA="$PWD/jahs-data"
export LENZ_JAHS_RUNTIME_HISTORY="$PWD/jahs-history"
.venv-bench/bin/lenz-bench-jahs-history --task cifar10 --task fashion_mnist \
  --task colorectal_histology --out "$LENZ_JAHS_RUNTIME_HISTORY"
```

The histories are the first 128 points of a scrambled scipy Sobol sequence
(seed 0) mapped onto the search space, labelled with the surrogate's epoch-200
runtime. Then run, with the archived settings (4 workers, 48-hour simulated
deadline, at most 80 launches, 200 epochs):

```bash
.venv-bench/bin/lenz-bench-jahs-sara --agent-env .venv-agent \
  --model anthropic/claude-opus-4-8 --thinking high \
  --workers 4 --deadline-seconds 172800 --max-launches 80 \
  --task cifar10 --cost-visibility surrogate --seed 0
```

The default prompt directory is the packaged `v10_5_nodiagnostics`.
Arms recorded in the archived cohorts:

- Headline CIFAR-10 full system: `--cost-visibility surrogate`, source context, all signals.
- Breadth (three tasks): `--cost-visibility hidden`, source context, all signals.
- Equal-information rebuttal arm: `--cost-visibility hidden --task-context parameters_only --feedback-metrics objective_runtime`.

The runner's `--deadline-seconds` default is 360000; pass 172800 for these
recipes.

**Outputs** go to `$LENZ_BENCH_ROOT/runs/<variant>/`: run logs (`*.json`), Pi
traces (`traces/`), the oracle ledger (`oracle_logs/` or `ledgers/`), Lenz
operation logs (`oplogs/`) and, for JAHS, summaries.

## 5. Optional information treatments

`--reference-bundle turbo-paper` stages a reference paper into
`./references`. The paper is not distributed. Obtain Eriksson et al. (2019),
*Scalable Global Optimization via Local Bayesian Optimization*. Place it at
`$LENZ_BENCH_RESOURCES/turbo/scalable_global_optimization_via_local_bayesian_optimization.pdf`,
and check that the run log's `reference_hashes` records the file you intended.
The file used internally had SHA-256
`9b46c27a272b9ee5f1531af35acab990f09eb7eb88d88ee8d311f2cc6c4b4402`.

## 6. What has been validated

Everything below was checked on a Linux x86_64 host with Python 3.12, CPU
only and 1–2 threads. Dependencies were installed from public PyPI wheels and
the PyTorch CPU index; no internal build was used.

**Passed:**

- Wheel and sdist build for both distributions. All tests ran against the
  installed wheels, from outside the source tree.
- Updated lenz wheel: 493 tests passed under `constraints-tested.txt`.
  Before the validation fix, 490 tests also passed with latest resolvable
  dependencies (torch 2.15.0+cpu, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1).
- `examples/branin.py`: two runs produced byte-identical output.
- `sara-bench` tests, one process per file: 85 passed and two JAHS
  runtime-history tests skipped without externally supplied inputs. The stale
  reaction fixture now uses the current definition. Checks cover the oracle, warm server, budget,
  ledger, metrics, problems, LCBench encoding, JAHS training service and task
  contract, the prompt-hash identities, the namespace argv and agent-environment
  refusal, and a real `./evaluate` round trip through the socket-only client.
- **JAHS runtime histories.** `lenz-bench-jahs-history` regenerated all three
  histories (CIFAR-10, Fashion-MNIST, Colorectal Histology) **byte-identically**
  to the files the archived runs used, from the v1.1.0 surrogates. The surrogate
  archive SHA-256 matched the value given in §4.
- **LCBench determinism.** With the declared-order fit, the fitted evaluator
  and predictions are identical under `PYTHONHASHSEED=0` and `1`. For both
  datasets, the rendered prior and no-prior task texts equal the archived task
  prompts byte for byte. On 1599 archived points per dataset, prior and
  no-prior encodings give identical values (maximum difference 0.0).

**Known differences from the archived internal runs:**

- **LCBench forest values differ.** The public install reproduces the training
  data, feature order, transformed inputs and tree sizes exactly. The fitted
  random-forest splits differ, however, from the internal scikit-learn 1.6.1
  build used for the paper and rebuttal, and also between public scikit-learn
  1.6.1 and 1.9.1. On the archived points, public predictions differ from the
  archived oracle values by up to 1.3 percentage points (covertype) and 3.6
  percentage points (dionis). That holds even where the archived run had the
  canonical feature order. Archived ICLR-submission LCBench runs also used
  process-dependent feature orders. **LCBench numbers from this release are
  therefore a separate evaluator instance and are not point-for-point
  comparable with the paper's numbers.** Under `constraints-tested.txt` the
  public evaluator fingerprints (SHA-256 of the scaler parameters and all tree
  arrays) are covertype
  `7522209fdb855cdc3bf183de9b9740b8c356efa46fb2a41f5174a50a3d021290` and dionis
  `d3112d19436e736fd0aefaada9f0a48a4945735418eddd1f489601138a4e5958`.
  `tests/test_public_port.py` checks them when the data is downloaded.

**Not validated:**

- **Live provider integration remains unverified.** Public Pi has not completed
  a live LLM run: no working public-provider credential is available in the
  validation environment. The actual bubblewrap namespace did pass a
  deterministic stand-in-agent smoke: three oracle evaluations were recorded,
  a fourth was refused, and the benchmark package, source checkout and Drive
  mount were inaccessible. This validates the boundary and oracle transport,
  not the public Pi/model integration.
- **Upstream data hashes.** The LCBench parquet files used for validation had
  SHA-256 `bff391ce…2737` and `c0e2fed4…798d` (covertype metrics and config)
  and `861793ff…d404` and `c0e2fed4…798d` (dionis). These were not
  re-downloaded from the current upstream for this check. Ax fetches the
  `main` branch, which can change.
- **arXiv-v1 recipe.** Not provided (§3).

The LCBenchLite file hashes in full:

```text
bff391ce147f37edabc626ba5285540ea5f8fe8c7ed1d602b4ab82c35a222737  LCBenchLite/covertype/metrics.parquet.gzip
c0e2fed463a7606daa20fed220636c3976defcdbc3fb9b857d799f40e90d798d  LCBenchLite/covertype/config.parquet.gzip
861793ffe31000912e01d3aa8e41c4b25880e1180c99688c4d7bf504a873d404  LCBenchLite/dionis/metrics.parquet.gzip
c0e2fed463a7606daa20fed220636c3976defcdbc3fb9b857d799f40e90d798d  LCBenchLite/dionis/config.parquet.gzip
```

## Release validation changes

The release candidate rejects malformed submissions before adding a trial:
configurations must contain exactly the declared parameters, with finite,
in-domain values and valid discrete levels. The same checks cover model-only
startup data. Narrowing the acquisition search box does not invalidate points
elsewhere in the original domain. Historical results and frozen experiment
runtimes are unchanged; this validation is a release-candidate fix.

The isolated launcher resolves the selected Pi executable before entering the
namespace, preventing fallback to a different Pi installation when the original
launcher is a symlink outside the mounted package directory.
