# Third-party software and assets

This repository distributes only its own source, prompts and documentation,
under CC BY-NC 4.0 (see [LICENSE](LICENSE)). It does **not** bundle any
dependency, dataset, surrogate model, model weights or paper. Everything below
is installed or downloaded separately by the user under its own terms.

## Python dependencies

These are declared in `pyproject.toml` and `experiments/pyproject.toml` and
installed by the user's package manager. Licenses below come from the installed
distribution metadata of the tested environment (see
`docs/reproduction.md`). This is not a substitute for reviewing each project's
license.

| Package | Role | License (distribution metadata) |
|---|---|---|
| [PyTorch](https://github.com/pytorch/pytorch) | lenz runtime | BSD-style; wheel metadata lists Apache-2.0, BSD-2/3-Clause, BSL-1.0, ISC, MIT, Zlib components |
| [BoTorch](https://github.com/pytorch/botorch) | lenz runtime | MIT |
| [GPyTorch](https://github.com/cornellius-gp/gpytorch) / linear_operator | lenz runtime | MIT |
| [Ax](https://github.com/facebook/Ax) (`ax-platform`) | benchmark problems and the LCBench evaluator | MIT |
| pandas, scikit-learn, SciPy, NumPy | pulled in by Ax/BoTorch | BSD-3-Clause, with bundled components (NumPy: 0BSD, MIT, Zlib, CC0-1.0; SciPy wheels: see their notices) |
| pyarrow | reading LCBench parquet files | Apache-2.0 |
| pymoo → moocore | pulled in by Ax through `botorch[pymoo]` | pymoo Apache-2.0; **moocore LGPL-2.1-or-later** |

Development and build tools (hatchling, build, pytest) are not runtime
dependencies.

## Agent harness

[Pi](https://pi.dev) (`@earendil-works/pi-coding-agent`, MIT per its npm
metadata; tested version 1.5.2) is installed separately with npm. Its own
dependency tree and the terms of the model provider each user configures apply
to that user. No provider credentials, routes or gateways are included here.
`experiments/src/lenz_bench/pi_extensions/evaluate_only.ts` is our extension
and uses Pi's public extension API.

## Benchmark assets (downloaded by the user, never redistributed)

- **LCBench** (Zimmer, Lindauer and Hutter, 2021). Ax's `LCBenchDataLoader`
  downloads per-dataset parquet files derived from LCBench, from
  `https://raw.githubusercontent.com/ltiao/LCBenchLite/main/<dataset>/`, into
  `~/.cache/ax_benchmark_data`. `docs/reproduction.md` lists the SHA-256 of the
  files used for validation. Please cite LCBench and respect its terms.
- **JAHS-Bench-201** (Bansal et al., 2022). The `jahs-bench` package (MIT) runs
  in a separate Python 3.9 environment. Its surrogate models are downloaded
  with `python -m jahs_bench.download --target surrogates` from the authors'
  v1.1.0 artifact server. The runtime-history inputs used by the cost-aware
  experiments are regenerated locally from those surrogates
  (`lenz-bench-jahs-history`). Please cite JAHS-Bench-201 and respect the terms
  of its artifacts.
- **Synthetic problems** (Branin, Hartmann, Ackley, the reaction-yield family,
  GP sample paths, scaling, etc.) are computed in code. The reaction-yield
  family is synthetic and contains no experimental chemistry data.
- **Reference papers.** The optional `turbo-paper` information treatment
  expects a user-supplied copy of Eriksson et al. (2019), *Scalable Global
  Optimization via Local Bayesian Optimization*. The paper is not included.

## Adapted code

`experiments/src/lenz_bench/lcbench.py` mirrors the LCBench search space from
Ax (`ax/benchmark/problems/surrogate/lcbench/utils.py`, MIT, Meta Platforms,
Inc.). `experiments/src/lenz_bench/problems/lcbench/problem.py` reproduces,
for public Ax 1.3.1, the declared feature order adopted upstream in Ax
("Preserve declared feature order in LCBench surrogates").
