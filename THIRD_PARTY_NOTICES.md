# Third-party software

The Python dependencies in `pyproject.toml` are installed separately under
their respective licenses.

| Package | Role | License (distribution metadata) |
|---|---|---|
| [PyTorch](https://github.com/pytorch/pytorch) | lenz runtime | BSD-style; wheel metadata lists Apache-2.0, BSD-2/3-Clause, BSL-1.0, ISC, MIT, Zlib components |
| [BoTorch](https://github.com/pytorch/botorch) | lenz runtime | MIT |
| [GPyTorch](https://github.com/cornellius-gp/gpytorch) / linear_operator | lenz runtime | MIT |
| SciPy and NumPy | numerical routines used by the optimizer | BSD-3-Clause, with bundled components listed in their respective notices |

## Pi

[Pi](https://pi.dev) (`@earendil-works/pi-coding-agent`, MIT) is installed
separately with npm for use with the SARA launcher. Each model provider's terms
apply when the user configures that provider.
