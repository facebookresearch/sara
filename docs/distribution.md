# Installation and development

Install the `sara-lenz` distribution from GitHub in a Python 3.12+ virtual
environment. It provides the `lenz` Python package, the `lenz` optimizer CLI,
and the `sara` agent launcher.

```bash
python -m pip install git+https://github.com/facebookresearch/sara.git
```

To pin an installation, append `@<commit-sha>` to the Git URL.

## Development checkout

```bash
git clone https://github.com/facebookresearch/sara.git
cd sara
uv sync --extra dev
uv run pytest
uv build
```

To install the commands into a dedicated tool environment from your checkout:

```bash
uv tool install .
```
