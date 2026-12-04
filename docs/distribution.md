# Installation and distribution

The repository, Python package, and command use different naming layers:

| Layer | Name |
|---|---|
| Repository | `lenz` |
| Python distribution | `botorch-lenz` |
| Python import | `lenz` |
| Command | `lenz` |
| Pi launcher | `lenz-sara` |

The distribution name only matters to package indexes and installers. The
`lenz` name is already occupied on PyPI, so a future public release would use
`botorch-lenz` without changing Python imports or shell commands.

## Development checkout

```bash
git clone https://github.com/OWNER/lenz.git
cd lenz
uv sync --extra dev
uv run lenz --help
```

`uv sync` installs the checkout in editable mode, so source changes are visible
immediately.

## Local tool installation

After cloning, install the command into uv's isolated tool environment:

```bash
uv tool install .
```

For an arbitrary local path:

```bash
uv tool install /path/to/lenz
```

## Direct Git installation

Once the repository is hosted, users can skip the manual clone:

```bash
uv tool install git+https://github.com/OWNER/lenz.git
```

Python projects can likewise depend directly on the repository:

```bash
uv add git+https://github.com/OWNER/lenz.git
```

Tags provide reproducible installations without a package index:

```bash
uv tool install git+https://github.com/OWNER/lenz.git@v0.1.0
```

## Optional package-index publication

If publishing later becomes possible:

```bash
uv build
uv publish
```

Users would then install the same artifact with:

```bash
uv tool install botorch-lenz
uv add botorch-lenz
```

Before publication, verify the wheel in a clean environment and complete the
required ownership, licensing, and open-source review. Publishing changes the
distribution route, not the Lenz interface or implementation.
