# Contributing

Create the development environment and run the checks with:

```bash
uv sync --extra dev
uv run ufmt check src tests examples
uv run flake8 src tests examples
uv run pytest
uv build
```

Keep the Python and CLI interfaces backward compatible unless a change is
explicitly documented. The package version, CLI schema version, and persisted
state schema version are independent contracts.

Do not add experiment execution, credentials, schedulers, or provider-specific
infrastructure to the optimizer. Those belong outside Lenz and communicate by
passing configurations in and metrics back.

The SARA experiment harness under `experiments/` is a separate distribution
(`sara-bench`). Test it against an installed copy, one test file per process:

```bash
python -m pip install . ./experiments pytest
for f in experiments/tests/test_*.py experiments/tests/jahs/test_*.py; do
  python -m pytest -q "$f" || exit 1
done
```

Changes to evaluators, budgets, seeds, prompts or task text change the
experiment definition. Version them explicitly (for example as a new prompt
variant) instead of editing a recipe that existing results refer to.

## Pull Requests

We actively welcome your pull requests.

1. Fork the repo and create your branch from `main`.
2. If you've added code that should be tested, add tests.
3. If you've changed APIs, update the documentation.
4. Ensure the test suite passes.
5. Make sure your code lints.
6. If you haven't already, complete the Contributor License Agreement ("CLA").

## Contributor License Agreement ("CLA")

In order to accept your pull request, we need you to submit a CLA. You only need
to do this once to work on any of Meta's open source projects.

Complete your CLA here: <https://code.facebook.com/cla>

## Issues

We use GitHub issues to track public bugs. Please ensure your description is
clear and has sufficient instructions to be able to reproduce the issue.

Meta has a [bounty program](https://bugbounty.meta.com/) for the safe
disclosure of security bugs. In those cases, please go through the process
outlined on that page and do not file a public issue.

## License

By contributing to this project, you agree that your contributions will be
licensed under the LICENSE file in the root directory of this source tree.
