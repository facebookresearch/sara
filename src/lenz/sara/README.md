# Run Sara with Pi

Sara is an optional Pi setup for driving Lenz as an optimization agent. Lenz
does not depend on Pi; Pi calls the installed `lenz` command through its Bash
tool.

## Install Pi

Follow the public Pi Quickstart:

<https://pi.dev/docs/quickstart>

The upstream package can be installed with:

```bash
npm install -g --ignore-scripts @earendil-works/pi-coding-agent
```

Configure one of Pi's supported model providers as described in that guide, then
verify the installation with `pi --version`.

## Install this checkout

From the Lenz repository root:

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
lenz --version
```

## Start Sara

Point Pi at the two checked-in prompt files. From the repository root:

```bash
export LENZ_SARA_DIR="$PWD/src/lenz/sara"
export PI_MODEL="anthropic/claude-sonnet-4-6"

pi \
  --model "$PI_MODEL" \
  --thinking high \
  --tools read,bash \
  --system-prompt "$(cat "$LENZ_SARA_DIR/SYSTEM.md")" \
  --append-system-prompt "$(cat "$LENZ_SARA_DIR/LENZ_REFERENCE.md")"
```

Run Pi from a fresh working directory for each study because Lenz writes the
study state there. The ready-to-paste prompts under `scenarios/` use packaged
Python modules for their synthetic experiments and contain no checkout-specific
paths.

Pi's Bash tool can execute arbitrary commands. Use an isolated working directory,
avoid exposing credentials, and review any real experiment command before giving
it to the agent.
