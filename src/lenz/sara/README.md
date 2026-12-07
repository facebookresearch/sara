# Run SARA with Pi

The `sara` command launches Pi with the packaged SARA system prompt and Lenz
reference. Pi calls the installed `lenz` command through its Bash tool.

## Install Pi

Follow the public Pi Quickstart:

<https://pi.dev/docs/quickstart>

The upstream package can be installed with:

```bash
npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.5.2
```

Configure one of Pi's supported model providers as described in that guide, then
verify the installation with `pi --version`.

## Start a study

Follow the [installation instructions](../../../docs/distribution.md), activate
the Python environment, and start SARA from an empty working directory:

```bash
sara --model provider/model --thinking high
```

Substitute a model supported by your provider, or run `sara` to use Pi's default.
Try the [Branin task](scenarios/minimize-branin.md) or supply your own search
space, objectives, evaluation command and budget. SARA saves the study in
`./state.json`. Pi's Bash tool runs commands with your shell permissions.
