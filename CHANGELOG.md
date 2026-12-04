# Changelog

## Unreleased

- Extract Lenz into a standalone Python distribution.
- Preserve the Python interface, CLI command registry, JSON state format, and
  warm-daemon behavior.
- Add portable non-Unix fallback behavior and packaged Sara resources for Pi.

- Add the `sara-bench` experiment harness under `experiments/`: benchmark
  problems, warm oracle and ledger, SARA and JAHS runners, the paper's versioned
  prompt pairs, a bubblewrap information boundary, socket-only agent clients,
  and a generator for the JAHS runtime-history inputs.

- Reject malformed trial configurations before mutating state; share validation with startup data.
- Update reaction and discrete-grid test fixtures, and seed the stochastic qMES batch test.
- Include contributor and third-party notices in the source distribution.
- Resolve the selected Pi launcher before entering isolation, avoiding fallback to a different system installation.
