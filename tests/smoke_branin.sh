#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: CC-BY-NC-4.0

set -euo pipefail

study_dir=$(mktemp -d)
trap 'rm -rf -- "$study_dir"' EXIT
budget=6
export LENZ_DAEMON_IDLE=5

run_lenz() {
  lenz "$@" --state "$study_dir/state.json" |
    jq -ce 'if .ok then .result else error(.error) end'
}

run_lenz create --seed 42 --acqf lognei --objectives '{"y":"minimize"}' \
  --space '{"x1":{"kind":"range","lower":-5,"upper":10},"x2":{"kind":"range","lower":0,"upper":15}}' >/dev/null

for ((i = 0; i < budget; i++)); do
  suggestion=$(run_lenz suggest | jq -ce '.[0]')
  config=$(jq -ce '.config' <<<"$suggestion")
  run_lenz submit --config "$config" >/dev/null
  metrics=$(python -m lenz.sara.experiments.evaluate "$config")
  printf '%s\n' "$metrics" >> "$study_dir/measured.jsonl"
  run_lenz observe --config "$config" --metrics "$metrics" >/dev/null
  printf 'Trial %d (%s): %s -> %s\n' "$((i + 1))" "$(jq -r '.acqf' <<<"$suggestion")" "$config" "$metrics"
done

# Catch a run that stayed in the Sobol warm-up for its entire budget.
jq -e 'if .acqf == "lognei" and (.acquisition_values.lognei | isfinite)
       then true else error("expected a model-guided LogNEI suggestion") end' <<<"$suggestion" >/dev/null

incumbent=$(run_lenz incumbent)
run_lenz trials | jq -e --argjson budget "$budget" --argjson incumbent "$incumbent" \
  --slurpfile measured "$study_dir/measured.jsonl" '
  if length == $budget and all(.[]; .status == "observed")
     and map(.metrics) == $measured and all($measured[]; .y | isfinite)
     and any(.[]; . == $incumbent)
     and $incumbent.metrics.y == ($measured | map(.y) | min)
  then $incumbent
  else error("Branin trial log or incumbent disagrees with the measured evaluations")
  end'
