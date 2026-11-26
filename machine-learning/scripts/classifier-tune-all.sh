#!/usr/bin/env bash
set -euo pipefail

configs=${1:-configs/classifier/tuning-experiments}
output=${2:-results/classifier}
n_trials=${3:-15}
overwrite=${4:-}

base="$output/tuning"
mkdir -p "$base/logs"

for cfg in "$configs"/*.yaml; do
    name="$(basename "$cfg" .yaml)"
    [[ -d "$base/$name" && -z "$overwrite" ]] && continue
    mkdir -p "$base/$name"
    uv run classifier tune "$cfg" "$base/$name" -nt "$n_trials" -st "$base/optuna.db" -lf "$base/logs/$name.log"
done
