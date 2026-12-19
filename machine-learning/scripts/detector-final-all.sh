#!/usr/bin/env bash
set -euo pipefail

configs=${1:-configs/detector/final-experiments}
output=${2:-results/detector}
overwrite=${3:-}

base="$output/final"
mkdir -p "$base/logs"

for cfg in "$configs"/*.yaml; do
    name="$(basename "$cfg" .yaml)"
    [[ -d "$base/$name" && -z "$overwrite" ]] && continue
    mkdir -p "$base/$name"
    uv run detector test "$cfg" "$output/selection/$name" "$base/$name" -lf "$base/logs/$name.log"
done
