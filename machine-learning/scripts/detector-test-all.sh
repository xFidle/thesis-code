#!/usr/bin/env bash
set -euo pipefail

output=${1:-results/detector}
overwrite=${2:-}

selection="$output/selection"
base="$output/test"
mkdir -p "$base/logs"

for run in "$selection"/*/; do
    name="$(basename "$run")"
    [[ -f "$run/config.yaml" ]] || continue
    [[ -d "$base/$name" && -z "$overwrite" ]] && continue
    mkdir -p "$base/$name"
    uv run detector test "$run" "$base/$name" -lf "$base/logs/$name.log"
done
