#!/usr/bin/env bash
set -euo pipefail

runs=${1:-results/detector/selection}
overwrite=${2:-}

for run in "$runs"/*/; do
    dir="${run%*/}"
    name="${dir##*/}"
    [[ "$name" == "logs" ]] && continue
    [[ -d "$dir/inspection" && -z "$overwrite" ]] && continue
    mkdir -p "$dir/inspection"
    uv run detector inspect "$dir" "$dir/inspection" -lf "$runs/logs/$name-inspect.log"
done
