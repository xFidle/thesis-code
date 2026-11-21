#!/usr/bin/env bash
set -euo pipefail

configs=${1:-configs/experiments}
output=${2:-results}
overwrite=${3:-}

base="$output/selection"
mkdir -p "$base/logs"

for cfg in "$configs"/*.yaml; do
    name="$(basename "$cfg" .yaml)"
    [[ -d "$base/$name" && -z "$overwrite" ]] && continue
    mkdir -p "$base/$name"
    uv run classifier train "$cfg" -ou "$base/$name" -lf "$base/logs/$name.log"
done
