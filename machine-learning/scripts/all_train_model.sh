#!/usr/bin/env bash
set -euo pipefail

configs=${1:-configs/experiments}
output=${2:-results}
overwrite=${3:-}

mkdir -p "$output/logs"
for cfg in "$configs"/*.yaml; do
    name=$(basename "$cfg" .yaml)
    [[ -d $output/$name && -z $overwrite ]] && continue
    uv run classifier train "$cfg" -ou "$output" -lf "$output/logs/$name.log"
done
