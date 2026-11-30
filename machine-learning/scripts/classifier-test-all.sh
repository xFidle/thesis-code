#!/usr/bin/bash

configs=${1:-configs/classifier/testing-experiments}
output=${2:-results/classifier}
overwrite=${3:-}

base="$output/testing"
mkdir -p "$base/logs"

for cfg in "$configs"/*.yaml; do
    name="$(basename "$cfg" .yaml)"
    [[ -d "$base/$name" && -z "$overwrite" ]] && continue
    mkdir -p "$base/$name"
    uv run classifier test "$cfg" "$base/$name" -lf "$base/logs/$name.log"
done
