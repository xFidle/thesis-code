#!/usr/bin/bash
set -euo pipefail

runs=${1:-results/detector/final}
overwrite=${2:-}
suffixes=(.onnx .tflite)

suffix_args=()
for suffix in "${suffixes[@]}"; do
    suffix_args+=(-s "$suffix")
done

for run in "$runs"/*/; do
    dir="${run%*/}"
    [[ "${dir##*/}" == "logs" ]] && continue
    [[ -d "$dir/evaluation" && -z "$overwrite" ]] && continue
    mkdir -p "$dir/evaluation"
    uv run detector evaluate "$dir" "$dir/evaluation" "${suffix_args[@]}"
done
