#!/usr/bin/bash

runs=${1:-results/detector/final}
device=${2:-cpu}
overwrite=${3:-}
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
    uv run detector evaluate "$dir" "$dir/evaluation" "${suffix_args[@]}" -d "$device"
done
