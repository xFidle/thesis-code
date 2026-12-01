#!/usr/bin/bash

runs=${1:-results/classifier/testing}
overwrite=${2:-}

for run in "$runs"/*/; do
    dir="${run%*/}"
    [[ "${dir##*/}" == "logs" ]] && continue
    [[ -d "$dir/gallery" && -z "$overwrite" ]] && continue
    mkdir -p "$dir/gallery"
    uv run classifier gallery "$dir" "$dir/gallery"
done
