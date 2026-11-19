#!/usr/bin/env bash
set -euo pipefail

experiments=${1:-results}
overwrite=${2:-}

for run in "$experiments"/*/; do
    run=${run%/}
    [[ -f "$run/config.yaml" && -f "$run/model.pt" && -f "$run/details.json" ]] || continue
    out="$run/embeddings"
    mkdir -p "$out"

    [[ -f "$out/all.png" && -z "$overwrite" ]] || uv run classifier visualize "$run" -o "$out/all.png"
    [[ -f $out/confused.png && -z $overwrite ]] || uv run classifier visualize "$run" --confused -o "$out/confused.png"

    while read -r t p <&3; do
        file="$out/${t}_vs_${p}.png"
        [[ -f "$file" && -z "$overwrite" ]] || uv run classifier visualize "$run" -cl "$t" -cl "$p" -o "$file"
    done 3< <(jq -r '(.final // ."1") | last | .confused[] | "\(.true) \(.predicted)"' "$run/details.json")
done
