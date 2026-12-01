#!/usr/bin/env bash
set -euo pipefail

img=${1:-dataset/test/4475/0002.jpg}
configs=${2:-configs/classifier/experiments}
output=${3:-results/classifier}
overwrite=${4:-}

declare -A checkpoints

base="$output/benchmark"
for cfg in "$configs"/*.yaml; do
    ch="$(yq '.model.backbone.checkpoint' "$cfg")"
    safe_ch="${ch//\//-}"
    [[ -v checkpoints[$ch] ]] && continue
    [[ -d "$base/$safe_ch" && -z "$overwrite" ]] && continue
    uv run classifier benchmark "$img" "$cfg" "$base/$safe_ch"
    checkpoints[ch]=1
done
