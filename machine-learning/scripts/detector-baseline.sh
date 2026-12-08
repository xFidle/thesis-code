#!/usr/bin/env bash
set -euo pipefail

config=${1:-configs/detector/baseline.yaml}
output=${2:-results/detector}
overwrite=${3:-}

base="$output/baseline"

[[ -d "$base" && -z "$overwrite" ]] && exit 0
mkdir -p "$base/logs"
uv run detector baseline "$config" "$base" -lf "$base/logs/baseline.log"
