#!/usr/bin/bash
set -euo pipefail

config=${1:-configs/detector/baseline.yaml}
output=${2:-results/detector}
overwrite=${3:-}

base="$output/baseline"
mkdir -p "$base/logs"

[[ -d "$base" && -z "$overwrite" ]] && exit
mkdir -p "$base"
uv run detector baseline "$config" "$base" -lf "$base/logs/baseline.log"
