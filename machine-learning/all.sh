#!/usr/bin/bash
set -euo pipefail

./scripts/detector-baseline.sh
./scripts/detector-selection-all.sh
./scripts/detector-final-all.sh
./scripts/detector-evaluate-all.sh

mkdir -p results/detector/baseline/evaluation
uv run detector evaluate results/detector/baseline results/detector/baseline/evaluation -s .tflite -lf results/detector/baseline/logs/evaluate.log
