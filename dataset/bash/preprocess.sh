#!/usr/bin/bash
set -euo pipefail

blender --background --python ./scripts/preprocess.py >/dev/null
BLENDER_PID=$!

cleanup() {
    kill -KILL "$BLENDER_PID" 2>/dev/null || true
}

trap cleanup EXIT INT TERM
wait "$BLENDER_PID"
