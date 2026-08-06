#!/usr/bin/bash
set -euo pipefail

blender --background --python ./renderer/preprocess.py >/dev/null &
BLENDER_PID=$!

cleanup() {
  [[ -n "${BLENDER_PID:-}" ]] && kill -TERM "$BLENDER_PID" 2>/dev/null || true
}

trap cleanup EXIT INT TERM
wait "$BLENDER_PID"
