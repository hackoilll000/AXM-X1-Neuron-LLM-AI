#!/usr/bin/env bash
set -euo pipefail

# AXM-AI v1.0.0 — Host Native Build Script (requires axmc + gcc/clang)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/out"

if ! command -v axmc >/dev/null 2>&1; then
  echo "ERROR: 'axmc' compiler not found on PATH."
  echo "Install AXM-LANG compiler on your host machine to emit native C11 and compile <1 MB axm-ai binary."
  exit 1
fi

CC="${CC:-cc}"
axmc "$ROOT/src/main.axm" --emit c11 -o "$ROOT/out/axm_ai.c"
"$CC" -O3 -std=c11 -march=native -ffunction-sections -fdata-sections \
  "$ROOT/out/axm_ai.c" -lm -lpthread -Wl,--gc-sections -s \
  -o "$ROOT/out/axm-ai"

ls -lh "$ROOT/out/axm-ai"
if command -v readelf >/dev/null 2>&1; then
  readelf -d "$ROOT/out/axm-ai" | grep NEEDED
fi
