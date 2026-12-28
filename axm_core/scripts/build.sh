#!/usr/bin/env bash
set -euo pipefail

# AXM-X1: Neuron v1.0.0 — Host Native Build Script (`axm-x1`, requires axmc + gcc/clang)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/out"

if ! command -v axmc >/dev/null 2>&1; then
  echo "ERROR: 'axmc' compiler not found on PATH."
  echo "Install AXM-LANG compiler on your host machine to emit C11 and compile <1 MB axm-x1 binary."
  exit 1
fi

CC="${CC:-cc}"
axmc "$ROOT/src/main.axm" --emit c11 -o "$ROOT/out/axm_x1.c"
"$CC" -O3 -std=c11 -march=native -ffunction-sections -fdata-sections \
  "$ROOT/out/axm_x1.c" -lm -lpthread -Wl,--gc-sections -s \
  -o "$ROOT/out/axm-x1"

ls -lh "$ROOT/out/axm-x1"
if command -v readelf >/dev/null 2>&1; then
  readelf -d "$ROOT/out/axm-x1" | grep NEEDED
fi
