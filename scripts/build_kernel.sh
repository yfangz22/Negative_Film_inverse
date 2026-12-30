#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/kernel.so}"
CXX="${CXX:-g++}"
"$CXX" -O3 -fopenmp -shared -fPIC -std=c++17 -ffp-contract=off \
    "$ROOT/v5_pipeline/kernel.cpp" -o "$OUT"
echo "Built $OUT"
echo "Enable with: export V5_KERNEL=\"$OUT\""
