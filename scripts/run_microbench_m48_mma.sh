#!/bin/sh
# Build (CPU only) and run Wave-8 Step-0 M=4/6/8 microbenchmark under the exclusive GPU lock.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p build
clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation \
    scripts/microbench_m48_mma.mm -o build/microbench_m48_mma
python3 .research/gpu_locked.py ./build/microbench_m48_mma --fixed-probe --bench
python3 scripts/wave8_step0_report.py
