#!/usr/bin/env bash
# Build the standard engine and plugins together; no experimental overlay plugins.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
build_dir=${1:-build/native-main}
rocm_root=${ROCM_PATH:-/opt/rocm/core-10.0}
exec 9>/tmp/radiance-gpu-experiments.lock
flock -n 9
cmake -S . -B "$build_dir" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 \
  -DRAD_HIPCC="$rocm_root/bin/hipcc" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$rocm_root" \
  -DCMAKE_HIP_COMPILER="$rocm_root/lib/llvm/bin/clang++" \
  -DRAD_HIP_RUNTIME="$rocm_root/lib/libamdhip64.so" \
  -DRAD_HSA_RUNTIME="$rocm_root/lib/libhsa-runtime64.so" \
  -DRAD_WITH_FFMPEG=ON -DRAD_BUILD_TESTS=ON
cmake --build "$build_dir" --target radiance qwen35_fp8 libr4d libref spechub rad-dflash-bench -j4
