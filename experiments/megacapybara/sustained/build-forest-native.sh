#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
cd "$root"
exec 9>/tmp/radiance-gpu-experiments.lock
flock -n 9
cmake -S . -B build/sustained-150/forest-integration -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 \
  -DRAD_HIPCC=/opt/rocm/core-10.0/bin/hipcc \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm/core-10.0 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.0/lib/llvm/bin/clang++ \
  -DRAD_HIP_RUNTIME=/opt/rocm/core-10.0/lib/libamdhip64.so \
  -DRAD_HSA_RUNTIME=/opt/rocm/core-10.0/lib/libhsa-runtime64.so \
  -DRAD_WITH_FFMPEG=OFF -DRAD_BUILD_TESTS=ON
cmake --build build/sustained-150/forest-integration \
  --target radiance qwen35_fp8 libr4d libref spechub -j4
c++ -O2 -std=c++20 -pthread -Ivendor/cpp-httplib -Ivendor \
  experiments/megacapybara/sustained/runner.cpp vendor/cpp-httplib/httplib.cpp \
  -lcrypto -o build/sustained-150/forest-runner
