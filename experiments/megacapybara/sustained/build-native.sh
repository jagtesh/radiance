#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
cd "$root"
exec 9>/tmp/radiance-gpu-experiments.lock
flock -n 9
# Build only an isolated bundle. Never invoke this while a process uses this
# directory, and keep compilation separate from throughput measurement.
cmake -S . -B build/sustained-150/native -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 \
  -DRAD_HIPCC=/opt/rocm/core-10.0/bin/hipcc \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm/core-10.0 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.0/lib/llvm/bin/clang++ \
  -DRAD_HIP_RUNTIME=/opt/rocm/core-10.0/lib/libamdhip64.so \
  -DRAD_HSA_RUNTIME=/opt/rocm/core-10.0/lib/libhsa-runtime64.so \
  -DRAD_WITH_FFMPEG=OFF -DRAD_BUILD_TESTS=ON
cmake --build build/sustained-150/native \
  --target radiance qwen35_fp8 libr4d libref spechub -j 4
/opt/rocm/core-10.0/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1201 \
  -fPIC -shared -DMC_BLOCK_VERIFY=1 -DMC_FULL_SUPPORT=1 \
  -Iabi -Ilibr4d -Iplugin/spechub \
  experiments/megacapybara/mcproto/kernels.hip \
  experiments/megacapybara/mcproto/block_verify.hip \
  experiments/megacapybara/mcproto/exports.cpp plugin/spechub/spechub.cpp \
  -ldl -o build/sustained-150/native/radiance_home/kernels/mcblock.so
c++ -O2 -std=c++20 -pthread -Ivendor/cpp-httplib -Ivendor \
  experiments/megacapybara/sustained/runner.cpp vendor/cpp-httplib/httplib.cpp \
  -lcrypto -o build/sustained-150/runner-v2
