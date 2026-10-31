#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
cd "$root"
exec 9>/tmp/radiance-gpu-experiments.lock
if [[ ${1:-} == --wait && $# == 1 ]]; then
  flock 9
elif [[ $# == 0 ]]; then
  flock -n 9
else
  echo 'usage: build-route-diagnostic.sh [--wait]' >&2
  exit 2
fi
# Native completion tracing is deliberately compiled out of Release. This
# executable is diagnostic only and uses the separately pinned ABI-28 plugins.
cmake -S . -B build/sustained-150/route-diagnostic -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DRAD_ENABLE_NATIVE_TRACE=ON \
  -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 \
  -DRAD_HIPCC=/opt/rocm/core-10.0/bin/hipcc \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm/core-10.0 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.0/lib/llvm/bin/clang++ \
  -DRAD_HIP_RUNTIME=/opt/rocm/core-10.0/lib/libamdhip64.so \
  -DRAD_HSA_RUNTIME=/opt/rocm/core-10.0/lib/libhsa-runtime64.so \
  -DRAD_WITH_FFMPEG=OFF -DRAD_BUILD_TESTS=OFF
cmake --build build/sustained-150/route-diagnostic --target radiance -j 4
