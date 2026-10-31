#!/usr/bin/env bash
set -euo pipefail
cd /opt/radiance
dest=${1:?usage: build-native-hip.sh FRESH_BUILD_DIRECTORY}
mkdir "$dest"
dest=$(realpath "$dest")
rocm=/opt/rocm/core-10.0
src=experiments/megacapybara
"$rocm/bin/hipcc" -O3 -std=c++17 --offload-arch=gfx1201 -ffp-contract=off -fPIC -shared \
  "$src/ptx-port/native_gemv.hip" -o "$dest/native-gemv.so"
gcc -shared -fPIC -O2 -Wno-deprecated-declarations -DMC_NATIVE_GEMV_HOOK \
  -I/tmp/mc-unchanged-translators/cuda_cudart-linux-x86_64-13.4.49-archive/include \
  "$src/unchanged-engine-translators/tensor_audit.c" -o "$dest/native-audit.so" -ldl -lpthread -lcrypto
g++ -O2 -std=c++17 -Wno-deprecated-declarations -Ivendor -Ivendor/cpp-httplib \
  "$src/unchanged-engine-translators/native_timing.cpp" vendor/cpp-httplib/httplib.cpp \
  -pthread -lcrypto -o "$dest/native-timing"
cp "$src/ptx-port/native_gemv.hip" "$src/unchanged-engine-translators/native_timing.cpp" "$dest/"
cp "$src/unchanged-engine-translators/native_gemv_adapter.h" "$dest/"
mkdir "$dest/audit-source"
cp "$src/unchanged-engine-translators/"*.{c,h} "$dest/audit-source/"
find "$dest" -type f -print0 | sort -z | xargs -0 sha256sum > "$dest/SHA256SUMS"
printf 'Native build: %s\n' "$dest"
