#!/usr/bin/env bash
# Isolated CPU build; never uses an existing build directory or serving process.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
flux2_build=$(mktemp -d /tmp/radiance-flux2-host.XXXXXX)
trap 'rm -rf -- "$flux2_build"' EXIT
cxx=${CXX:-c++}
"$cxx" -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off \
    -I"$root/core" -I"$root/abi" -I"$root/tests" \
    "$root/tests/flux2_native_test.cpp" -o "$flux2_build/flux2-test"
"$flux2_build/flux2-test"
"$cxx" -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off \
    -I"$root/core" -I"$root/abi" "$root/tools/flux2/inspect.cpp" \
    "$root/core/text/gguf.cpp" "$root/core/util/rad_util.cpp" \
    -o "$flux2_build/flux2-inspect"
if [[ $# -gt 0 ]]; then "$flux2_build/flux2-inspect" "$1"; fi
