#!/usr/bin/env bash
# Compatibility entry point: no experimental plugin overlay.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
exec "$root/scripts/build-native-r9700.sh" "$@"
