#!/usr/bin/env bash
set -euo pipefail
TASK_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
exec /opt/radiance/build/bin/radiance \
  --radiance-home /opt/radiance/build/radiance_home \
  --model "$TASK_DIR/swift-1.5-abliterated-mxfp4-df2.rad" \
  --max-model-len 262144 --kv-cache-dtype fp8 \
  --max-num-seqs 8 --max-num-batched-tokens 2048 \
  --reasoning-effort medium --served-model-name swift-abliterated \
  --api-key local --host 0.0.0.0 --port 8000 "$@"
