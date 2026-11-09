#!/usr/bin/env bash
set -euo pipefail
TASK_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
exec /opt/radiance/build/releases/dflash-df16-abi37-20261109/bin/radiance \
  --radiance-home /opt/radiance/build/releases/dflash-df16-abi37-20261109/radiance_home \
  --model "$TASK_DIR/swift-1.5-abliterated-mxfp4-df2.rad" \
  --max-model-len 262144 --kv-cache-dtype fp8 \
  --max-num-seqs 8 --max-num-batched-tokens 2048 \
  --reasoning-effort medium --served-model-name swift-abliterated \
  --num-speculative-tokens 15 --draft-ngram-first off --draft-ngram-max 0 --draft-window fixed \
  --api-key local --host 0.0.0.0 --port 8000 "$@"
