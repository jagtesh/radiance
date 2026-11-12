#!/usr/bin/env bash
set -euo pipefail
TASK_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
exec /opt/radiance/runtime/releases/request-wait-final-abi37-20261110/bin/radiance \
  --radiance-home /opt/radiance/runtime/releases/request-wait-final-abi37-20261110/radiance_home \
  --model "$TASK_DIR/swift-1.5-abliterated-mxfp4-df2.rad" \
  --max-model-len 262144 --kv-cache-dtype fp8 \
  --max-num-seqs 8 --max-num-batched-tokens 2048 \
  --default-max-tokens auto --max-tokens-cap 0 \
    --thinking-wrapup on --thinking-wrapup-start 8000 --thinking-wrapup-interval 1000 \
    --reasoning-effort medium --served-model-name swift-abliterated \
  --num-speculative-tokens 15 --draft-ngram-first off --draft-ngram-max 0 --draft-window fixed \
  --api-key local --host 0.0.0.0 --port 8000 "$@"
