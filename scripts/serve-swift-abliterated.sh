#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export RADIANCE_HOME="$ROOT/build/radiance_home"
exec "$ROOT/build/bin/radiance" \
    --model "$ROOT/models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad" \
    --tp 1 --max-model-len 114688 --kv-cache-dtype fp8 \
    --max-num-seqs 1 --max-num-batched-tokens 2048 \
    --reasoning-effort medium --served-model-name swift-abliterated \
    --api-key local --host 127.0.0.1 --port 8000 \
    --gpu-headroom-mib 11264 "$@"
