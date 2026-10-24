#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
# Shared shell configuration; trailing CLI flags override it.
MAX_MODEL_LEN=0
GPU_HEADROOM_MIB=6144
CONFIG=$ROOT/deploy/swift-abliterated.conf
if [ -f "$CONFIG" ]; then . "$CONFIG"; fi
export RADIANCE_HOME="$ROOT/build/radiance_home"
exec "$ROOT/build/bin/radiance" \
    --model "$ROOT/models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad" \
    --tp 1 --max-model-len "$MAX_MODEL_LEN" --kv-cache-dtype fp8 \
    --max-num-seqs 1 --max-num-batched-tokens 2048 \
    --reasoning-effort medium --served-model-name swift-abliterated \
    --api-key local --host 127.0.0.1 --port 8000 \
    --gpu-headroom-mib "$GPU_HEADROOM_MIB" "$@"
