#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
# Shared shell configuration; trailing CLI flags override it.
MAX_MODEL_LEN=0
GPU_HEADROOM_MIB=6144
DRAFT_MODE=df16
RADIANCE_BUILD=build/releases/unbounded-reasoning-abi37-20261110
CONFIG=$ROOT/deploy/swift-abliterated.conf
if [ -f "$CONFIG" ]; then . "$CONFIG"; fi
DRAFT_MODE=${RADIANCE_DRAFT_MODE:-$DRAFT_MODE}
case "$DRAFT_MODE" in
    df8) depth=7; first=off; capacity=0 ;;
    df16) depth=15; first=off; capacity=0 ;;
    ngram8) depth=7; first=on; capacity=7 ;;
    ngram16) depth=7; first=on; capacity=15 ;;
    ngram16-df16) depth=15; first=on; capacity=15 ;;
    *) printf 'Unknown Swift decode mode: %s\n' "$DRAFT_MODE" >&2; exit 2 ;;
esac
# Preset flags precede caller flags so explicit trailing native options still win.
set -- --num-speculative-tokens "$depth" --draft-ngram-first "$first" \
    --draft-ngram-max "$capacity" --draft-window fixed "$@"
export RADIANCE_HOME="$ROOT/$RADIANCE_BUILD/radiance_home"
exec "$ROOT/$RADIANCE_BUILD/bin/radiance" \
    --model "$ROOT/models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad" \
    --tp 1 --max-model-len "$MAX_MODEL_LEN" --kv-cache-dtype fp8 \
    --max-num-seqs 1 --max-num-batched-tokens 2048 \
    --default-max-tokens auto --max-tokens-cap 0 \
    --thinking-wrapup on --thinking-wrapup-start 8000 --thinking-wrapup-interval 1000 \
    --reasoning-effort medium --served-model-name swift-abliterated \
    --api-key local --host 127.0.0.1 --port 8000 \
    --gpu-headroom-mib "$GPU_HEADROOM_MIB" "$@"
