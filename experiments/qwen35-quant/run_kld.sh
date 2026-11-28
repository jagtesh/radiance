#!/bin/sh
# run_kld.sh MODEL NAME record|ref -- the fork's KL mode over corpus.jsonl, identical flags for the
# reference and every candidate (docs/TOOLS.md "The KL mode": run every candidate with the same
# flags, the reference on a bf16 KV cache). Hand-started engine, no radiance.conf (--no-config),
# under the GPU experiments lock. References go to models/qwen35-4b/kld/rad-NAME, reports to
# results/kld-NAME.json. The engine is the bench build (QBENCH, the qbench worktree), not production's
# build/: see README.md.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/../.." && pwd)
MODEL=$1 NAME=$2 MODE=$3
KLD=$ROOT/models/qwen35-4b/kld
mkdir -p "$KLD" "$HERE/results"
case "$MODE" in
    record) rm -rf -- "${KLD:?}/rad-${NAME:?}"; set -- --kld-record "$KLD/rad-$NAME" --kld-corpus "$HERE/corpus.jsonl" ;;
    ref)    set -- --kld-ref "$KLD/rad-bf16" --kld-out "$HERE/results/kld-$NAME.json" ;;
    *) echo "mode: record | ref" >&2; exit 2 ;;
esac
QBENCH=${QBENCH:-$ROOT/.claude/worktrees/qbench/build}
export RADIANCE_HOME="$QBENCH/radiance_home"
exec flock /tmp/radiance-gpu-experiments.lock "$QBENCH/bin/radiance" --no-config \
    --model "$MODEL" --tp 1 --kv-cache-dtype bf16 --max-model-len 1024 \
    --max-num-seqs 8 --max-num-batched-tokens 4096 --num-speculative-tokens 0 \
    --vram-reserve-mib 1024 "$@"
