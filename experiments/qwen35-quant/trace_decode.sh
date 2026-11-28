#!/bin/sh
# trace_decode.sh MODEL OUTDIR STREAMS -- the qbench fork under rocprofv3 (libr4d/isa/trace.sh):
# STREAMS concurrent 160-token decodes from short distinct prompts, then a clean exit.
# Summarise with libr4d/isa/tsum.sh OUTDIR/k_kernel_trace.csv.
set -u
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/../.." && pwd)
MODEL=$1 OUT=$2 N=${3:-1} PORT=18991
Q=${QBENCH:-$ROOT/.claude/worktrees/qbench/build}
exec 9>/tmp/radiance-gpu-experiments.lock; flock 9
ROCM=${ROCM:-/opt/rocm/core-10.0} RADIANCE_HOME="$Q/radiance_home" "$ROOT/.claude/worktrees/qbench/libr4d/isa/trace.sh" "$OUT" -- \
    "$Q/bin/radiance" --no-config --model "$MODEL" --tp 1 --kv-cache-dtype bf16 --max-model-len 4096 \
    --max-num-seqs 8 --max-num-batched-tokens 4096 --num-speculative-tokens 0 --vram-reserve-mib 1024 \
    --served-model-name bench --api-key local --host 127.0.0.1 --port $PORT > "$OUT.log" 2>&1 &
for i in $(seq 1 300); do curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 1; done
for s in $(seq 1 "$N"); do
  curl -s -m 120 "http://127.0.0.1:$PORT/v1/completions" -H 'Authorization: Bearer local' -H 'Content-Type: application/json' \
    -d "{\"model\":\"bench\",\"prompt\":\"Story $s: once upon a time\",\"max_tokens\":160,\"ignore_eos\":true,\"temperature\":0}" >/dev/null &
done
wait_reqs() { while [ "$(jobs -p | wc -l)" -gt 1 ]; do sleep 1; done; }
sleep 2; while pgrep -f "v1/completions" >/dev/null; do sleep 1; done
pkill -f "bin/radianc[e] --no-config --model $MODEL"
wait
