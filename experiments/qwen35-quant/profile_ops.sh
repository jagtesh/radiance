#!/bin/sh
# profile_ops.sh MODEL LOG STREAMS [PROMPT_TOKENS] -- the qbench fork with --profile-ops: STREAMS
# concurrent 160-token decodes (or one prefill of PROMPT_TOKENS when given), then a clean exit; the
# engine prints its per-op table at shutdown into LOG.
set -u
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/../.." && pwd)
MODEL=$1 LOG=$2 N=${3:-1} PT=${4:-0} PORT=18991
Q=${QBENCH:-$ROOT/.claude/worktrees/qbench/build}
exec 9>/tmp/radiance-gpu-experiments.lock; flock 9
RADIANCE_HOME="$Q/radiance_home" "$Q/bin/radiance" --no-config --model "$MODEL" --tp 1 --kv-cache-dtype bf16 \
    --max-model-len 4096 --max-num-seqs 8 --max-num-batched-tokens 4096 --num-speculative-tokens 0 \
    --vram-reserve-mib 1024 --profile-ops --served-model-name bench --api-key local --host 127.0.0.1 \
    --port $PORT > "$LOG" 2>&1 &
PID=$!
C=
for i in $(seq 1 300); do curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 1; done
if [ "$PT" -gt 0 ]; then
  P=$(python3 -c "print(' '.join(['the', 'cat', 'sat', 'on', 'a', 'mat', 'and', 'saw'][i % 8] for i in range($PT)))")
  curl -s -m 300 "http://127.0.0.1:$PORT/v1/completions" -H 'Authorization: Bearer local' -H 'Content-Type: application/json' \
    -d "{\"model\":\"bench\",\"prompt\":\"$P\",\"max_tokens\":1}" >/dev/null
else
  for s in $(seq 1 "$N"); do
    curl -s -m 300 "http://127.0.0.1:$PORT/v1/completions" -H 'Authorization: Bearer local' -H 'Content-Type: application/json' \
      -d "{\"model\":\"bench\",\"prompt\":\"Story $s: once upon a time\",\"max_tokens\":160,\"ignore_eos\":true,\"temperature\":0}" >/dev/null &
    C="$C $!"
  done
  wait $C
fi
kill $PID; wait $PID
