#!/bin/sh
# profile_upstream.sh MODEL LOG STREAMS [PROMPT_TOKENS] -- profile_ops.sh for upstream Radiance (the
# worktree's build): profile-ops on, STREAMS concurrent 160-token decodes or one prefill of
# PROMPT_TOKENS, then a clean exit; prof_sum.py reads the table from LOG.
set -u
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/../.." && pwd)
MODEL=$1 LOG=$2 N=${3:-1} PT=${4:-0} PORT=18995
UP=${UPSTREAM:-$ROOT/.claude/worktrees/upstream/build}
Y=$(mktemp /tmp/upprof-XXXXXX.yaml)
printf 'server:\n  host: 127.0.0.1\n  port: %s\n  api-key: local\nmodels:\n  bench:\n    model: %s\n    tp: 1\n    kv-cache-dtype: bf16\n    max-model-len: 4096\n    max-num-seqs: 8\n    max-num-batched-tokens: 4096\n    num-speculative-tokens: 0\n    profile-ops: true\n' "$PORT" "$MODEL" > "$Y"
exec 9>/tmp/radiance-gpu-experiments.lock; flock 9
RADIANCE_HOME="$UP/radiance_home" "$UP/bin/radiance" --config "$Y" > "$LOG" 2>&1 &
PID=$!
C=
for i in $(seq 1 300); do curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || { echo "server exited; see $LOG" >&2; exit 1; }; sleep 1; done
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
