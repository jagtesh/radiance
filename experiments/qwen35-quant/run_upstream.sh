#!/bin/sh
# run_upstream.sh MODE MODEL NAME -- upstream Radiance (the worktree at v2.3.0, its own build tree)
# on the same corpus, limits and client as run_kld.sh / run_speed.sh use for radium.
#   record   MODEL NAME   the BF16 reference (and calibration Hessians beside it) -> kld/up-NAME
#   ref      MODEL NAME   a candidate against kld/up-bf16 -> results/kld-up-NAME.json
#   speed    MODEL NAME   serve it and run bench_client.py -> results/speed-up-NAME.json
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/../.." && pwd)
MODE=$1 MODEL=$2 NAME=$3
UP=${UPSTREAM:-$ROOT/.claude/worktrees/upstream/build}
KLD=${KLD_DIR:-/dev/shm/q35/kld}
Y=$(mktemp /tmp/up-XXXXXX.yaml)
PORT=18993
mkdir -p "$KLD" "$HERE/results"
common="    model: $MODEL
    tp: 1
    kv-cache-dtype: bf16
    max-num-seqs: 8
    max-num-batched-tokens: 4096
    num-speculative-tokens: 0"
case "$MODE" in
  record) rm -rf -- "${KLD:?}/up-${NAME:?}" "${KLD:?}/calib-${NAME:?}"
          printf 'models:\n  bench:\n%s\n    max-model-len: 1024\n    kld-record: %s\n    kld-corpus: %s\n' "$common" "$KLD/up-$NAME" "$HERE/corpus.jsonl" > "$Y" ;;
  ref)    printf 'models:\n  bench:\n%s\n    max-model-len: 1024\n    kld-ref: %s\n    kld-out: %s\n' "$common" "$KLD/up-bf16" "$HERE/results/kld-up-$NAME.json" > "$Y" ;;
  speed)  printf 'server:\n  host: 127.0.0.1\n  port: %s\n  api-key: local\nmodels:\n  bench:\n%s\n    max-model-len: 4096\n' "$PORT" "$common" > "$Y" ;;
  *) echo "mode: record | ref | speed" >&2; exit 2 ;;
esac
export RADIANCE_HOME="$UP/radiance_home"
exec 9>/tmp/radiance-gpu-experiments.lock; flock 9
if [ "$MODE" != speed ]; then exec "$UP/bin/radiance" --config "$Y"; fi
LOG="$HERE/results/speed-up-$NAME.server.log"
"$UP/bin/radiance" --config "$Y" > "$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null || true' EXIT
for i in $(seq 1 300); do
    curl -sf -m 2 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 && break
    kill -0 $PID 2>/dev/null || { echo "server exited; see $LOG" >&2; exit 1; }
    sleep 1
done
uv run -q --no-project --with tokenizers python "$HERE/bench_client.py" "http://127.0.0.1:$PORT" bench \
    "$ROOT/models/qwen35-4b/hf/tokenizer.json" "$HERE/data/wikitext-2-raw/wiki.test.raw" \
    "$HERE/results/speed-up-$NAME.json"
