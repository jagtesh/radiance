#!/bin/sh
# run_speed.sh fork|llama MODEL NAME -- serve MODEL on one engine and run bench_client.py against it,
# under the GPU experiments lock, with the card idle. Same limits on both engines: 8 sequences in
# parallel, 4096-token context, no speculative decoding, prompts distinct (no prefix-cache hits).
# The fork is the qbench build, hand-started with no radiance.conf; llama.cpp is llama-server.
# Report: results/speed-NAME.json, the server's log: results/speed-NAME.server.log.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/../.." && pwd)
ENGINE=$1 MODEL=$2 NAME=$3
PORT=18990
LOG="$HERE/results/speed-$NAME.server.log"
mkdir -p "$HERE/results"
exec 9>/tmp/radiance-gpu-experiments.lock
flock 9
busy=$(cat /sys/class/drm/card5/device/gpu_busy_percent 2>/dev/null || echo "?")
echo "gpu busy before: $busy%" > "$HERE/results/speed-$NAME.card.txt"
case "$ENGINE" in
    fork)
        QBENCH=${QBENCH:-$ROOT/.claude/worktrees/qbench/build}
        RADIANCE_HOME="$QBENCH/radiance_home" "$QBENCH/bin/radiance" --no-config --model "$MODEL" \
            --tp 1 --kv-cache-dtype bf16 --max-model-len 4096 --max-num-seqs 8 \
            --max-num-batched-tokens 4096 --num-speculative-tokens 0 --vram-reserve-mib 1024 ${EXTRA:-} \
            --served-model-name bench --api-key local --host 127.0.0.1 --port $PORT > "$LOG" 2>&1 &
        ;;
    llama)
        . "$HERE/llama-env.sh"
        "$LLAMA/llama-server" -m "$MODEL" -ngl 99 -c 32768 -np 8 --alias bench \
            --host 127.0.0.1 --port $PORT --api-key local > "$LOG" 2>&1 &
        ;;
    *) echo "engine: fork | llama" >&2; exit 2 ;;
esac
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null || true' EXIT
for i in $(seq 1 300); do
    curl -sf -m 2 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 && break
    kill -0 $PID 2>/dev/null || { echo "server exited; see $LOG" >&2; exit 1; }
    sleep 1
done
uv run -q --no-project --with tokenizers python "$HERE/bench_client.py" "http://127.0.0.1:$PORT" bench \
    "$ROOT/models/qwen35-4b/hf/tokenizer.json" "$HERE/data/wikitext-2-raw/wiki.test.raw" \
    "$HERE/results/speed-$NAME.json"
busy=$(cat /sys/class/drm/card5/device/gpu_busy_percent 2>/dev/null || echo "?")
echo "gpu busy after: $busy%" >> "$HERE/results/speed-$NAME.card.txt"
