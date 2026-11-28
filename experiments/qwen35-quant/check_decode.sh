#!/bin/sh
# check_decode.sh FORK.rad FILE.gguf -- greedy completions of the same prompts from the fork (the
# qbench build) and from llama-server on the same GGUF: the decode kernels end to end (the KL mode
# only runs prefill). Also the fork at 8 concurrent streams against itself at one (the 3-64 row
# kernel against the 1-2 row one). Prints the length of the common prefix, in characters.
set -u
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/../.." && pwd)
RAD=$1 GGUF=$2 PORT=18992 OUT=${OUT:-/tmp}
Q=${QBENCH:-$ROOT/.claude/worktrees/qbench/build}
exec 9>/tmp/radiance-gpu-experiments.lock; flock 9
ask() {  # tag prompt
  curl -s -m 300 "http://127.0.0.1:$PORT/v1/completions" -H 'Authorization: Bearer local' -H 'Content-Type: application/json' \
    -d "{\"model\":\"bench\",\"prompt\":\"$2\",\"max_tokens\":96,\"temperature\":0}" | python3 -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['text'])" > "$OUT/$1.txt"
}
waitup() { for i in $(seq 1 300); do curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return; sleep 1; done; }
P1="The history of the steam engine begins"
P2="def quicksort(arr):"
P3="In 1969, the Apollo 11 mission"
RADIANCE_HOME="$Q/radiance_home" "$Q/bin/radiance" --no-config --model "$RAD" --tp 1 --kv-cache-dtype bf16 --max-model-len 4096 \
  --max-num-seqs 8 --max-num-batched-tokens 4096 --num-speculative-tokens 0 --vram-reserve-mib 1024 \
  --served-model-name bench --api-key local --host 127.0.0.1 --port $PORT > "$OUT/fork.server.log" 2>&1 &
PID=$!; waitup
ask fork1 "$P1"; ask fork2 "$P2"; ask fork3 "$P3"
C=; for s in 1 2 3 4 5 6 7 8; do ask fork1x8-$s "$P1" & C="$C $!"; done; wait $C
kill $PID; wait $PID 2>/dev/null
. "$HERE/llama-env.sh"
"$LLAMA/llama-server" -m "$GGUF" -ngl 99 -c 32768 -np 8 --alias bench --host 127.0.0.1 --port $PORT --api-key local > "$OUT/llama.server.log" 2>&1 &
PID=$!; waitup
ask llama1 "$P1"; ask llama2 "$P2"; ask llama3 "$P3"
kill $PID; wait $PID 2>/dev/null
python3 - "$OUT" <<'PY'
import sys, os
d = sys.argv[1]
def rd(n): return open(os.path.join(d, n + ".txt")).read()
def common(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
    return n
for i in "123":
    a, b = rd("fork" + i), rd("llama" + i)
    print(f"prompt {i}: fork {len(a)} chars, llama {len(b)} chars, common prefix {common(a, b)}")
    print("   fork :", repr(a[:150])); print("   llama:", repr(b[:150]))
a = rd("fork1")
print("fork at 8 streams against 1:", [common(a, rd(f"fork1x8-{s}")) for s in range(1, 9)], "of", len(a))
PY
