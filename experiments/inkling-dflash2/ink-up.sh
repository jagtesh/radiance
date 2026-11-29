#!/bin/sh
# ink-up.sh NAME "extra yaml lines (4-space indented, \n separated)" : serve upstream's Inkling container on :18994, run the fixed prompts
set -eu
NAME=$1; EXTRA=${2:-}
T=${TMPDIR:-/tmp}; UP=/opt/radiance/.claude/worktrees/upstream/build
Y=$T/ink-$NAME.yaml
printf 'server:\n  host: 127.0.0.1\n  port: 18994\nmodels:\n  ink:\n    model: /dev/shm/ink2/inkling-2-mini-iq4r-v4.rad\n    tp: 1\n    max-num-seqs: 1\n    max-model-len: 16384\n%b' "$EXTRA" > "$Y"
export RADIANCE_HOME="$UP/radiance_home"
exec 9>/tmp/radiance-gpu-experiments.lock; flock 9
"$UP/bin/radiance" --config "$Y" > "$T/ink-$NAME.log" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null || true' EXIT
for i in $(seq 1 400); do curl -sf -m 2 http://127.0.0.1:18994/health >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || { echo "server exited"; tail -15 "$T/ink-$NAME.log"; exit 1; }; sleep 1; done
M=/opt/radiance/experiments/inkling-kernels/measure_steps.py
python3 -I $M 18994 1.0 9 > /dev/null 2>&1 || true   # warm-up
echo "$NAME temp1 : $(timeout 900 python3 -I $M 18994 1.0 1,2,3 2>&1 | tail -1)"
echo "$NAME greedy: $(timeout 600 python3 -I $M 18994 0.0 1 2>&1 | tail -1)"
