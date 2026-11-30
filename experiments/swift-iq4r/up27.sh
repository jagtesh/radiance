#!/bin/sh
# up27.sh NAME "extra yaml" : upstream 2.3.0 on the stock 27B IQ4R-L container, :18994
set -eu
NAME=$1; EXTRA=${2:-}
T=${TMPDIR:-/tmp}; UP=/opt/radiance/.claude/worktrees/upstream/build
Y=$T/up27-$NAME.yaml
printf 'server:\n  host: 127.0.0.1\n  port: 18994\nmodels:\n  q:\n    model: /opt/radiance/models/qwen3.8-27b-iq4r-l/qwen3.8-27b-iq4r-l-v4.rad\n    tp: 1\n    max-num-seqs: 8\n    max-model-len: 200000\n    kv-cache-dtype: i8\n%b' "$EXTRA" > "$Y"
export RADIANCE_HOME="$UP/radiance_home"
exec 9>/tmp/radiance-gpu-experiments.lock; flock 9
"$UP/bin/radiance" --config "$Y" > "$T/up27-$NAME.log" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null || true' EXIT
for i in $(seq 1 600); do curl -sf -m 2 http://127.0.0.1:18994/health >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || { echo "server exited"; grep -E "^E" "$T/up27-$NAME.log" | head -8; exit 1; }; sleep 1; done
M=/opt/radiance/experiments/inkling-kernels/measure_steps.py
python3 -I $M 18994 1.0 9 > /dev/null 2>&1 || true
echo "$NAME greedy: $(timeout 900 python3 -I $M 18994 0.0 1 2>&1 | tail -1)"
echo "$NAME temp1 : $(timeout 900 python3 -I $M 18994 1.0 1,2,3 2>&1 | tail -1)"
