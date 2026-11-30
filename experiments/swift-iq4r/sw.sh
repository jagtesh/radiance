#!/bin/sh
# sw.sh NAME [flags] : the bench build on the stock 27B IQ4R-L container with Swift's settings (no adapter), :18997
set -eu
NAME=$1; shift
T=${TMPDIR:-/tmp}; Q=${QB:-/opt/radiance/.claude/worktrees/qbench/build}; M=/opt/radiance/experiments/inkling-kernels/measure_steps.py
exec 9>/tmp/radiance-gpu-experiments.lock; flock 9
RADIANCE_HOME=$Q/radiance_home $Q/bin/radiance --config $T/test.conf --served-model-name radiance-swift --model ${MODEL:-/opt/radiance/models/qwen3.8-27b-iq4r-l/qwen3.8-27b-iq4r-l-v4.rad} --host 127.0.0.1 --port 18997 --max-model-len 200000 "$@" > $T/sw-$NAME.log 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null || true' EXIT
for i in $(seq 1 600); do curl -sf -m 2 http://127.0.0.1:18997/health >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || { echo "$NAME server exited"; grep -E "^E" $T/sw-$NAME.log | head -4 | cut -c1-220; exit 1; }; sleep 1; done
python3 -I $M 18997 1.0 9 >/dev/null 2>&1 || true
echo "$NAME greedy: $(timeout 900 python3 -I $M 18997 0.0 1 2>&1 | tail -1)"
echo "$NAME temp1 : $(timeout 1200 python3 -I $M 18997 1.0 1,2,3 2>&1 | tail -1)"
