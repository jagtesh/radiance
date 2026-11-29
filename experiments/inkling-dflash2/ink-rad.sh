#!/bin/sh
# ink-rad.sh NAME [extra radium flags] : hand-start radium's Inkling worker (production build, served config) on :18995
set -eu
NAME=$1; shift
T=${TMPDIR:-/tmp}
exec 9>/tmp/radiance-gpu-experiments.lock; flock 9
RADIANCE_HOME=/opt/radiance/build/radiance_home /opt/radiance/build/bin/radiance --config /opt/radiance/radiance.conf --served-model-name inkling-2-mini --host 127.0.0.1 --port 18995 --max-model-len 16384 "$@" > "$T/rad-$NAME.log" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null || true' EXIT
for i in $(seq 1 400); do curl -sf -m 2 http://127.0.0.1:18995/health >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || { echo "server exited"; tail -15 "$T/rad-$NAME.log"; exit 1; }; sleep 1; done
M=/opt/radiance/experiments/inkling-kernels/measure_steps.py
python3 -I $M 18995 1.0 9 > /dev/null 2>&1 || true
echo "$NAME temp1 : $(timeout 900 python3 -I $M 18995 1.0 1,2,3 2>&1 | tail -1)"
echo "$NAME greedy: $(timeout 600 python3 -I $M 18995 0.0 1 2>&1 | tail -1)"
