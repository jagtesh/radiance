#!/bin/sh
# meas.sh NAME MODEL CONF [SERVED] : one Swift container measured as experiments/swift-iq4r measures,
# on a hand-started engine from the qbench build, card idle, under the GPU lock (README.md there):
# radiance.conf's [model:radiance-swift] (CONF: a copy without or with the Pi adapter lines, never
# mem-vram-blocks, which needs the manager), the container given. Chained launches and tree
# temperature 1.5 come from CONF (chain-launches, draft-tree-temp; before those options existed,
# 2026-12-02, this script set RADIANCE_Q35_CHAIN=1 RADIANCE_DFLASH_TREE_TEMP=1.5). Decode:
# measure_steps.py, eight prompts at 256 tokens, greedy seed 1 and temperature 1 seeds 1-3,
# through SERVED (radiance-swift, or radiance-swift-pi for the adapter).
# Outcomes and prompt speed: benchmarks/usecase-bench at temperature 1, seeds 1-3, uncapped.
# Startup lines for VRAM and the KV pool are kept. Logs in $OUT (default /tmp).
set -eu
cd /opt/radiance   # radiance.conf names its files relative to the tree
NAME=$1 MODEL=$2 CONF=$3 SERVED=${4:-radiance-swift}
Q=${QB:-/opt/radiance/.claude/worktrees/qbench/build}; OUT=${OUT:-/tmp}
M=/opt/radiance/experiments/inkling-kernels/measure_steps.py
U=/opt/radiance/benchmarks/usecase-bench/usecase_bench.py
exec 9>/tmp/radiance-gpu-experiments.lock; flock 9
echo "busy before: $(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null)" > $OUT/m-$NAME.txt
RADIANCE_HOME=$Q/radiance_home $Q/bin/radiance \
  --config $CONF --served-model-name radiance-swift --model $MODEL --host 127.0.0.1 --port 18997 \
  > $OUT/m-$NAME.log 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null || true' EXIT
for i in $(seq 1 900); do curl -sf -m 2 http://127.0.0.1:18997/health >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || { echo "$NAME server exited"; grep -E "^E" $OUT/m-$NAME.log | head -4 | cut -c1-300; exit 1; }; sleep 1; done
python3 -I $M 18997 1.0 9 $SERVED >/dev/null 2>&1 || true
echo "$NAME greedy: $(timeout 900 python3 -I $M 18997 0.0 1 $SERVED 2>&1 | tail -1)" | tee -a $OUT/m-$NAME.txt
echo "$NAME temp1 : $(timeout 1200 python3 -I $M 18997 1.0 1,2,3 $SERVED 2>&1 | tail -1)" | tee -a $OUT/m-$NAME.txt
OPENAI_API_KEY=none timeout 2400 python3 -I $U --base-url http://127.0.0.1:18997/v1 --model $SERVED \
  --temps 1 --seeds 1,2,3 --out $OUT/ub-$NAME.json > $OUT/ub-$NAME.txt 2>&1 || echo "usecase-bench exit $?" >> $OUT/m-$NAME.txt
grep -E "weights by tier|kv pool|KV|tokens of context|lora" $OUT/m-$NAME.log | head -12 >> $OUT/m-$NAME.txt || true
echo "busy after: $(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null)" >> $OUT/m-$NAME.txt
