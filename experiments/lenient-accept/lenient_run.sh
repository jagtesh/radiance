#!/usr/bin/env bash
# usage: lenient_run.sh "<coupling off|on> <leniency> <qtemp> <bench mode> [bench extra json] [RADIANCE_X=v ...]" ...
# Trailing RADIANCE_*=value words are exported to that config's engine only (optional).
# Runs each config on a private patched engine (port 18600), then restores production Swift.
set -u
W=/opt/radiance/work/lenient; PORT=18600; OUT=$W/runs; mkdir -p $OUT
exec 9>/tmp/radiance-gpu-experiments.lock
flock -n 9 || { echo "GPU experiment lock is held by someone else"; exit 3; }
KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('/opt/radiance/runtime/llama-swap/active.yaml'))['apiKeys'][0])")
inflight=$(curl -s -m 5 localhost:18518/stats | python3 -c "import json,sys;print(json.load(sys.stdin).get('in_flight',0))" 2>/dev/null || echo 0)
[ "$inflight" != "0" ] && { echo "production request in flight; not starting"; exit 4; }
restore() {
  [ -n "${EP:-}" ] && kill $EP 2>/dev/null; sleep 2
  curl -s -m 600 -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" localhost:8000/v1/chat/completions \
    -d '{"model":"radiance-swift","messages":[{"role":"user","content":"Reply with READY."}],"temperature":0,"max_tokens":16,"reasoning_effort":"none"}' >/dev/null \
    && echo "production Swift restored" || echo "WARNING: production Swift did not answer"
}
trap restore EXIT
for m in $(curl -s -H "Authorization: Bearer $KEY" localhost:8000/running | python3 -c "import json,sys;print(' '.join(x['model'] for x in json.load(sys.stdin)['running']))"); do
  curl -s -X POST -H "Authorization: Bearer $KEY" localhost:8000/api/models/unload/$m >/dev/null; done
sleep 3
for cfg in "$@"; do
  ENVS=(); words=(); SPEC=15; WIN=fixed
  for wd in $cfg; do case "$wd" in RADIANCE_*=*) ENVS+=("$wd");; SPEC=*) SPEC=${wd#SPEC=};; WIN=*) WIN=${wd#WIN=};; *) words+=("$wd");; esac; done
  set -- "${words[@]}"; CPL=$1; LAM=$2; QT=$3; MODE=$4; EXTRA=${5:-}
  tag="c${CPL}_l${LAM}_q${QT}"; for e in "${ENVS[@]}"; do tag="${tag}_${e#RADIANCE_}"; done; tag=${tag//,/-}_s${SPEC}_${WIN}
  env "${ENVS[@]}" RADIANCE_HOME=$W/build/radiance_home \
  $W/build/bin/radiance --model /opt/radiance/models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad \
    --host 127.0.0.1 --port $PORT --tp 1 --kernels libr4d,spechub,libref --served-model-name radiance-swift \
    --max-model-len 32768 --gpu-headroom-mib 2048 --kv-cache-dtype fp8 --max-num-seqs ${SEQS:-1} --max-num-batched-tokens 2048 \
    --max-n 1 --max-queued-requests 5 --reasoning-effort medium --checkpoint-slots 8 --checkpoint-interval 2048 \
    --prefix-cache-ttl 0 --tool-strict-level function --critic-concurrency 0 --num-speculative-tokens $SPEC \
    --draft-ngram-first off --draft-ngram-max 0 --draft-window $WIN --layout-cache off --draft-coupling $CPL $([ $CPL = on ] && echo --draft-leniency $LAM --draft-q-temp $QT) \
    > $OUT/engine_$tag.log 2>&1 &
  EP=$!
  for i in $(seq 1 240); do curl -s -m 2 localhost:$PORT/health >/dev/null 2>&1 && break; kill -0 $EP 2>/dev/null || break; sleep 1; done
  if ! curl -s -m 2 localhost:$PORT/health >/dev/null 2>&1; then echo "engine failed for $tag"; tail -15 $OUT/engine_$tag.log; kill $EP 2>/dev/null; continue; fi
  echo "== coupling $CPL leniency $LAM qtemp $QT ($MODE $EXTRA) ${ENVS[*]} spec $SPEC window $WIN"
  PAR=${PAR:-1} SET=${SET:-prose} SAVE=$OUT/text_${tag}_${SET:-prose} BASE=http://127.0.0.1:$PORT python3 $W/experiments/lenient-accept/prosebench.py radiance-swift $MODE $EXTRA 2>&1 | tee $OUT/bench_${tag}_$MODE.txt
  curl -s localhost:$PORT/metrics | grep "draft_position_acceptance_ratio" | grep -v "^#" | head -15 | sed "s/.*position=//" | tr "\n" " "; echo
  kill $EP; wait $EP 2>/dev/null; EP=; sleep 2
done
