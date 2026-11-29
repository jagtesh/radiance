#!/bin/sh
# swap_bench.sh MODEL.rad WHERE NAME [ROUNDS] -- park and restore one model in upstream Radiance's
# fleet (the radium-on-upstream worktree's build), timing both ends.
#   WHERE   container : upstream's behaviour, a parked model's weights are read from its container again
#           ram       : --park-weights ram (this branch), the park keeps them as host copies
# Each round: POST /admin/models/m/park, wait until /admin/fleet says parked; then one 1-token
# completion, which restores the model (time to the reply), WAIT_S seconds after the park (0 by
# default; upstream reads a parked model's weights into host memory in the background, so the wait
# decides whether the restore finds them there). The model is the only one configured,
# so nothing else moves. Results: results/swap-NAME.json and the server's log beside it.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/../.." && pwd)
MODEL=$1 WHERE=$2 NAME=$3 ROUNDS=${4:-5}
UP=${UPSTREAM:-$ROOT/.claude/worktrees/upstream/build}
PORT=18994 Y=$(mktemp /tmp/swap-XXXXXX.yaml) LOG="$HERE/results/swap-$NAME.server.log"
cat > "$Y" <<YAML
server:
  host: 127.0.0.1
  port: $PORT
  api-key: local
memory:
  host-mib: ${HOST_MIB:-24000}
models:
  m:
    model: $MODEL
    tp: 1
    kv-cache-dtype: bf16
    max-num-seqs: 8
    max-model-len: 4096
    max-num-batched-tokens: 4096
    num-speculative-tokens: 0
    park-weights: $WHERE
YAML
exec 9>/tmp/radiance-gpu-experiments.lock; flock 9
RADIANCE_HOME="$UP/radiance_home" "$UP/bin/radiance" --config "$Y" > "$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null || true' EXIT
for i in $(seq 1 300); do curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || { echo "server exited; see $LOG" >&2; exit 1; }; sleep 1; done
python3 - "$PORT" "$ROUNDS" "$HERE/results/swap-$NAME.json" "$WHERE" "$MODEL" <<'PY'
import json, os, sys, time, urllib.request, urllib.error
wait = float(os.environ.get('WAIT_S', '0'))
port, rounds, out, where, model = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
base = f"http://127.0.0.1:{port}"
def call(path, body=None, method=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    r = urllib.request.Request(base + path, data=data, method=method or ("POST" if data is not None else "GET"),
                               headers={"Authorization": "Bearer local", "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f: return f.read()
def state():
    d = json.loads(call("/admin/fleet"))
    for m in d.get("models", []):
        if m.get("id") == "m": return m.get("state"), m
    return None, d
def complete():
    t = time.monotonic()
    call("/v1/completions", {"model": "m", "prompt": "The capital of France is", "max_tokens": 1, "temperature": 0})
    return time.monotonic() - t
first = complete()                       # the cold load
warm = min(complete() for _ in range(3)) # a resident request, the floor
rows = []
for i in range(rounds):
    # a park asked for while the fleet still works on the model (its background host fill after
    # the last restore's park) answers 409: ask again
    while True:
        t = time.monotonic()
        try:
            call("/admin/models/m/park", {}, "POST"); break
        except urllib.error.HTTPError as e:
            if e.code != 409: raise
            time.sleep(0.25)
    while state()[0] != "parked":
        if time.monotonic() - t > 600: raise SystemExit("park did not finish: %r" % (state(),))
        time.sleep(0.02)
    park = time.monotonic() - t
    time.sleep(wait)                      # WAIT_S: let the fleet's background host fill finish, or not
    info = state()[1]
    restore = complete()
    rows.append({"park_s": round(park, 3), "restore_s": round(restore, 3)})
    print(f"round {i}: park {park:6.2f} s   restore {restore:6.2f} s")
res = {"model": model, "park_weights": where, "wait_after_park_s": wait, "cold_load_s": round(first, 3), "resident_request_s": round(warm, 4),
       "rounds": rows, "fleet_entry_when_parked": info}
json.dump(res, open(out, "w"), indent=1)
ps = sorted(r["park_s"] for r in rows); rs = sorted(r["restore_s"] for r in rows)
print(f"cold load {first:.2f} s, resident request {warm*1000:.0f} ms; median park {ps[len(ps)//2]:.2f} s, median restore {rs[len(rs)//2]:.2f} s")
PY
