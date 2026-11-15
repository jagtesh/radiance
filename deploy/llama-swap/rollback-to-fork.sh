#!/bin/bash
# Roll the router back from upstream llama-swap to the patched fork it replaced on 2026-11-15
# (deploy/llama-swap/README.md, "Upstream router and rollback"). Restarts llama-swap, which stops
# every engine; run it when Swift is idle. Holds the deploy lock other agents use.
#
#   sudo deploy/llama-swap/rollback-to-fork.sh [ACTIVE_YAML_BACKUP]
#
# Defaults to the newest runtime/llama-swap/active.pre-upstream-*.yaml (the fork's last config;
# it lists krea2-skye and qwen-edit as their own processes and carries encoderOrigins).
set -euo pipefail
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
RUN="$ROOT/runtime/llama-swap"
FORK="$RUN/llama-swap.fork-f803258-radiance"
BACKUP=${1:-$(ls -1t "$RUN"/active.pre-upstream-*.yaml | head -1)}
[[ -x $FORK ]] || { echo "missing $FORK" >&2; exit 1; }
[[ -s $BACKUP ]] || { echo "missing $BACKUP" >&2; exit 1; }
exec 9>/tmp/radiance-deploy.lock
flock 9
"$FORK" -config "$BACKUP" -validate
stamp=$(date -u +%Y%m%dT%H%M%SZ)
cp -a "$RUN/active.yaml" "$RUN/active.upstream-$stamp.yaml"
cp -a "$RUN/llama-swap" "$RUN/llama-swap.upstream-$stamp"
cp -a "$FORK" "$RUN/llama-swap.rollback-tmp" && mv -f "$RUN/llama-swap.rollback-tmp" "$RUN/llama-swap"
cp -a "$BACKUP" "$RUN/active.yaml.rollback-tmp" && mv -f "$RUN/active.yaml.rollback-tmp" "$RUN/active.yaml"
systemctl restart llama-swap
for _ in $(seq 90); do
    if curl -fsS -m 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
        "$RUN/llama-swap" -version
        echo "rolled back to the fork; upstream binary and config kept as *.upstream-$stamp*"
        exit 0
    fi
    sleep 2
done
echo "router /health did not pass after rollback; see journalctl -u llama-swap" >&2
exit 1
