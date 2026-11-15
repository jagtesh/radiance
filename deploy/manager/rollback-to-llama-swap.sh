#!/bin/sh
# Back to llama-swap (docs/MANAGER.md §11): stop and disable radiance manager, enable and start
# llama-swap with its last config (runtime/llama-swap/active.yaml), and wait for /health.
# The manager's stop leaves each model's saved KV in mem-kv-save-dir, where llama-swap's engines
# adopt it. Restarts every engine: run it when Swift is idle.
#
#   sudo deploy/manager/rollback-to-llama-swap.sh
set -eu
cd /opt/radiance
exec 9>/tmp/radiance-deploy.lock
flock 9
runtime/llama-swap/llama-swap -config runtime/llama-swap/active.yaml -validate >/dev/null
systemctl stop radiance-manager.service || true
systemctl disable radiance-manager.service || true
systemctl enable llama-swap.service
systemctl start llama-swap.service
for i in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "llama-swap is serving :8000"
    systemctl restart radiance-mcp.service || true
    exit 0
  fi
  sleep 1
done
echo "llama-swap did not answer /health within 60 s: journalctl -u llama-swap" >&2
exit 1
