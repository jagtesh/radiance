#!/bin/sh
# From llama-swap to radiance manager (docs/MANAGER.md §11). Restarts every engine: run it when
# Swift is idle. The key file is copied from llama-swap's config without printing it.
#
#   sudo deploy/manager/cutover.sh
set -eu
cd /opt/radiance
exec 9>/tmp/radiance-deploy.lock
flock 9
test -x build/bin/radiance-manager
if [ ! -s runtime/manager/api-keys ]; then
  mkdir -p runtime/manager
  (umask 077; python3 -c "
import yaml
keys = yaml.safe_load(open('runtime/llama-swap/active.yaml')).get('apiKeys') or []
open('runtime/manager/api-keys', 'w').write(''.join(k + '\n' for k in keys))")
fi
build/bin/radiance-manager --check
install -m 0644 deploy/manager/radiance-manager.service /etc/systemd/system/radiance-manager.service
install -m 0644 deploy/mcp/radiance-mcp.service /etc/systemd/system/radiance-mcp.service
systemctl daemon-reload
systemctl stop llama-swap.service
systemctl disable llama-swap.service
systemctl enable radiance-manager.service
systemctl start radiance-manager.service
for i in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "radiance manager is serving :8000"
    systemctl restart radiance-mcp.service || true
    exit 0
  fi
  sleep 1
done
echo "the manager did not answer /health within 30 s; rolling back" >&2
flock -u 9
exec deploy/manager/rollback-to-llama-swap.sh
