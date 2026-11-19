#!/bin/sh
# install-service.sh UNIT SOURCE_DIR BINARY_DIR -- what `ninja -C build install-service` runs.
#
# Checks the configuration with the built manager, installs the generated unit into
# /etc/systemd/system, reloads systemd and enables the service. It does not restart it: a manager
# restart restarts every engine (deploy/manager/README.md), so that stays an explicit
# `systemctl restart radiance-manager`. Installing an unchanged unit changes nothing.
set -eu
unit=$1 src=$2 bin=$3
dest=/etc/systemd/system/radiance-manager.service
exec 9>/tmp/radiance-deploy.lock
flock 9
cd "$src"
RADIANCE_HOME="$bin/radiance_home" "$bin/bin/radiance-manager" --check
if [ -f "$dest" ] && cmp -s "$unit" "$dest"; then
    echo "install-service: $dest is up to date"
else
    install -m 0644 "$unit" "$dest"
    systemctl daemon-reload
    echo "install-service: installed $dest"
fi
systemctl enable radiance-manager >/dev/null 2>&1 || systemctl enable radiance-manager
echo "install-service: enabled; a running manager keeps its old unit and binary until" \
     "'systemctl restart radiance-manager' (restarts every engine)"
