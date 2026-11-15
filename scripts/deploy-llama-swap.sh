#!/bin/bash
# Install the tested router as the sole inference lifecycle owner.
set -euo pipefail
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
[[ $EUID == 0 ]] || { echo 'Run with sudo.' >&2; exit 1; }
if [[ ! -s "$ROOT/runtime/llama-swap/active.yaml" ]]; then
    /usr/bin/python3 "$ROOT/scripts/inference-mode.py" shared
fi
"$ROOT/runtime/llama-swap/llama-swap" -config "$ROOT/runtime/llama-swap/active.yaml" -validate
legacy=(lucebox.service radiance-swift.service radiance-swift-abliterated.service
        comfyui.service vllm-pflash-proxy.service vllm-swift-gguf.service vllm-swift-int4.service)
backup="$ROOT/runtime/llama-swap/rollback/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$backup/units"
for service in "${legacy[@]}" llama-swap.service; do
    systemctl is-enabled "$service" > "$backup/$service.enabled" 2>/dev/null || true
    systemctl is-active "$service" > "$backup/$service.active" 2>/dev/null || true
    for path in "/etc/systemd/system/$service" "/etc/systemd/system/$service.d"; do
        if [[ -e "$path" ]]; then cp -a "$path" "$backup/units/"; fi
    done
done
# Explicitly disable container autostart as well as stopping the containers. Do not remove containers,
# volumes, workflow snapshots, model files, keys or legacy source trees.
for container in comfy-simplegen-concurrent comfy-simplegen-v046 comfy-mcp comfy-mcp-proxy; do
    if podman container exists "$container"; then
        podman update --restart=no "$container"
        podman stop "$container"
    fi
done
systemctl disable --now "${legacy[@]}"
install -m 0644 "$ROOT/deploy/llama-swap/llama-swap.service" /etc/systemd/system/llama-swap.service
# Drop-ins live in the repo too (AGENTS.md: launch configuration under deploy/).
install -d /etc/systemd/system/llama-swap.service.d
install -m 0644 "$ROOT"/deploy/llama-swap/llama-swap.service.d/*.conf /etc/systemd/system/llama-swap.service.d/
systemctl daemon-reload
systemctl enable --now llama-swap.service
echo "Rollback inventory: $backup"
systemctl is-active llama-swap.service
