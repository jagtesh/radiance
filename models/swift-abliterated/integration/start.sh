#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
MODEL_ID=${RADIANCE_MODEL:-swift-abliterated}
case "${1:-}" in
    swift-heretic|swift-abliterated) MODEL_ID=$1; shift ;;
esac
case "$MODEL_ID" in
    swift-heretic|swift-abliterated)
        exec "$ROOT/scripts/serve-$MODEL_ID.sh" --host 0.0.0.0 "$@"
        ;;
    *) printf 'Unknown Radiance model: %s\n' "$MODEL_ID" >&2; exit 2 ;;
esac
