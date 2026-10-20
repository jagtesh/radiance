#!/usr/bin/env bash
set -euo pipefail
TASK_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
SOURCE_DIR=${SOURCE_DIR:-"$TASK_DIR/source"}
DFLASH2_DIR=${DFLASH2_DIR:-"$TASK_DIR/draft"}
RAD_HOME=${RAD_HOME:-/opt/radiance/build/radiance_home}
RAD_BIN=${RAD_BIN:-/opt/radiance/build/bin}
OUTPUT="$TASK_DIR/swift-1.5-abliterated-mxfp4-df2.rad"
OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} "$RAD_BIN/rad-convert" "$SOURCE_DIR" \
  --home "$RAD_HOME" --draft-model "$DFLASH2_DIR" \
  --recipe "$TASK_DIR/swift-1.5-abliterated-mxfp4-df2.recipe" \
  --set quantization_config.quant_method=fp8 \
  --set quantization_config.fmt=e4m3 \
  --set 'quantization_config.weight_block_size=128 128' \
  --set quantization_config.activation_scheme=dynamic \
  -o "$OUTPUT" "$@"
if [[ " $* " != *" --plan-only "* ]]; then
  "$RAD_BIN/rad-info" "$OUTPUT" > "$TASK_DIR/rad-info.txt"
  (cd "$TASK_DIR" && sha256sum "$(basename "$OUTPUT")" > rad.sha256)
fi
