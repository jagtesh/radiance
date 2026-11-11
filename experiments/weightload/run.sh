#!/usr/bin/env bash
# Build loadbench and run the RAM-vs-disk upload matrix over image-model weight files.
#
#   experiments/weightload/run.sh [file ...]
#
# REPS (default 3) repetitions; modes are interleaved inside a repetition so drift on a shared
# machine spreads over all of them. Results: one JSON line per run in $OUT, then report.py.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
rocm="${ROCM_PATH:-/opt/rocm/core-10.0}"
bin="$root/build/weightload/loadbench"
reps="${REPS:-3}"
out="${OUT:-$here/results/$(date +%Y%m%d-%H%M%S).jsonl}"

mkdir -p "$(dirname "$bin")" "$(dirname "$out")"
g++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I"$rocm/include" "$here/loadbench.cpp" \
    -L"$rocm/lib" -Wl,-rpath,"$rocm/lib" -lamdhip64 -pthread -o "$bin"

if [ "$#" -gt 0 ]; then
    files=("$@")
else
    files=(
        "$root/build/qwen-edit-native-bench/qwen21-quark.rad"
        "$root/build/native-image-bench/kroma-enhance.rad"
        "$root/build/native-image-bench/krea2-edit.rad"
    )
fi

# mode:threads
runs=(
    ram-pinned:4
    ram-pageable:4
    ram-pagecache:4
    disk-direct:1
    disk-direct:4
    disk-direct:8
    disk-buffered:4
    disk-direct-nogpu:4
    disk-buffered-nogpu:4
)

for rep in $(seq 1 "$reps"); do
    for f in "${files[@]}"; do
        [ -f "$f" ] || { echo "skip (missing): $f" >&2; continue; }
        for r in "${runs[@]}"; do
            mode="${r%%:*}" threads="${r##*:}"
            echo "rep $rep  $(basename "$f")  $mode  t=$threads" >&2
            "$bin" --file "$f" --mode "$mode" --threads "$threads" ${EXTRA:-} | tee -a "$out"
        done
    done
done

python3 "$here/report.py" "$out"
