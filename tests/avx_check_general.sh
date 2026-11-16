#!/bin/sh
# avx_check_general.sh CHECK LIBREF SUBSET [LIBAVX]
#
# rad-avx-check as a general host-library checker, run on tests/avx_subset_plugin.cpp (part of
# libref, named "subset"):
#   1. it passes although the library lacks three of libref's ops, lists them, counts the f16
#      rmsnorm cases its constraint excludes and the hand-built cases for ops it does not serve, and
#      runs one pass at the library's own level with no file-backed gather;
#   2. a row that declines a geometry libref serves still fails.
set -u
CHECK=$1; REF=$2; SUBSET=$3
export RAD_SUBSET_OF="$REF" OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
fail() { printf 'FAIL: %s\n' "$*"; printf '%s\n' "$out" | tail -30; exit 1; }
has() { printf '%s\n' "$out" | grep -q -- "$1" || fail "missing: $1"; }
lacks() { printf '%s\n' "$out" | grep -q -- "$1" && fail "unexpected: $1"; return 0; }

out=$("$CHECK" --ref "$REF" --avx "$SUBSET" 2>&1); rc=$?
[ $rc -eq 0 ] || fail "exit $rc for a library that lacks ops"
has "checked as a host library"
has "3 of libref's ops have no host row here"
gaps=$(printf '%s\n' "$out" | grep -A1 "not checked:" | tail -1)
for op in softmax sample_merge_topk dflash_select; do
  printf '%s\n' "$gaps" | grep -qw "$op" || fail "$op is not listed as a gap"
done
has "== subset =="
has "admitted by no row's constraints"
has "for ops subset does not serve"
has "^PASS\$"
lacks "== level"
lacks "embed_lookup_q from a file"
lacks "COVER "

out=$(RAD_SUBSET_DECLINE=gemm_nt "$CHECK" --ref "$REF" --avx "$SUBSET" --op gemm_nt 2>&1); rc=$?
[ $rc -ne 0 ] || fail "exit 0 although gemm_nt declines every launch"
has "DECLINED"
has "^FAIL\$"
# 3. libavx's own contract (the user's ruling of 2026-11-16: the eight libref ops libavx does not
#    implement are exempt, by name, in rad-avx-check). With LIBAVX given:
#    a. libavx itself passes its coverage, and the eight are listed as exempt, not as missing;
#    b. libavx with one more op missing (this plugin over libavx.so, named libavx, softmax dropped)
#       still fails, naming that op: the exemption covers the named eight and nothing else;
#    c. an exemption for an op the library does serve fails too (this plugin over libref, named
#       libavx: all eight are served), so the list cannot outlive its reason.
if [ $# -ge 4 ]; then
  LIBAVX=$4
  out=$("$CHECK" --ref "$REF" --avx "$LIBAVX" --op softmax 2>&1); rc=$?
  [ $rc -eq 0 ] || fail "exit $rc: libavx fails its own coverage"
  has "0 op(s) missing, 8 exempt by name"
  for op in dequant_w4 lora_shrink_offset lokr_mix attn_dense_ref_bias gdn_conv_update_tree \
            gdn_recurrent_update_tree gdn_conv_recurrent_update_tree flow_euler_patch; do
    printf '%s\n' "$out" | grep -q "^EXEMPT  $op " || fail "$op is not listed as exempt"
  done
  lacks "^COVER "

  out=$(RAD_SUBSET_OF="$LIBAVX" RAD_SUBSET_NAME=libavx RAD_SUBSET_DROP=softmax "$CHECK" --ref "$REF" --avx "$SUBSET" --op rmsnorm 2>&1); rc=$?
  [ $rc -ne 0 ] || fail "exit 0 although libavx lacks softmax, which is not exempt"
  has "^COVER   softmax "
  has "1 op(s) missing"
  has "^FAIL\$"

  out=$(RAD_SUBSET_OF="$REF" RAD_SUBSET_NAME=libavx RAD_SUBSET_DROP= "$CHECK" --ref "$REF" --avx "$SUBSET" --op rmsnorm 2>&1); rc=$?
  [ $rc -ne 0 ] || fail "exit 0 although the exempt ops are all served"
  has "^STALE   dequant_w4 "
  has "^FAIL\$"
fi
echo "avx_check_general: ok"
