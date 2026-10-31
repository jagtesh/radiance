# Native FP6 drafter compatibility

The genuine DFlash2 checkpoint uses FP6 E2M3 matrices, including its
5120×25600 context projection. Earlier whole-GEMV checks covered FP4/FP8;
instruction-level FP6 checks alone did not validate this checkpoint route.

New full-kernel FP6 tests caught wrong and nondeterministic results with
unchanged inputs. The original unpack/shared staging plus scalar MMA lowering
cannot be accepted for FP6. Repeated outputs differed despite immutable
input tensors and guards. Those failures are excluded from inference and
performance claims.

Two separate instrumented diagnostics preserve the failing real input bytes.
The first dumps A/B/scale registers before all eight MMA sites: every operand
matches the independent native-layout expectation, while outputs remain
wrong. Adding post-MMA accumulator stores makes all three output replays
correct, as well as all captured operands/accumulators. Instrumentation changes
scheduling/register pressure, so it is diagnostic evidence of sensitivity,
not a repaired implementation or proof of the exact backend fault.
[Operand dump](../results/20261031-unchanged-engine-fp6-operands-v1/receipt.json),
[post-MMA dump](../results/20261031-unchanged-engine-fp6-operands-post-v1/receipt.json).

A separate scalar reconstruction avoids the affected warp/shared staging.
It reads the original packed FP6 bytes and scale swizzles directly, retains
the native eleven arguments and output tiling, and implements split-K atomic
accumulation. No checkpoint conversion or tensor mutation is required.
The parent port work validated160 synthetic full/small/long-K cases, including independent
activation-block scale variation, then
first/last128 rows of the genuine FC matrix at K25600 and M1/8, each repeated
three times:12 outputs exactly match independent CPU unpacking and serial
FP32 FMA/256-term partial accumulation. Input bytes and guards remain intact.
[Real-checkpoint gate](../ptx-port/results/20261031-fp6-native-fc-replay-v1/receipt.json).

The selected full015 variant replaces exactly four small FP6 entry bodies
(formats2/3 and tiles1/2). All other entry bytes and non-entry declarations
remain identical to the preceding corrected module, including its FP4/FP8
repairs. Replacement SHA256 is
`6499a8d840d888b14248f4c750e662f1fc94aaf9a845d1e77ff46de46f2682b1`.
[Build/diff receipt](../results/20261031-unchanged-engine-fp6-payload-v2/receipt.json).
The actual original fatbin, hash-selection hook and complete replacement
module load all eight small GEMV symbols successfully.
[Full-module gate](../results/20261031-unchanged-engine-fp6-fullmodule-v1/receipt.json).

This is a small-GEMV compatibility repair. Drafter context projection uses
a hardcoded native helper: M≤64 selects GEMV; M>64 selects GEMM, independently
of the target GEMM_ROWS flag. M17..64 may select PIPE/TILES families. One
conversation's draft block uses M8. Actual native route traces and finite
proposal/output gates remain necessary before claiming DFlash inference.
