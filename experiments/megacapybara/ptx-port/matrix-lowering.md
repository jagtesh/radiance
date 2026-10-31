# Explicit AMD matrix instruction fallbacks

These are changed PTX implementations, not execution of unchanged NVIDIA MMA
instructions and not a claim of native tensor-core bitwise accumulation parity.
The original ELF and genuine tiny checkpoint remain unchanged. Native inference
correctness must pass independently before any end-to-end success or speed claim.

`lower_tf32.py` replaces TF32 `m16n8k8` with warp fragment gathers and serial FP32
FMA. The final source passes 54 guarded AMD cases against independently formed
dense matrices: one/two/nine stages, aliased or separate accumulators, multiple
warp/block arrangements, dyadic, random TF32 and cancellation operands. All output
bytes match the serial CPU FMA oracle; inputs and guards remain intact.
[Receipt](../results/20261031-tf32-lowering-final/receipt.json).
Nine previously failing recovered DeltaNet TC variants now translate/load,
without executing their unvalidated whole-kernel buffer contracts.
[Translation receipt](../results/20261031-tf32-recovered-translation-v1/receipt.json).

`lower_mxf.py` implements the recovered `mxf8f6f4`, `scale_vec::1X`, `m16n8k32`
operation for E2M1/E2M3/E3M2/E4M3 by explicitly decoding operands, selecting
per-row/per-column UE8M0 scales, gathering fragments and computing serial FP32
FMA. The numerical fixture covers finite operands with moderate scales, not all
extreme-range/subnormal/NaN outcomes. Eighty cases pass against a dense CPU oracle
across four operand types, ten scale-selector combinations and one/eight warps.
[Corrected packing receipt](../results/20261031-mxf-lowering-final/receipt.json).

The first MX fixture incorrectly used low-nibble E2M1 containers. Reviewing the
actual recovered unpack instructions caught the mistake: this MMA kind uses
central bits 2..5 of each byte. The original 80-case receipt and v1 native module
are **excluded** as arithmetic evidence; they tested a mismatched container.
No native inference used that module. V2 corrects packing. V3 additionally removes
only optional NVIDIA cache placement/eviction hints from the immutable vector
weight loads, retaining their `.nc`, vector width, address and operands. V2 still
failed actual entry loading because those hints were unsupported by ZLUDA.
The exact layouts and hints are grounded in the
[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma).

A stronger test executes four whole recovered GEMV variants (FP4/FP8 weights,
batch one/two) including original weight unpacking, shared staging, output layout,
iteration and split-K atomic accumulation. Forty-eight cases use constant weights
zero/plus-one/minus-one, varying FP8 activation rows, N=128/256, K=256/512, and
full/split K. Outputs match the independent CPU sums exactly; inputs and guards
remain intact. Twelve cases additionally pack varying FP4/FP8 codes and per-row/block scales into the recovered native layout and compare complete output against independent dense CPU matrix multiplication. Extreme scale ranges remain outside this fixture.
[Whole-kernel receipt](../results/20261031-mxf-whole-gemv-v4/receipt.json).

The current native replacement changes only eight small GEMV entries in module
015 (96 MMA instructions total); all other entry text is retained. Unsupported
large GEMM/TMA operations are not silently replaced. The native fallback must
route around them, and actual generation remains a separate gate.
[Module receipt](../results/20261031-mxf-native-module-v3/receipt.json).
All eight repaired entries translate/load through the final transformer, with
AMD code objects retained in the
[final entry receipt](../results/20261031-mxf-gemv-translation-final/receipt.json).
The large runtime PTX stays under `/tmp/mc-unchanged-translators/`; its compressed
copy is retained with the receipt. TF32 replacements for modules 004/008/019 are
[recorded separately](../results/20261031-tf32-full-modules-v1/receipt.json).

Run probes under `/tmp/radiance-gpu-experiments.lock` with
`LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib`. `migrate_ptx.py --lower-tf32` and
`--lower-mxf` record changed instructions, source hashes and AMD objects explicitly.
They only translate/load; the numerical probe scripts perform guarded execution.

`prepare_native_matrix.py --out FRESH_EVIDENCE_DIR --runtime-dir FRESH_RUNTIME_DIR`
reproduces both staged payloads exactly, checking original manifest hashes and
retaining compressed replacements. The final builder output is in
[the preparation receipt](../results/20261031-native-matrix-preparation-final/receipt.json).

The first varying-FP8 fixture used an incorrect independent input packer (K=32
tiles instead of the recovered paired K=64 layout). Its failed receipt in
`20261031-mxf-whole-gemv-final` is retained as fixture development history.
Correcting that packer made all 48 cases pass without changing runtime PTX.

The combined native run loaded and checksummed the genuine tiny checkpoint and
resolved changed GEMV kernels from the complete replacement module. It reached
real warmup generation, but the short HELLO request produced zero tokens and
an explicit non-finite-logit error. This is a failed end-to-end correctness gate,
not a successful inference benchmark. Its retained live evidence is under
`20261030-unchanged-engine-lowered-v3-hook-v2`; subsequent work instruments the
first bad tensor rather than treating successful launches as numerical proof.

## PIPE and attention follow-up (2026-10-31)

Four PIPE FP4/FP8 variants translate after MX lowering and removal of only
optional L2 cache hints on async copies; copies and synchronization remain.
[Translation receipt](../results/20261031-pipe-mxf-translation-v1/receipt.json).
Two FP4 PIPE variants (template 3/4, tile 1, false/false) additionally pass
24 complete guarded numerical cases: actual M=24/32, varying quantized weights,
N=128/256, K=256/512, full/split K. All outputs match independent CPU dense
multiplication exactly. This does not validate the FP8 PIPE variants or select
a serving winner. [Receipt](../results/20261031-mxf-whole-pipe-v2/receipt.json).
Native launch contracts were recovered through Ghidra inspection, not original
author source, under `20261031-matrix-dispatch-recovery`.

The attention verification failure was traced to a missing ZLUDA implementation
of `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16`. The source contains x2
non-transposed and x4 transposed helpers, but lacks x2 transposed.
`lower_ldmatrix.py` explicitly gathers the 16 row addresses and loads the two
vertically adjacent halfwords for each output lane. Eighteen guarded tests compare
against independent uint16 transpose coordinates and the existing x4-transposed
helper, with permuted row addresses, strides 16/32/48 and one/four/eight warps.
[Receipt](../results/20261031-ldmatrix-lowering-v5/receipt.json).
The exact layout is grounded in the
[NVIDIA PTX matrix-load ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-load-instruction-ldmatrix).

Replacing only those 64 loads makes the original `attn_verify<0,0>` entry load;
its 128 FP16 MMA instructions remain unchanged. Replacing FP16 MMA alone had
failed to repair loading. [Load receipt](../results/20261031-attn-ldmatrix-translation-v1/load.json).
The native tile additionally requires 67,584 shared bytes and its launch is
rejected on R9700. `compact_attn_shared.py` hash-pins this original entry and
consistently removes its eight-halfword row padding: Q[64,264],K[32,264],
V[32,264] become Q[64,256],K[32,256],V[32,256], totaling 65,536 bytes.
The first compaction missed folded offsets in eight zero-fill stores; those
failed whole-kernel receipts are retained and excluded. The corrected transform
changes both computed addresses and folded memory offsets.

The resulting complete original attention algorithm passes 12 guarded cases
against independent dense CPU attention: rows 1/8/16, prefixes 0/9/64, zero or
nonzero queries, linear causality and binary-tree ancestor masks (including
sibling exclusion). Outputs are compared after denominator normalization with
a 0.003 maximum-absolute tolerance; maximums are recorded per case. Inputs and
guards remain intact. This is one-sequence validation. A further 12 cases with three splits pass an
independent log-sum-exp merge against the same complete CPU attention output,
including empty splits. Paging and multiple sequences remain pending.
[Split receipt](../results/20261031-attn-verify-whole-split3-v1/receipt.json).
[Receipt](../results/20261031-attn-verify-whole-forest-v1/receipt.json).

`prepare_native_attention.py` reproducibly changes only that one entry in the
complete 208-entry module 018. It retains a compressed archive and all source
hashes. A separately validated, explicitly selected host launch adapter must
request 65,536 rather than 67,584 shared bytes for this changed kernel.
[Preparation receipt](../results/20261031-native-attn-preparation-v1/receipt.json).
Neither this preparation nor the bounded attention tests establish complete
native inference. The end-to-end correctness gate remains separate.

Full-module validation exposed an important distinction: ZLUDA compiles the
entire library PTX, so repairing only the selected attention entry still leaves
missing x2-transposed helpers referenced by 97 other entries. Preparation v2
uses `--all-ldmatrix` to lower the same operation throughout all 98 affected
entries (6,272 operations), retaining all 208 entry symbols and library globals.
Only `attn_verify<0,0>` receives shared-layout compaction and whole-kernel
validation; other entries have instruction-level evidence only. The tested
attention body is byte-identical in the isolated fixture and prepared module.
[Preparation v2](../results/20261031-native-attn-preparation-v2/receipt.json),
[contract](../results/20261031-native-attn-preparation-v2/whole-kernel-contract.json).
Native library loading and end-to-end correctness must still pass separately.

The selected native attention resource adapter subsequently passes all 12
complete attention cases through the actual fatbin hash override and both
ordinary/extended launch routes. This validates the full-module loading and
65,536-byte resource adaptation independently of serving.
[Adapter receipt](../results/20261031-unchanged-engine-attention-adapter-gpu-v2/receipt.json).

A CPU-only drafter preflight finds the same missing x2-transposed operation in
modules 009/010/016: each has 13 entries, with one TC attention entry containing
64 such loads and 128 standard FP16 MMA operations, and no cluster operations.
`prepare_native_drafter.py` prepares selective missing-load replacements while
retaining every entry and checking recovered source hashes. These draft
payloads have not been translated or whole-kernel validated and are not serving
evidence. [Preparation](../results/20261031-native-drafter-preparation-v1/receipt.json).

An additional 48 complete small-GEMV cases use actual M=8/16, matching native
FP8 prefill row tiles rather than only the earlier M=1/2 fixtures. Both FP4/FP8
weights, varying codes/scales and full/split K match independent dense CPU
outputs exactly, with guards and immutable inputs intact. Run
`gemv_lowered_probe.py --full-tile` to reproduce.
[Receipt](../results/20261031-mxf-whole-gemv-full-tile-v1/receipt.json).

## Drafter attention and live target gates

Both original module016 drafter-attention implementations pass eight complete
cases each against independent dense CPU attention. The TC path retains its
FP16 MMA operations and uses the missing-load repair; the scalar path remains
original. The tests include context-ring wraparound at position2049, mutable
`g_ctx_gap`, two sequences, reversed cache slots and all eight current draft
positions. Both complete repaired modules load, preserving globals. No speed
winner is claimed. Native wrapper0x458260 confirms TC grid33x8xsequences,
128threads/43520shared bytes, scalar256threads/59904shared bytes. Presence of
`MEGACAPYBARA_DRAFT_ATTN_V1` selects scalar.
[TC receipt](../results/20261031-drafter-attention-tc-full-v1/receipt.json),
[scalar receipt](../results/20261031-drafter-attention-scalar-full-v1/receipt.json),
[host contract](../results/20261031-drafter-attention-contract/receipt.json).

Native target-only inference now passes its bounded live gate using the genuine
790-blob Tiny checkpoint and unchanged original ELF with explicitly changed PTX
and launch adapters. Four original warmups completed. The first HTTP response
was exactly HELLO with finishstop; the second returned JSONanswer42 and stopped.
The audit reports no nonfinite producer capture and no audited kernel-lookup or
launch failure. Optional/runtime query errors are qualified separately in the
translator report; this does not claim all CUDA calls succeed. The run is an
instrumented correctness run, not a valid throughput comparison. DFlash, broad
quality, sustained workloads and the complete forest remain separate gates.
[Live target receipt](../results/20261031-unchanged-engine-native-target-v17/receipt.json).

## FP6 drafter reconstruction and bounded live gate

The genuine DFlash checkpoint uses E2M3 FP6 weights. Its header is `INTBRR`
rather than the target checkpoint's `MEGACAP`; both metadata layouts are now
read with checked offsets and blob ranges. Its source finite-encoding scan
passes. This does not validate translated FP6 matrix execution.

New complete FP6 GEMV checks fail exact CPU comparisons, including constant
weights whose packed codes independently round-trip exactly. Replaying the
same immutable inputs produces differing error locations. Expanding the
constant funnel shifts does not resolve the failure. These failed gates are
retained and excluded from correctness claims; passing FP6 instruction tests
does not establish complete FP6 matrix correctness. This original lowered
route remains excluded from native DFlash use.
[Replay diagnostic](results/20261031-mxf-whole-gemv-fp6-replay-v1/receipt.json),
[funnel diagnostic](results/20261031-mxf-whole-gemv-fp6-funnels-v1/receipt.json).

An independent scalar reconstruction now provides a tested alternative for
the four small FP6 GEMV entries. It reads the original packed FP6 weights and
scales directly, preserves the eleven-argument ABI, row/output tiling and
split-K atomic mode, and avoids warp collectives and shared staging. It passes
160 exact CPU matrix cases across both FP6 formats, actual M1/2/8/16, short
and native K25600 dimensions, varying codes/scales and full/split K.
[Full-tile gate](results/20261031-fp6-scalar-gemv-full-v1/receipt.json),
[long-K small gate](results/20261031-fp6-scalar-gemv-long-v1/receipt.json),
[long-K full-tile gate](results/20261031-fp6-scalar-gemv-long-full-v1/receipt.json).
Another 48 cases vary activation block scales independently of weight scales,
checking activation-scale indexing rather than relying on unity scales.
[Independent activation-scale gate](results/20261031-fp6-scalar-varying-xscales-v1/receipt.json).

A separate checkpoint replay uses the first and last128 rows of genuine
DFlash `fc.w` and corresponding unchanged scales. Four M1/M8 cases, each
replayed three times at K25600, match an independent CPU unpack and explicitly
rounded FP32 recurrence bit for bit. Inputs and allocation guards remain
unchanged. This validates these small GEMV operations, not complete DFlash
inference, larger-row PIPE/GEMM routes or throughput.
[Actual checkpoint replay](results/20261031-fp6-native-fc-replay-v1/receipt.json).

Native DFlash attempt v19 completes a 3,696-token prefill and reaches the real
FP6 projection, normalization and history-KV path. Its first generation then
fails with `verify step: launch (no graphs): operation not supported`, before
any completed speculative round. Audited kernel submissions report success;
the first actual runtime801 is now traced to a multirow hidden-feature copy
whose layout is not covered by the one-row copy adapter. Successful history
kernel submissions do not establish valid history inputs. This is a failed
inference gate, not DFlash success. Passing finite scans concern only the observed
producer stages.
[Native attempt](../results/20261031-unchanged-engine-linear-dflash-v19/receipt.json).

The subsequent v20 run passes a bounded native linear DFlash end-to-end gate.
The pitched D2D history-copy adapter preserves the actual row pitches and
stream ordering; independent direct/captured copy tests check full destination
bytes and gaps. All four native warmups complete. HTTP requests return exact
HELLO and JSON `{"answer":42}`, both with normal stop; the JSON request runs
six speculative rounds. The original engine ELF remains unchanged.
The observer scans actual M16 FC and history-projection outputs and reports
no nonfinite values, but does not inspect conditional proposals inside replayed
drafter graphs. This is short-task correctness evidence at context1024, not
long-prompt parity, complete forest validation or a performance measurement.
[Live DFlash milestone](../results/20261031-unchanged-engine-linear-dflash-v20/linear-dflash-milestone.json).

The capture-aware route inventory maps 30 named launch entries to seven
recovered source modules, with no unmapped names. Modified bodies remain
explicit adaptations; this inventory measures neither completion nor numerical
correctness, and its entry count is not a pipeline coverage percentage.
[Route inventory](../results/20261031-native-route-inventory-v20/receipt.json).

An isolated FP16-matrix MXF candidate is being investigated in
`lower_mxf_f16.py`. The first three primitive attempts fail function lookup
before any launch and establish no arithmetic result. The candidate is not
in a native payload. The existing scalar FP6 route remains the tested route;
no performance improvement is inferred from the candidate's use of matrix
instructions.

The candidate's fragment repacking passes 64 CPU layout cases across all four
formats, including exhaustive finite-code FP16 representability and signed-zero
bits. These check
logical matrix coordinates against the reconstructed half fragments. They
do not execute the generated instructions or validate their accumulation.
The packed half conversion used in the failed candidates has been replaced by
two ordinary half conversions plus an explicit register pack; the third device
attempt still fails `cuModuleGetFunction` with error 500 before any launch.
This excludes that conversion change as a sufficient fix, without establishing
the compilation failure's cause. Whole-kernel and checkpoint gates were not run.
[CPU layout receipt](results/20261031-mxf-f16-layout-v2/receipt.json).
The next isolated revision gives the nested scalar fallback distinct scratch
register names, preserving its instructions while avoiding nested name
shadowing. Its 64 CPU layout cases pass again; device compilation remains a
pending gate, and this is not an established diagnosis.
[Revised CPU layout receipt](results/20261031-mxf-f16-layout-v3/receipt.json).
