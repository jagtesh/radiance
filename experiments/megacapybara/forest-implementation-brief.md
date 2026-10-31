# Smallest real batched forest: implementation brief

Evidence reset, 2026-10-30: **pending / not tested on the recovered-code path**.
Earlier documentation-derived forest/coupling results are inconclusive and must
not justify this proposal or supply expected yield/latency. First recover/bound MC
forest semantics and rerun the shadow with the current sampler/verifier. The
branch-state requirements below are a Radiance implementation proposal, not a
reconstruction of MC's forest storage or a demonstrated performance win.

Prepared 2026-10-30 from the current checkout. This is follow-on work, not an implemented serving feature. Preserve the actual conditional proposal Q; argmax scores cannot substitute for its probability law. Current evidence is the [direct original block integration](mcproto/block-verifier.md) and [original CPU versus AMD RRS component](mcproto/rrs-verifier.md). The earlier E5 report/runbook is historical and supplies no accepted forest evidence.

Further recovery now includes all 22 embedded PTX modules (1,167 entries),
native forest/scheduler/history inspection, and tested deterministic/seeded
tree and RoPE AMD components. The original native engine now completes bounded
branching-forest inference with Tiny weights and explicit AMD adaptations.
See [native-forest-recovery.md](native-forest-recovery.md). Those results supply
grounded contracts for this Radiance implementation; its complete serving round
and selected-history wiring remain open.

## Scope and execution

Start with a primary spine plus **one alternate leaf**. The fused-convolution implementation currently bounds a group at eight nodes (`RU_CVT=8`); `RU_TMAX=16` is a separate staging bound, not proof of a 16-node graph. Only extend to a larger alternate continuation after branch/state/commit equivalence passes. All GPU runs and API requests must be serial under `/tmp/radiance-gpu-experiments.lock`; never rebuild artifacts loaded by a running experiment. The operator authorizes changing the deployed bundle. Keep an experimental route explicitly selected until correctness and workload evidence support promotion, with coherent ABI and rollback.

## Prerequisites that cannot be skipped

1. **Explicit tree layout.** `core/sched/batch.cpp:853` currently rejects `spec_is_tree`; around line 1156 it publishes a null parent pointer. The ABI parent field alone does not implement tree semantics. Define stable node IDs, parent-before-child ordering, logical depth/absolute position, unique physical KV row and chosen-path row map. Size all batch pools/scratch for the actual row budget.
2. **Branch-aware attention and RoPE.** The live graph still selects linear attention, deriving query positions from `ctx - qlen + qrow`. The new isolated tree instantiation in `libr4d/r4d_attn_decode_h256_gqa6.hip` masks ancestors and uses logical depth, but engine RoPE/metadata plumbing is not connected. A tree node must see the committed prefix and only its ancestors, with a depth-derived RoPE position even when several siblings share that position. Give siblings distinct physical K/V slots. Selected-path KV must be compacted or have explicit ownership/indirection before the next linear round; reject/save/restore cannot retain a sibling's pages. Audit `arch/common/attn_gated_fp8.h` graph plumbing too.
3. **GDN and convolution together.** The live graph selects fused `gdn_conv_recurrent_update`, so patching only a standalone recurrence is insufficient. Relevant source is `libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip`, with graph declaration/issue in `arch/common/rad_block_gdn_fp8.h`. The fused convolution walks a rolling linear input window; each tree node instead needs its own last `CW-1` raw inputs, gathered along ancestors plus committed history. Preserve q/k shared-head synchronization and BF16 conversion boundaries.
4. **One law-correct emitted path.** The block integration now supports an explicit linear accepted count; that is not a tree path map. A forest must consume the recovered RRS child index/forced/fallback result at each visited prefix and supply a compatible conditional child proposal law. Its probability updates differ from the linear block recurrence. Never independently sample several branch outcomes and choose the favorable one. Grammar/RNG history must correspond to each actual prefix. Commit selected hidden taps and drafter context, not all computed branches.

## Avoiding a full recurrent-state copy per node

The current anchor representation already retains normalized k, raw v, decay and beta factors (`r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip`, factor helpers near lines 130–141). For a single alternate leaf, a tree-specific fused op could:

- Run the primary chain with the existing register-resident state.
- Reread the committed anchor, replay only the alternate parent's ordered ancestor factors, then evaluate the alternate and publish its factors.
- At commit/next-round entry, replay only the selected path and install only its final convolution window.

This can avoid allocating/writing roughly 144 MiB of complete FP32 recurrent state per node. It does **not** eliminate cost: each extra branch can add an anchor read and depth-dependent replay. A second full state register array may spill. Repeated per-node reconstruction may multiply traffic/compute, so start with one fork. Current factors and markers are indexed by linear row `t`; tree node/path mappings, ownership/barriers and read-before-overwrite ordering must be explicit. Preserve the old accepted-factor reads before scratch reuse or page-marker updates. Prove factor precision and operation order against the staged/fused path rather than assuming algebraic equivalence gives numerical parity.

The 9–64-row `gemm_mxfp4a8_gemv_wide` band already exists in `libr4d/r4d_rows.cpp`, subject to geometry restrictions such as K divisibility. Audit the selected bands for every affected shape; this does not establish end-to-end cost or license bypassing headroom/critic reservations.

## Correctness and timing gates

Follow-up component work is recorded in [tree-state-components.md](mcproto/tree-state-components.md).
Parent-aware attention and fused convolution/GDN now have executable AMD fixtures,
including every-node serial comparison, strict attention sibling isolation, KV
and recurrent/convolution commit and warm GDN continuation. These component gates
do not remove the scheduler's tree refusal or establish a serving forest.

- CPU parent/path reference, including shared prefixes and adversarial sibling isolation.
- Native device equality against serial single-path evaluation for **every node**, including convolution inputs, BF16 boundaries, hidden taps and target logits. Do not test only the ultimately selected leaf.
- Root fork, deep fork, zero/short branch, all acceptance/rejection positions, bonus, EOS and string stop. Then warm next-round continuation, page shifts/markers, prefix cache save/restore, cancellation and issue-ahead.
- Prove that physical KV, recurrent factors, convolution windows, grammar state and sampler histories from rejected siblings cannot leak into the committed path.
- Verify actual op/row selection and VRAM allocations before performance. Compare the same fixture/sampler on linear coupling and the real tree, recording committed yield and whole-round cost. Require `yield_tree/yield_linear > time_tree/time_linear`, with margin over measured noise. Shadow oracle wall time is not a substitute for this timing.

The branch-correct shadow evaluates full branch prefixes and can measure multi-token continuation within its admitted forest. It is not merely a first-divergence count. Nevertheless, its supplied distributions, reconstructed probabilities and few captured contexts do not establish real forest throughput or general task quality.
