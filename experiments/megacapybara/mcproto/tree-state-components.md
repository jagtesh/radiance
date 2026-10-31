# Branch-state components for a recovered-verifier forest

2026-10-30. These are experimental AMD components sharing Radiance's existing
attention and fused GDN arithmetic. They complement the directly compared
[recovered RRS verifier](rrs-verifier.md); they are not a complete inference forest,
a recovered MC storage layout, or a measured throughput improvement. Weights and
their MXFP4/BF16/FP8 representations are unchanged.

## Fused convolution and recurrent state

The existing GDN template now has an explicit tree instantiation. Parents precede
children and are local to a sequence; `-1` names the committed anchor. The group
is bounded at eight nodes by the folded convolution's `RU_CVT`, independently of
the other recurrence staging bound of 16.

Each node's convolution reads the current raw projection, its last ancestors and
the committed three-input history. It preserves the existing tap order, SiLU,
immediate BF16 rounding, shared q/k heads, normalization, gate and quantizer. On a
fork the recurrent update reads the parent's full FP32 state; a primary-chain
continuation keeps its state in registers. Every node writes a distinct full
state slot. The committed anchor and convolution history are immutable throughout
the forward. A separate commit copies only the chosen state and its last three
raw inputs into separate destinations; selection `-1` rolls the whole round back.

The [GDN receipt](../results/20261030-mc-tree-gdn-final/receipt.json) passes
32 fixtures, 204 nodes and 244 selected-path/rollback commits. Every node's full
state, BF16 output, FP8 codes and FP32 scales match pre-change Radiance evaluation
of that node's complete serial path **byte for byte**. The default linear template
also matches the pinned pre-change body. Fixtures cover 6/2 and production 48/16
value/key heads, two input seeds, root/deep forks, multiple roots, a full chain,
binary topology, ragged sequences and an empty sequence. Three invalid-parent
cases leave all buffers unchanged. Allocation guards, immutable inputs and
untouched anchors pass.
All 240 admitted warm-continuation cases also match full serial evaluation of the
selected path followed by a fresh token, including the next full state, BF16
output, FP8 codes and scales. This covers rollback to the old anchor as well as
fork selection; eight-deep paths omit a ninth-token same-launch reference because
that exceeds the existing folded-convolution bound.

This deliberately spends memory to establish ownership. At the Swift geometry,
one full state is approximately 144 MiB across its GDN layers, per sequence.
An eight-node round plus its anchor therefore needs roughly 1.27 GiB of full
FP32 recurrent slots per sequence, before other scratch. No serving allocation
or headroom claim is established. The normal engine's compressed anchor/factor
representation, page-shift markers and prefix-cache save/restore are separate
integration work. The component comparator uses the per-candidate full-state
form; it does not validate a tree on compressed factors.

## Attention and physical KV

The decode body accepts a compile-time tree view containing per-query ancestry
bits and logical depths. It retains the committed prefix, admits only each
query's own ancestors/self from the physical KV tail, and applies sliding windows
to logical positions. Siblings can share a logical position while occupying
distinct physical rows. No `R4DArgs` or public plugin ABI change is needed for this
component entry. The ordinary template remains its default instantiation.

The first strict isolation test caught a small numerical dependency on masked
sibling keys (up to `0.0009765625` in the diagnostic). The mask itself excluded
those scores, but another query could trigger a wave-wide lazy-softmax rescale.
Rebasing the unaffected row changed its FP16 probability rounding. The tree
instantiation now decides whether to rebase from that row's own paired-lane
maximum. It still uses wave-wide control for the matrix work. Ordinary linear
behavior is preserved and checked against the old body. This is not a claim that
the former small numerical difference was an unbounded probability or memory leak.

[Attention receipt](../results/20261030-mc-tree-attn-final/receipt.json): 96 fixtures,
624 nodes and 752 KV path commits pass. Coverage includes BF16 and production
FP8 caches, FP16/FP32 split partials, 1/2/4/16 splits, shuffled physical pages,
prefixes 0/1/15/16/29/257, root/deep forks, ragged/empty sequences, and windows
0/1/3/32. Every node is compared with the pre-change kernel on its compact serial
KV path and an independent FP64 softmax calculation. The predeclared numerical
gate is relative L2 < 0.006 and elementwise absolute error <=
`0.01 + 0.014*abs(reference)`. Maximum observed relative L2 is 0.002017 and maximum
absolute error is 0.008731. This kernel already uses approximate FP16 matrix
arithmetic, so tree-versus-serial attention is not asserted bit-identical.

All 624 stricter isolation tests change **every invisible finite K/V row** to
large finite values and require the queried output to stay byte-identical.
These pass after the row-local rescale change. All 752 selected-path/rollback KV
commits match every destination byte, including untouched padding, with shuffled
source and destination page tables. Separate destinations avoid source overwrite
hazards; this first implementation also copies prefix rows, which serving could
retain. Inputs and guards pass. Failed intermediate attention receipts `v1` and
`v2` are retained; the final pinned-build receipt supersedes them. The preceding
`v3` and GDN `v1`/`v2` receipts preserve the incremental coverage.

## Remaining integration boundary

No tree request is enabled in the scheduler. `spec_is_tree` is still refused.
These tests supply validated parent/depth/mask metadata and already formed query
and cache values; they do not prove engine RoPE-position plumbing. The next
serving implementation must connect:

- A law-compatible child proposal policy and actual conditional Q to RRS.
- Parent/depth/physical-slot metadata, RoPE, batch row budgets and all op bands.
- The full-state tree GDN pool, target attention and deferred selected-path commit.
- Selected hidden taps, drafter context, grammar and request RNG histories.
- EOG/string stops, issue-ahead, cancellation, cache persistence and next-round
  ownership, including rejected siblings and page boundaries.

The ordinary `libr4d` bundle rebuild passes across its attention geometries and
fused GDN entry points. A [serving regression](../results/20261030-mc-block-serving-final/receipt.json)
after that rebuild matches the previous block-verifier run's complete greedy and
sampled messages exactly and passes both modes' stop/tool/continuation checks.
This proves retained linear behavior for those fixtures; it does not enable a
tree in the engine.

The smallest first forest must shorten the primary path enough to fit one
alternate leaf within the eight-node fused-convolution bound. A larger tree
requires extending and retesting that bound or choosing another verified route.
Compare whole-round cost and useful committed output only after these gates.
Retain a faster Radiance subsystem wherever it meets the behavior contract;
correctness comes before either subsystem's timing.

## Reproduce

The [final build receipt](../results/20261030-mc-tree-build-final/receipt.json)
records the compiled components and commands. The build helper pins the serial reference to commit `ce6875a`, writes stock
snapshots into a fresh build directory, and compiles independent shared libraries.
It does no GPU work and never rebuilds a loaded serving bundle.

```sh
python3 experiments/megacapybara/mcproto/tree_probe_build.py --out NEW_BUILD_RECEIPT
# Read build_dir from NEW_BUILD_RECEIPT/receipt.json, then run each probe serially:
LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib \
  flock -n /tmp/radiance-gpu-experiments.lock \
  python3 experiments/megacapybara/mcproto/tree_gdn_probe.py \
    --build-dir BUILD_DIR --out NEW_GDN_RECEIPT
OPENBLAS_NUM_THREADS=1 LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib \
  flock -n /tmp/radiance-gpu-experiments.lock \
  python3 experiments/megacapybara/mcproto/tree_attn_probe.py \
    --build-dir BUILD_DIR --out NEW_ATTN_RECEIPT
```

Each receipt hashes the libraries, pinned snapshots and source inputs. Component
checks do not establish full-model completed-task quality or a general speedup.
