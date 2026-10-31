# MegaCapybara native host glue recovery

The compiled executable contains recoverable host orchestration. This pass
recovers **61 native bodies and five virtual dispatch tables**, and supplies
editable C++ for selected protocols in [`host_glue.hpp`](host_glue.hpp).
**1,993 bounded comparisons pass against unchanged original native bodies.**
This is stronger evidence than decompiler output alone. It is not original
author source, a complete portable Engine class, or an integrated serving forest.

The original Linux v1.38 executable remains SHA256
`8711b19ae0dc136db545e577c045b3a908195c170b6f76c975d1417a18238843`.
Upstream MIT notice is retained in `recovered-v1.38/LICENSE.MegaCapybara.txt`.
No GPU runtime is loaded by the host comparator. The concurrent real-weight
translator test is a [separate failed inference experiment](unchanged-engine-translators/live-inference.md).

## Evidence and reproduction

- [`recover_host_glue.py`](recover_host_glue.py) extracts exact method bodies,
  dispatch slots, indirect-call sites and callback functions from the pinned
  executable. It extends the earlier 36-method native inspection to 61 bodies.
- [Static/decompilation receipt](results/20261030-host-glue-recovery/receipt.json),
  [assembly](results/20261030-host-glue-recovery/assembly), and
  [typed pseudocode](results/20261030-host-glue-recovery/decompiled) retain the
  source of every recovered contract. Decompiler types were corrected for mixed
  integer/FP32/uint64 arguments, notably `verify_tree_gpu` and RoPE wrappers.
- [`host_glue_probe.py`](host_glue_probe.py) constructs a private mapping of
  selected original x86-64 bodies with audited object views. Original bytes are
  checked unchanged before/after execution. Mapped native text is RX, constants
  R, and other pages inaccessible. Explicit backend substitutions record calls;
  unsupported graph/cache/error paths terminate rather than report success.
- [Final native comparison receipt](results/20261030-host-glue-probe-boundary-final/receipt.json)
  pins the C++ header, comparator, generated slices and executable hashes.

Run the CPU-only comparator from `/opt/radiance`, using a fresh output path:

```sh
python3 experiments/megacapybara/host_glue_probe.py --out /tmp/mc-glue-new
```

The headless Ghidra pass uses the existing isolated JDK25/Ghidra12.2 toolchain:
`RecoverForest.java`, the saved `targets.tsv`, and `-process megacapybara
-noanalysis`. Logs are retained beside the decompilation. Static scripts never
launch the engine or its initialization routines.

| Comparison | Passing checks | What is compared |
| --- | ---: | --- |
| Target verification enqueue | 256 | Forward/normalization/head/argmax/top-k order, arguments, copies; 2048/5120 families; split/non-split; tree outputs on/off; 1/8/16/120 rows; stride0/8/-8/-16 |
| Batched tree scores | 6 | Walk bypass during proposal, selector-pair arguments, full lattice/ID readback sizes, completion event; 1/3/15 sequences; direct/virtual stream access |
| Context update, direct route | 24 | Target-ready event, drafter-stream wait, 360-byte staging copy, context enqueue, ready event; staging index wrap; >64 rows |
| Context snapshot/restore | 36 | Per-layer K/V source/destination offsets, 4 MiB copies, slot offsets, event ordering; 0/1/4 layers |
| Single-request packing | 24 | All 40 request bytes, including FP32 controls, 64-bit key, and zero-initialized opaque bytes in this wrapper |
| Host forest child rows | 768 | FP64 weights, sorted candidate IDs, reach masses, depth, complete frontier heap after each insertion; ties, random scores, zero/nonzero factors/masses, allocation/reserve paths |
| Selected forest commit | 864 | Path staging, selected tap copies, history callback, state callback, KV plane/width/stride selection; 1/3/15 sequences, two model families, six native format-code branches, root-only/linear/alternate paths, staging counter wrap |
| History commit callbacks | 15 | Original forest callback dispatches exact arrays to `add_context_rows`; original tree callback dispatches accepted count/current position to `add_context` |

Object guards and unchanged regions are checked in the applicable fixtures.
Recording backends do not execute CUDA kernels, move actual KV tensors, or
validate GPU memory visibility. The host child comparator uses explicit local
`exp`, allocation and memory-move support; its probability comparison is not a
new NVIDIA-versus-AMD transcendental or full RNG-parity claim.

The first comparator attempt had a compiler warning treated as an error. A
later commit comparison caught an incorrect assumed native KV-format mapping;
the retry uses the actual rodata switch table at `0x650bc0`. Failed attempts
remain in distinct receipt directories. They are harness/reconstruction fixes,
not model-quality or performance findings.

## Recovered dispatch and round protocol

Engine field `+0x4120` supplies the decoder and `+0x4128` the speculator in the
inspected methods. The five tables cover Decoder, FlashDecoder, Drafter,
Drafter35 and DrafterFlash. These are observed ABI facts for the pinned binary,
not a portable C++ class declaration.

| Object | Vptr-relative slot | Resolved method |
| --- | --- | --- |
| Speculator | `0x20` | `set_slot` |
| Speculator | `0x28` / `0x38` | `add_context` / `add_context_rows` |
| Speculator | `0x48` / `0x50` | `save_context` / `restore_context` |
| Speculator | `0x58` | `propose_batch_async` |
| Speculator | `0xa8` | `tree_scores_async` |
| Speculator | `0xb0` / `0xb8` | Device pair scores / candidate token accessors |
| Decoder | `0x170` | Target stream |
| Decoder | `0x178` / `0x180` | `verify_batch` / `verify_ragged` |
| Decoder | `0x188` | `commit_batch` |
| Decoder | `0x190` / `0x198` | `verify_tree_gpu` / `commit_path` |
| Decoder | `0x1a0` / `0x1a8` | `verify_forest` / `commit_forest` |

`round_forest` directly calls the original RRS verifier. It uses the decoder's
`verify_forest` and `commit_forest` virtual slots; the latter receives a captured
callback that invokes the speculator's `add_context_rows`. `round_tree` uses
device pair-score/ID accessors, `verify_tree_gpu`, RRS, and `commit_path`, with
a separate callback to `add_context`. These routes are not interchangeable.

The successful forest commit protocol, directly exercised from original code:

```mermaid
flowchart LR
    A[Stage selected node indices] --> B[Compact selected hidden taps]
    B --> C[Update drafter history]
    C --> D[Clear pending forest flag]
    D --> E[Commit recurrent state]
    E --> F[Compact selected KV planes]
```

The pending flag clears **after** history callback invocation and **before**
state commit. Moving history update after KV/state commit changes the native
protocol. The editable header preserves the observed order. Inputs to its
commit emitter must already pass native-equivalent parent/path validation;
it models successful calls, not the original exception machinery.

## Request and child-generation contracts

`Drafter::propose_async` at `0x238fc0` packs a 40-byte request:

| Byte offset | Observed data |
| --- | --- |
| `0` | Current draft slot, int32 |
| `4` | Anchor token, int32 |
| `8` | Context position, int32 |
| `12` / `16` | Two FP32 sampling controls (divisor and nucleus threshold at their consumer) |
| `20` | Four opaque bytes, zero in this single-request wrapper |
| `24` | uint64 key |
| `32` | Eight opaque bytes, zero in this wrapper |

`propose_batch_async` fills a 360-byte six-plane, stride-15 draft table and
24-byte per-sequence selector settings. Its first table planes receive anchor,
position and slot from these requests. Unknown plane semantics are kept explicit
in the editable carrier rather than presented as a complete recovered struct.

`tree_scores_batch_async` temporarily sets the drafter's walk-bypass flag at
`+0x38`, invokes proposals, resets it, launches selector pairs, copies
`sequences * 7 * 16 * 16` FP32 scores plus `sequences * 7 * 16` IDs back to host,
then records completion. This explains how the host forest receives a lattice
without independently committing a sampled linear walk.

The host's child-construction lambda at `0xd79e0` is now directly executed and
reconstructed. It computes FP64 softmax over **all 16** candidate scores, sorts
by descending weight, writes sorted reach masses into a 200-byte child record,
then inserts the highest remaining child into a 16-byte frontier heap record.
Tie cases in the bounded fixtures preserve candidate index order. Multiplying
by incoming reach mass occurs before normalization division; the header keeps
that operation order. This is separate from the recovered GPU tree constructor's
FP32 arithmetic and optional Gumbel child reordering.

In the inspected host RRS call path, the child subset and full 16-way proposal
distribution are distinct inputs. The caller reconstructs the full conditional
distribution from the original lattice before RRS. Pruning children does not
justify renormalizing Q over only the admitted subset. The complete forest's
selection/budget/forced-child behavior still needs combined route validation.

## RoPE, taps and history

Native `Decoder::forward` at `0x2194e0` stages tokens and a `0xc88`-byte target
table, optionally stages ragged drafts or builds a device tree, and then enters
the layer loop. For more than 96 rows it precomputes RoPE pairs; smaller batches
use the attention-preparation path's inline computation. The RoPE wrapper and
mixed float/integer argument types are now recovered correctly.

The forest depth/ancestor table contract was already recovered. A specific
remaining gate is verifying depth-derived positions across the **inline and
precomputed (>96-row) routes**. The recovered table kernel's simple row-position
path must not be assumed to implement all branch-depth semantics merely because
its isolated trigonometry passes. No large-forest position parity is claimed.

Tap capture is concrete: when `tap_layer + 1 == current_layer`, forward issues
a 2D copy from the residual rows into the selected tap column. Source row pitch
is `hidden * 4`, destination row pitch is `tap_count * hidden * 4`; the tap-column
offset is `tap_index * hidden * 4`. Thus five target layers produce row-major
25600-feature vectors at hidden5120. This is the input `enqueue_context` projects
into drafter context, not an arbitrary final hidden-state substitute.

Native context update records readiness on the target stream, waits on the
drafter stream, copies one complete draft table from a 256-entry staging ring,
and enqueues context work. For <=64 rows it has graph-cache/capture/retry logic;
the dynamic comparison here bounds itself to the direct >64-row route.
Graph-cache logic is recovered as pseudocode/callbacks, not dynamically matched.

Context save and restore synchronize through a draft-context-ready event, then
copy each drafter layer's K and V using `slot * 0x400000` offsets and two
4 MiB blocks per layer. The packed snapshot advances 8 MiB per layer. Those
are the native model's observed capacities; a Radiance adapter must use its
own storage sizes and preserve the protocol, not blindly allocate this layout.

The forest history callback at `0xd4e00` passes sequence count, cumulative row
offsets, longest selected length and three per-sequence arrays to the virtual
`add_context_rows`. The single-tree callback at `0xd4dd0` passes selected count
and the conversation's current context position to `add_context`. Both callbacks
are exercised directly, including their captured argument indirections.

## Remaining work

This pass recovers useful, testable glue; it does not finish the entire host
engine. Still open: complete forest scheduling/budget and child-admission control,
forced-child/stochastic policy integration, graph-cache/error recovery, mixed
batch RoPE positions, complete conversation/RNG/filter lifecycle, and the actual
Radiance backend adapters for one complete speculative round. GPU arithmetic and
selected-path state correctness remain separate gates from host-call agreement.
The existing linear route remains the serving reference.
