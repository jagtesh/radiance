# MegaCapybara selectors running on R9700

Follow-up: [full PTX and native forest recovery](../native-forest-recovery.md)
expands the initial debug-only inventory to 22 modules / 1,167 entries. It
records 125 additional support-kernel, 90 deterministic tree-builder, 270 seeded
child-reorder and 48 RoPE cases passing on AMD, plus the remaining Radiance
forest integration boundaries.
The [explicit AMD matrix and attention fallbacks](matrix-lowering.md) now also
support bounded native Tiny target-only, linear DFlash and branching-forest
HTTP inference, including two held-out long prompts capped at 64 output tokens.
The original engine ELF is unchanged; PTX and launch adaptations are explicit.
Paired greedy parity, Radiance forest serving, completed-task quality and useful
performance remain open.

2026-10-30: **the recovered selector-pairs and selector-walk PTX entries now run
on `gfx1201`.** ZLUDA v6 translated their unchanged instructions, `.version 9.0`
and `.target sm_120a` headers. The resulting AMD code objects also passed tests
loaded **directly through HIP, without a CUDA/ZLUDA library**. This is a working
isolated-kernel path, not an AMD port of MegaCapybara's inference engine.

The [C++ adapter](mc138_amdgpu.hpp), the existing recovered argument carriers,
and [executable example](hip_header_probe.cpp) have been compiled and exercised
against both translated kernels. No guessed engine object or host-method ABI is
required. All GPU executions used `/tmp/radiance-gpu-experiments.lock`; production
libraries/profiles were not changed. Llama-swap was already stopped at handoff
and has been left stopped as authorized. No commit or production integration
was performed.

## Approach results, in handoff order

1. Offline `zoc`: source pinned at
   `08b19b28b7c334936846b3aeb61a43aef053e9a1`. The offline build stopped during
   dependency resolution: the cache lacks locked `rkyv 0.8.15`. Its build script
   additionally builds ZLUDA's LLVM/lld fork, pinned at
   `9bd31e123c9fb0fd3994181e8f1662c76d9aa7b9`, rather than accepting the installed
   ROCm LLVM as a drop-in replacement. The stable archive omits `zoc`.
   We deferred the full compiler/dependency build and tried the runtime route;
   **this is not a failed translation**. The packaged `ptxas` produced a
   byte-identical PTX copy, not AMD code. Source inspection of the
   [offline build](https://github.com/vosen/ZLUDA/blob/08b19b28b7c334936846b3aeb61a43aef053e9a1/llvm_zluda/build.rs)
   explains why a separate compiler build is substantial.
2. Runtime ZLUDA: **passed** the independent smoke kernel, selector pairs, and
   selector walk. The runtime cache identifies compiler commit
   `3fe12063f4b864f39376718bb212c6b80a55cab3`, target `gfx1201`, and genuine
   AMDGPU ELF code objects. Cold module loads were approximately 62 ms for the
   smoke, 70 ms for pairs and 183 ms for walk; cache hits about 6 ms. Walk's first
   load timing is retained in `walk-probe/receipt.json`. These are separate from
   kernel timing.
3. Manual HIP reconstruction: **passed** the same bounded fixtures. This is
   semantic reconstruction from PTX, not recovered author source. It supplies
   an editable baseline; initial timings do not establish a robust speedup.
4. SCALE and 5. CPU emulation were not needed to reach the isolated-kernel
   objective. CPU scalar arithmetic remains the correctness oracle.

## Results and limitations

All receipts/logs, isolated inputs, AMD objects, ELF/symbol listings, hashes,
and failed attempts are in
[`../results/20261030-ptx-translation`](../results/20261030-ptx-translation).
Final fixture generations use distinct candidate IDs within each row so a
matching output token also identifies the sampled candidate index.

| Check | Result |
| --- | --- |
| Pair scores | Zero, signed FP32, dyadic BF16 tables; 1/3 sequences; translated PTX and HIP bit-identical to independently evaluated FP32 FMA/XOR-tree oracle |
| Walk | 9 fixtures: greedy, positive temperatures 0.7/1/1.3, top-p 0.05/0.5/0.95/1, bypass, optional-output absent/present, multiple sequences |
| Probability/RNG stress | 512 sequences x 7 steps for each of 3 flat-score settings: 10,752 draws; all paths match CPU keyed RNG; nucleus support and histogram sanity gates pass |
| Direct HIP | 8 additional pair/walk cases pass; process mappings contain no CUDA/ZLUDA libraries |
| C++ launch headers | Both recovered carriers execute through HIP and pass exact tie/score/Q/mapping checks |
| CPU tests | 8 new tests plus the existing 56-test experiment suite pass |

Every Python GPU allocation has 256-byte pre/post guards. Inputs/settings are
checked unchanged and reserved output regions checked untouched. This is a
bounded-fixture safety check, **not sanitizer proof**. No NVIDIA device execution
was available for cross-hardware comparison. Transcendental approximations can
differ: probability outputs use explicit tolerances, whereas pair-score FP32
instruction ordering is checked bit-for-bit. The flat histograms are a sanity
check, not a general certification of the RNG or all sampling distributions.

Final ZLUDA/HIP comparison: maximum sampled-Q difference from the scalar
reference was about `7.5e-9`; maximum optional selected-unit-temperature-mass
error about `1.4e-7`. Native HIP versus translated PTX probabilities differed by
at most about `4.5e-8` on those fixtures. All observed paths match.

Representative one-sequence graph-event measurements:

- Translated pairs: roughly **4.7–4.9 us**; final 3-sequence case about **7.3 us**.
- Translated walk: roughly **25–26 us greedy**, **34 us sampled** (optional mass
  output enabled). Some samples drifted downward to about 24/29 us.
- Native HIP: initial runs near the translated route; later warmed runs recorded
  about **4.2 us pairs / 24.7 us sampled walk**, but some sample series drifted.
  These are **not counterbalanced speedup estimates**.

Timing uses 128-node graphs, 8 replays per sample, 11 device-event samples, and
cache-warm repeated buffers; final runs add at least 0.3 s of warmup. Frequency
or other system-state drift is visible in raw samples; clocks were not locked.
These small synthetic tables do not measure full-vocabulary cache behavior,
production strides, model traffic, ComfyUI co-residency, completed-task quality,
or sustained serving. **No tokens/second improvement is claimed.**

## Recovered buffer contract

This contract is supported by both PTX indexing and executed fixtures; names are
our descriptive labels, not recovered original struct definitions. For `S`
sequences and codebook row counts sufficient for all IDs:

| Argument | Observed interpretation |
| --- | --- |
| p0 | FP32 base candidate scores `[S,7,16]` |
| p1 | int32 draft candidate IDs `[S,7,16]` |
| p2 | FP32 features `[S,8,256]`; selector consumes rows 1 through 7 |
| p3 | BF16 predecessor codebook `[global_rows,256]` |
| p4 | BF16 candidate codebook `[draft_rows,256]` |
| p5 | int32 mapping from draft candidate ID to global/predecessor token ID |
| p6 | Kernel reads contiguous int32 anchors `[S]`; this does **not** recover full C++ `DraftTable` layout |
| pairs p7 | FP32 lattice `[S,7,16,16]`; position 0 only predecessor slot 0 is written |
| walk p7 | Per-sequence 24-byte settings: f32 divisor at 0, f32 nucleus threshold at 4, u64 RNG key at 8, u32 bypass at 16, four unobserved bytes at 20 |
| walk p8 | int32 selected mapped token path `[S,8]`; slots 0–6 written, slot 7 untouched |
| walk p9 | FP32 actual conditional proposal probabilities `[S,7,16]` |
| walk p10 | int32 mapped candidate IDs `[S,7,16]` |
| walk p11 | Optional FP32 selected-token **unit-temperature, unfiltered** softmax mass `[S,7]` |

Pairs launch grid `(7,16,S)`, block `(256,1,1)`; walk grid `(S,1,1)`, same block.
Host wrappers at `0x458dd0` and `0x458ae0` independently corroborate these launch
dimensions; disassembly is retained. The settings' last four bytes remain
unobserved, not asserted padding.

Observed walk law: greedy first-index argmax for a nonpositive divisor;
otherwise subtract max, divide by temperature, exponentiate, apply optional
minimal descending-weight nucleus (ties keep lower index), and draw with the
recovered keyed integer mixer and 24-bit uniform. It publishes the resulting Q
plane. The optional p11 output is **not Q(selected)** when temperature/filtering
differs. Bypass writes only mapped candidates, leaving path/Q/optional output
untouched. These tests establish these **selector** behaviors; the actual host
temperature/top-p configuration and target acceptance/residual implementation
are still unverified. No full-engine DFlash2 parity claim follows.

## Reproduce without ZLUDA

From `/opt/radiance`, use fresh receipt/output directories. These commands only
load the saved target-specific AMD objects through HIP:

```sh
/opt/rocm/core-10.0/bin/hipcc -O2 -std=c++17 -Wall -Wextra -Werror \
  experiments/megacapybara/ptx-port/hip_header_probe.cpp \
  -o build/megacapybara-release/hip_header_probe

LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib \
  flock -n /tmp/radiance-gpu-experiments.lock \
  build/megacapybara-release/hip_header_probe \
  experiments/megacapybara/results/20261030-ptx-translation/amd-code/002-pairs.hsaco \
  experiments/megacapybara/results/20261030-ptx-translation/amd-code/003-walk.hsaco
```

`hip_cache_probe.py` runs the larger independent-reference suite using only
`libamdhip64.so`. See its saved `direct-hip-runtime-retry/command.json` for the
complete command. Its initial failure was the harness's legacy
`hipCtxSynchronize` returning 801, fixed by `hipDeviceSynchronize`; it was not a
kernel failure. The failed receipt is preserved. A manual HIP build initially
used an unavailable `__exp2f` intrinsic; the retry uses AMD's device exp2 builtin.

`isolate.py` reproduces entry-only inputs; `driver_probe.py` and `walk_probe.py`
compile/load PTX with ZLUDA; `extract_cache.py` preserves AMD objects and metadata;
`record_command.py` records source/input hashes, logs, exit codes and timeouts.
The latter kills the command process group on timeout so it cannot orphan a
child holding the GPU lock. Later receipts include source hashes; initial
exploratory receipts predate that instrumentation. MIT notice/license for all
derived PTX/code objects is retained in the recovery directory and result root.

## Selector comparison hypothesis (pending)

Use the now-callable **pair lattice as a forest oracle**, then compare two
isolated architectures: all-edge parallel scoring plus a compact table walk,
versus the current fused one-workgroup sequential selector. Pairs expose much
more parallelism but do more work and materialize extra scores; a net win is
not established. First test on actual captured draft tensors/codebooks and
include conversions, mapping, layout and launch costs. Radiance features are
BF16 whereas this recovered kernel reads FP32; that adaptation is not free.

Preserve Radiance's actual Q/state contract, FP64 normalization and final target
sampler law; do not substitute this kernel's optional p11 statistic for Q or
silently adopt its nucleus settings. Then test realistic codebook/cache cycling,
counterbalanced timing and actual trace-proven selector critical path before
serving integration. Full forest target-state/KV/GDN branching remains separate.
This initial selector experiment does not validate a complete engine, SCALE
path or serving TPS. Later matrix and native-engine work is recorded separately
in [matrix-lowering.md](matrix-lowering.md); its scope is broader than these
initial selector tests.

## Current native integration gates

Genuine Tiny target-only, linear DFlash and branching-forest inference pass
bounded native HTTP gates with the original ELF and explicit PTX/launch
adaptations. Two held-out long prompts reach their 64-token output caps;
same-Tiny greedy parity and completed-task quality remain separate gates.
The original lowered FP6 small GEMV
route fails exact checks and is excluded; a scalar reconstruction over the
unchanged native FP6 packing passes 160 matrix cases and repeated actual
drafter FC checkpoint replays. See the matrix report for receipts and limits.

Original unclustered multi GDN verification and selected-path compact commit
pass 84 independent chain/forest cases at capacities 1/2/4/8. These component
tests cover branch-specific recurrence and convolution state; they do not
establish scheduler integration. A shared-memory repair for capacity16 now
passes 192 cases through a complete prepared module, including original
selected-path commit. The native branching run now uses this repair and
observes a real noncontiguous selected path through a 16-node tree.
[GDN contract and receipts](../native-gdn-sequential-contract.md).
