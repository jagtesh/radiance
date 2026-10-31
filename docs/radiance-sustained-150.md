# Swift 27B + DFlash2: sustained 150 tok/s work

2026-10-31. **The objective is not yet achieved.** The native Radiance scheduler
still refuses tree batches. Component gates below do not establish a serving
forest, end-to-end sampling parity, or a throughput improvement.

The starting tree, including prior native MegaCapybara experiments, was committed
as `b0105c8f`. New work uses isolated build directories and the same Swift
checkpoint. No deployed process or model file has been replaced.

## Implemented and checked

- `--dflash-mode linear|mc-block|forest` and `--dflash-tree-nodes 8|16` are parsed,
  validated and shown in configuration output. Defaults are linear/eight.
  `mc-block` enables the existing recovered block verifier without an environment
  override. Explicit CLI mode takes precedence over the deprecated override.
  Unsupported drafter/TP configurations log linear fallback. `forest` is refused
  at engine startup pending actual scheduler and commit integration; sixteen-row
  execution is not enabled merely by accepting its configuration value.
- An isolated Release native bundle builds at `build/sustained-150/native` with
  ABI 28 across the engine and plugins. No public ABI layout was changed in this
  iteration. The mc-block serving smoke log confirms the requested/effective mode
  and loaded plugin versions. Configuration, advance and DFlash coupling host
  suites pass. These are separate from GPU validation.
- The fused convolution/GDN component has an experimental compact tree variant.
  Contiguous paths retain the recurrent state in registers. A fork reloads the
  immutable anchor and replays its ancestors in root-to-leaf order. Each node
  publishes normalized keys, raw values, decay and beta in separate FP32 factors.
  Selected-path commit reconstructs only the chosen state and convolution tail
  into separate destinations. Factors remain owned until commit completes.
- The compact fixture actually allocates one full anchor per sequence, with
  guards, rather than retaining unused per-node states. It passes 32 fixtures,
  204 every-node output comparisons, 244 commits and 240 warm continuations
  against pre-change serial arithmetic, byte for byte. Three malformed-parent
  forward cases and five invalid commit cases leave outputs unchanged.
  [Final GPU receipt](../experiments/megacapybara/results/20261031-compact-tree-gdn-final/receipt.json).
- The shared without-replacement proposal ranking and recovered RRS pass a
  completed two-token distribution test: 196,608 sequences across one, two and
  four children per parent, with fallback draws included. The largest cell
  deviation is 3.678 standard deviations against a predeclared limit of 7.
  The second target/proposal distribution depends on the actual first token.
  This tests finite proposal/verifier composition, not the scheduler, arbitrary
  tree admission policies, model quality, or original RNG identity.
  [Law receipt](../experiments/megacapybara/results/20261031-forest-completed-law-v1/receipt.json).
- The rebuilt mc-block plugin passes 76 GPU fixtures / 2,432 sequence blocks,
  including fallback and explicit accepted-prefix handling.
  [Block receipt](../experiments/megacapybara/results/20261031-sustained-block-gpu-v2/receipt.json).

The compact representation uses 648 FP32 factors per node/head versus a
16,400-value full-state slot in the reference. This is a storage reduction, not
a serving speedup. Compiled eight-row metadata reports wave32, 13,408 bytes LDS
for both tree variants, 247 VGPRs for compact versus 216 for full-state, and
64 bytes private storage for both. The separate compact replay commit uses
145 VGPRs and no private storage. Register pressure and replay traffic must be
included in timing, not assumed away.

The isolated forward-plus-selected-commit timing probe cycles 32 independent
state sets through a captured graph. Its three eight-node topologies measured
821–847 microseconds with full states and 106–120 microseconds with compact
replay. Payload allocation across the cycling fixtures fell from 1,032,651,520
to 258,409,216 bytes. These measurements include convolution, recurrence,
normalization/quantization and selected state/convolution commit, but **exclude
weights, attention, drafter, sampler and scheduler**. They therefore establish
an improvement over this full-state component reference only. The series show
within-run drift; they are not a precise serving speedup estimate.
[All timing samples](../experiments/megacapybara/results/20261031-compact-tree-cycling-timing/receipt.json).

## Measurement workflow

See [the native runner and profiles](../experiments/megacapybara/sustained/README.md).
Six fixed approximately 2K-token prompts cover coding/reasoning, each under greedy
and temperature 1 / top-k 20 / top-p .95, with medium thinking, 4K output caps,
five repeats, separate warmups and natural EOS. The compiled runner saves exact
prompts/hashes, native token IDs, complete text, interval rates, final timings
and scheduler counter differences. The launcher pins model/plugin/executable
hashes and periodically samples VRAM while preserving the critic slot.

The 128-token smoke results are excluded from sustained-throughput conclusions.
The first partial 4K run is also exploratory: host compilation overlapped its
early samples, so it was stopped and its receipts retained. Neither supports
promotion. The quiet-host deployed baseline completed all 60 requests, each
producing 4,096 tokens, without failures or early stops:

| Workload | Greedy median tok/s | Sampled median tok/s |
| --- | ---: | ---: |
| Coding | 139.663 | 133.737 |
| Reasoning | 143.674 | 118.772 |

[All samples and interval rates](../experiments/megacapybara/results/20261031-sustained-deployed-v2/measurements/analysis.json).
[Interval aggregation](../experiments/megacapybara/results/20261031-sustained-deployed-v2/interval-summary.json)
retains burst-aligned nominal 512-token windows and distinguishes the first
window's prefill cost. It does not discard a full window merely because burst
alignment makes its actual token span slightly shorter than 512.
Across 18,970 periodic VRAM observations, the minimum observed free memory was
6,556,160,000 bytes (6.106 GiB), with no telemetry errors. Live `/server_info`
confirms normal concurrency one and reserved critic concurrency one. Greedy
repeats checked during the run matched native token IDs exactly.

Whole-request scheduler deltas give median charged rounds of approximately
31.94–32.37 ms. Median committed-token yields are 4.457 coding greedy, 4.325
coding sampled, 4.587 reasoning greedy and 3.842 reasoning sampled. Holding
those round durations fixed would require approximately 4.79–4.86 tokens per
round for 150 tok/s. These are measured-gap calculations, not a forecast that
branching will attain them. [Round-gap receipt](../experiments/megacapybara/results/20261031-sustained-deployed-v2/round-gap.json).

The matched experimental mc-block comparison was stopped after greedy parity
failed: storage-log first diverged at token index 3,378 and DAG at 2,114
(zero-based). Cache matched. This plugin overrides both proposal selection and
verification, so these failures do not isolate the block verifier. Its partial
throughput samples do not qualify for promotion. Receipts remain in
`experiments/megacapybara/results/20261031-sustained-experimental-block-v1`.
The rebuilt linear comparison reproduces the same coding divergences, and also
diverges on reasoning-schedule at index 1,922 and reasoning-inference at 2,457.
Cache and quorum match. Thus the combined plugin is not required to reproduce
the mismatch. [Six-prompt parity receipt](../experiments/megacapybara/results/20261031-native-linear-greedy-parity-v1/greedy-parity.json).
The rebuild includes an earlier change from BF16 to FP32 drafter-selector
features. Restoring only that feature projection/storage precision in an
isolated ABI-28 architecture restores exact deployed greedy parity on all six
prompts (one 4,096-token repetition each). This isolates the observed suite
divergence to that precision change; it does not establish general sampled
correctness. [BF16 ablation receipt](../experiments/megacapybara/results/20261031-selector-bf16-greedy-parity-v2/greedy-parity.json).
Deployment uses ABI 27 and the rebuilt bundle ABI 28, so binary components are
not mixed across those versions. The ablation is reproducible with
`experiments/megacapybara/sustained/build-selector-ablation.py` and leaves both
existing bundles intact.
The combined block candidate with BF16 features completed all sixty sustained
requests, each producing 4,096 tokens, with no failures or early stops. All 30
greedy outputs match the deployed bundle exactly.

| Workload | Sampling | Deployed median tok/s | Candidate median tok/s |
| --- | --- | ---: | ---: |
| Coding | Greedy | 139.663 | 139.656 |
| Coding | Sampled | 133.737 | 134.357 |
| Reasoning | Greedy | 143.674 | 143.741 |
| Reasoning | Sampled | 118.772 | 127.708 |

Every group remains below 150. The sampled point estimates improve by 0.46%
and 7.52%, but neither passes the within-run variation screen: the nominal
98.75% bootstrap ratio intervals include one. Five repeats also cannot rule out
order, thermal or workload effects. **No candidate is promoted.**
[All samples](../experiments/megacapybara/results/20261031-bf16-block-sustained-v2/measurements/analysis.json),
[variation and greedy parity](../experiments/megacapybara/results/20261031-bf16-block-sustained-v2/variation.json),
[intervals](../experiments/megacapybara/results/20261031-bf16-block-sustained-v2/interval-summary.json).
The candidate's 18,623 periodic VRAM observations have a minimum free memory of
6,500,716,544 bytes (6.054 GiB), with no telemetry errors and the critic slot
reserved. Charged rounds are approximately 31.93–32.20 ms; median yields range
from 4.108 to 4.587 committed tokens, while 150 tok/s would require approximately
4.79–4.83 at those durations. [Memory](../experiments/megacapybara/results/20261031-bf16-block-sustained-v2/memory-summary.json),
[measured round gap](../experiments/megacapybara/results/20261031-bf16-block-sustained-v2/round-gap.json).

A separate instrumented run reports 23,468.472 ms of cumulative operator time:
18,260.823 ms target projections, 1,942.868 ms drafter operations, 1,227.616 ms
convolution/recurrent state, 495.187 ms attention/positions and 130.886 ms
sampling/verification. The remainder is other operations; recorded lane waits
add 1,491.812 ms. These totals include prefill and warmup and use heuristic op
categories; they are not decode-round attribution or a serving speedup estimate.
Commit and host submission gaps are not separately measured by this profile.
[Every operator row](../experiments/megacapybara/results/20261031-bf16-block-profile-v1/operator-summary.json).

A bounded native completion trace separately identifies the actual projection
dispatch as `r4d_gemm_mxfp4a8_gemvw_kernel<true,1,1>`: 1,645 dispatches,
including 1,017 graph replays, account for 122.126 ms of recorded GPU time.
Disassembly of the exact pinned plugin contains eight static
`v_wmma_f32_16x16x16_fp8_fp8` instructions in this kernel. Its code-object
metadata reports wave32, 66 VGPRs, 34 SGPRs, 8 KiB LDS and zero spills or private
segment bytes. This establishes that serving already uses a WMMA projection;
the separately compiled decode kernel is not evidence of the active route.
These are diagnostic timings and static instruction counts, not a speedup or
dynamic instruction count. Uncovered trace intervals include unrecorded work
and cannot be assigned entirely to host submission.
[Pinned route and ISA receipt](../experiments/megacapybara/results/20261031-bf16-block-native-route-v1/active-projection-isa.json).

The separate completed-answer screen uses the same six approximately 2K prompts,
both sampling modes and a 16K cap, with one repeat. All twelve requests reach
natural EOS and contain final-answer text. All twelve fail the recorded quality
assessment. Unmodified generated Python tests fail or time out; both generated
C++ log implementations fail syntax checks and have recovery/layout defects.
The quorum answers miss the new-old read counterexample. The scheduling answers
have inconsistent state transitions or inadmissible bounds. The causal-inference
answers contain invalid formulas or numerical counterexamples. Each assessment
is tied to its output hash, with extracted code and test/compiler logs retained.
[Completed-answer receipts and assessments](../experiments/megacapybara/results/20261031-bf16-block-completed-answers-v1/quality-summary.json).
These failures are not attributed to an engine regression: no matched deployed
completed-answer comparison has been run. CPU checks overlapped later answer
generation, so this screen's reported TPS is not a throughput comparison.
The checkpoint and generated outputs were not repaired or replaced.

## Remaining integration gates

The proposal lattice, RRS decision and selected-path state are not connected to
Radiance's scheduler. Required work still includes logical-depth RoPE,
ancestor-only attention with distinct physical KV rows, selected KV/hidden-tap
and drafter-history commit, issue-ahead ownership, cancellation and checkpoint
restore. The compact kernel does not validate these engine interactions.

The isolated sixteen-row compact GDN component now passes 12 fixtures,
192 every-node comparisons, 204 selected-path commits and 204 warm continuations
against serial one-token pre-change GPU evaluation. Production still compiles
the eight-row bound. [Sixteen-row GDN receipt](../experiments/megacapybara/results/20261031-compact-tree16-gdn-v1/receipt.json).
The standalone sixteen-row attention/KV probe also passes 48 fixtures, 768 node
comparisons and 816 selected-path commits, including FP8 and sibling poisoning.
Its initial four-wave launch failed: sixteen tokens at GQA six require 96
query-head rows, exceeding four waves' 64-row coverage. The corrected probe uses
six waves. Both failed attempts are retained (v1 had a reference-wrapper bound;
v2 exposed the launch coverage defect). Production dispatch still caps at 64
query-head rows. [Sixteen-row attention receipt](../experiments/megacapybara/results/20261031-tree16-attention-v3/receipt.json).
Matrix dispatch and full serving at sixteen rows remain unvalidated.
An ancestry-bitset replay variant now passes the eight-row suite (204 nodes,
244 commits, 240 warm continuations) and the sixteen-row suite (192 nodes,
204 commits and warm continuations). Compiled compact-kernel VGPR counts fall
from 247 to 237 at eight rows and from 255 to 237 at sixteen rows; private
scratch remains 64 and 96 bytes respectively. This is a resource observation,
not an end-to-end speedup. [Eight-row receipt](../experiments/megacapybara/results/20261031-compact-bitset-eight-v1/receipt.json),
[sixteen-row receipt](../experiments/megacapybara/results/20261031-compact-bitset-sixteen-v1/receipt.json).
Fixed-budget serving graphs and compact GPU-to-host commit
metadata are also pending. Grammar/tools and string stops need end-to-end
coverage, as does a ten-minute sequential soak. Native EOS has been observed in
the linear/block completed-answer screen; forest EOS/stop handling is untested.
The ten-minute acceptance soak has not run because the 150 tok/s gate is unmet.
The separate 8K-prompt regression screen now completes all 12 requests for both
the deployed and BF16/block candidate bundles, with 1,024 output tokens each.
All six greedy outputs match token for token and rendered prompt hashes match.
One sampled repeat per prompt does not establish distributional equivalence or
a speedup. These shorter outputs do not count toward sustained acceptance.
[Regression comparisons](../experiments/megacapybara/results/20261031-bf16-block-8k-regression-v1/measurements/regression-comparison.json).
No bandwidth-derived throughput forecast is treated as evidence.

Additional isolated integration gates now pass:

- Native BF16/FP32 proposal-lattice layouts match the pinned pre-refactor
  recovered kernel exactly over 24,832 written scores, with global-token
  remapping, padded strides and invalid-ID guards. The shared legacy-layout
  wrapper also matches. [Lattice receipt](../experiments/megacapybara/results/20261031-native-lattice-v1/receipt.json).
- The refactored tree builder matches the translated original in 360 tree
  cases, including seeded child ordering; 48 RoPE cases also pass.
  [Original-kernel comparisons](../experiments/megacapybara/results/20261031-forest-shared-body-original-v1/receipt.json).
- Actual recovered tree admission and conditional child ordering, RRS and
  fallback draws jointly pass 524,288 completed two-token finite-model
  sequences (complete fixed two-token horizons; native EOS is not exercised).
  Eight-/sixteen-row budgets cover
  broad, deep, mixed and restricted-support proposals. The largest cell
  deviation is 3.615 standard deviations against a gate of seven. The same GPU
  run checks logical depth, ancestry, distinct physical slots and stale
  ownership rejection using `core/sched/forest.h`. This is not native-model
  completed-answer or scheduler coverage.
  [Joint-law receipt](../experiments/megacapybara/results/20261031-forest-builder-completed-law-v1/receipt.json).
- Selected-tail-only KV commit preserves the existing prefix and stages the
  selected rows before scatter. It passes 936 exact FP8/BF16 comparisons,
  including in-place overlap, and 36 invalid-metadata/page cases. Rejected
  tails remain outside the returned visibility bound.
  [KV receipt](../experiments/megacapybara/results/20261031-compact-kv-commit-v1/receipt.json).

The build script `sustained/build-forest-gates.py` refuses to run while a GPU
experiment holds the shared lock. These passing components still do not enable
`--dflash-mode forest`: native scheduler, model-pass and commit wiring remain
unfinished.

Rollback consists of stopping the isolated launcher and selecting the existing
deployment profile. Original models, bundles and production settings are intact.
