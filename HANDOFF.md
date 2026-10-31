# Handoff: native, high-performance MegaCapybara inference on AMD R9700

Written 2026-10-31, approximately 04:54 UTC. This document is a prompt and a
project handoff for an agent starting without the previous conversation.
Recheck live processes and receipts before relying on the operational snapshot.

## Verified native HIP follow-up — 2026-10-31

Read [the fresh native HIP report](docs/megacapybara-native-hip-results.md)
before using the older performance/status snapshot below. Compiled HIP now
replaces the eight small FP4/FP6/FP8 projection entries without changing weights:
AMD FP8 DOT4 handles one/two rows and FP8 WMMA handles larger rows. The final
library passes 71 guarded arithmetic/checkpoint cases and 96 whole-library
launch/capture cases. The rest of this engine still uses ZLUDA and the existing
adapters; this is not a completed native engine or Radiance forest integration.

A fresh context1024 counting comparison (30 input/64 output tokens, median of
three, observers/tracing off for both) records 133.286seconds translated target,
5.554seconds native target, 3.973seconds native linear DFlash and1.626seconds
native forest. These are whole-request times, not general throughput claims;
the counting forest has high acceptance. All short fixtures match HTTP text,
usage and finish reasons. The C++ runner and actual inference load no Python
runtime. Python generated the old PTX offline; it did not interpret its matrix
arithmetic. The report includes original longer-fixture replays and limits.

The old v22 control is complete. Strict offline comparisons against v21 pass
all three greedy phases (3/12/64 accepted IDs). No old snapshot PID should be
treated as live. The new isolated bundle is
`build/megacapybara-native-gfx1201-v8`; original model/runtime/reference files
and deployed services are preserved. Use the final receipts and cleanup check
linked from the report for operational state.

## Prompt for the next agent

You are working in `/opt/radiance`. Migrate the useful MegaCapybara inference
pipeline to a **native, high-performance AMD Radeon AI PRO R9700 (`gfx1201`)
implementation**, preferably by integrating its recovered behavior into Radiance.
Correctness matters as much as performance. Continue through implementation,
testing and a usable end-to-end setup; do not stop at a proposal or successful
kernel compilation.

Radiance is an existing inference engine with optimized AMD kernels, Swift 27B
weights and a DFlash2 speculative drafter. Speculative decoding uses a smaller
model to propose tokens, then verifies them with the target model. A draft forest
adds alternate branches; verification must preserve the correct target sampling
law and commit only the selected branch's complete state.

MegaCapybara supplies another implementation of these ideas. Its original engine
source was not recovered. We extracted its NVIDIA PTX kernels, inspected native
host functions and reconstructed selected operations. We now have a slow but
working **bounded executable reference**: the original MegaCapybara host binary
running genuine Tiny MegaCapybara weights and DFlash through ZLUDA, modified PTX
and explicit compatibility adapters on the R9700. This is not an unchanged CUDA
stack, a completed native AMD port, or proof of every MegaCapybara feature.

Use that reference to build the fast native path. Preserve its useful sampling,
verification, forest, scheduler, RoPE and drafter-history behavior. Reuse Radiance
subsystems wherever they are correct and faster. Do not mechanically reproduce
slow scalar PTX lowerings or replace efficient AMD matrix kernels with scalar
FP32 work. ZLUDA can remain a comparison tool; translated NVIDIA execution and
scalar matrix emulation should not be the required steady-state hot path.

The user accepts either existing Radiance weights or genuine Tiny MegaCapybara
weights as a working route. The preferred longer-term outcome supports Radiance's
existing weight formats. Choose and document the first supported checkpoint and
format path, then deliver it end to end. Do not imply that the native MegaCapybara
loader already accepts Radiance model files. Separate format adaptation from
requantization, and keep checkpoint identity fixed within correctness/performance
comparisons.

You may install needed tools and change, rebuild or replace the deployed bundle.
This explicitly supersedes earlier deployment restrictions. Preserve rollback,
model files and coherent engine/plugin ABI versions. GPU work is serialized under
`/tmp/radiance-gpu-experiments.lock`; coordinate any existing agent/process before
starting another GPU workload. Do not overwrite libraries loaded by a live run.

Read the evidence below and inspect the actual implementation. Establish fresh
Radiance and reference baselines, identify real costs, implement native replacements
incrementally, and compare each subsystem before adoption. Preserve a working
reference and store commands, hashes, inputs, outputs and failures with each run.
Report what passed, its scope, what remains and the runnable setup. Do not call
the whole project complete because a few prompts produce tokens.

## Larger task and success criteria

The original project is to improve **Radiance Swift 27B + DFlash2 on one R9700**
using recovered MegaCapybara behavior, then investigate useful draft forests and
other performance improvements. The immediate direction is native AMD performance,
not more successively patched NVIDIA translation alone.

A useful completion gate for the native implementation is:

1. A reproducible native AMD serving configuration loads a declared checkpoint,
   generates complete responses and performs real speculative verification.
2. A real forest executes branch-correct attention, positions, KV,
   recurrent/convolution state and selected-path commit/rollback. Start with one
   primary path and one alternate leaf rather than an oversized first design.
3. Correctness passes component references, greedy comparisons on the same
   checkpoint, sampled-law checks, rejected-sibling isolation and next-round
   continuation. Explicitly document any numerical or RNG parity bounds.
4. Measured useful committed tokens per second improve over a fresh relevant
   baseline, with whole-round cost, prefill and decode reported separately.
   The 100–200 tokens/s ambition is an unverified target, not an established
   ceiling, achieved result or promised performance.
5. Longer completed tasks, sustained generation and relevant concurrency/
   ComfyUI co-residency pass before production performance/quality claims.
6. The result has reproducible configuration, startup instructions, meaningful
   failure handling and a rollback path.

## Evidence rules

- Earlier experiments inferred from documentation or guessed MegaCapybara
  behavior are **inconclusive and excluded**. Their claimed wins, regressions,
  rejection attribution and forest yield do not establish current conclusions.
  Reopen those hypotheses as pending experiments.
- Kernel translation/loading is not execution; component execution is not
  serving correctness; short serving checks are not broad quality or throughput.
- Original PTX translated to AMD is an executable component reference. It is not
  NVIDIA hardware execution or recovered author C++ source.
- Check latest receipts and pinned source/binary hashes. Failed intermediate
  attempts remain available and must not be mistaken for final accepted results.
- Keep comparison checkpoints, prompt text, sampling settings, context and
  activation/KV formats aligned. Different quantized targets cannot establish
  exact token parity with one another.

## Subtasks and status

| Subtask | Status | Established evidence / next gate |
| --- | --- | --- |
| Native high-performance AMD pipeline | **Partial** | New native HIP projections execute in target/linear/forest serving; other kernels and runtime still depend on ZLUDA/adapters |
| Original binary and PTX recovery | **Completed within scope** | Original ELF pinned; 22 compressed PTX modules, 1,167 distinct entries; original engine C++ source unavailable |
| Native host glue recovery | **Partial, bounded comparisons pass** | 61 selected bodies and five dispatch tables; 1,993 direct native CPU protocol comparisons, including history/commit ordering; not a complete scheduler port |
| Selector reconstruction | **Implemented and component-tested** | Editable HIP pair scoring/walk compared with translated originals and independent references |
| Numerical type matching | **Bounded-tested** | FP32 selector features/Q, BF16 codebooks, FP64 verification; no requirement to convert the checkpoint or discard efficient BF16 matrix work |
| Original sampler/block/RRS behavior | **Bounded direct comparison passes** | 367,472 native RNG-state comparisons; AMD RRS component passes 8,192 cases; Radiance request seed/filter/lifecycle parity remains bounded |
| Recovered verifier in Radiance | **Bounded prototype serving passes** | Block and per-position paths execute; original request-level parity and representative quality/performance remain pending |
| Forest support / drafter utilities | **Component-tested** | 125 cases cover embedding, convolution, gather/catch-up, ring history and quantization |
| Draft-tree construction | **Component-tested** | 90 deterministic and 270 seeded child-reorder cases match original translated kernels and independent CPU references |
| RoPE | **Component-tested** | 48 cases cover two families, regular/ragged positions, offsets and scaling; full Radiance forest-position plumbing remains pending |
| Original GDN multi verification and compact commit | **Component-tested and used in reference** | 84 cap1/2/4/8 cases; repaired cap16 full module passes 192 cases across all active-row counts; actual native forest commits observed |
| Radiance branch-aware GDN/convolution | **Component prototype passes** | 32 fixtures, 204 nodes, 244 commits and 240 warm continuations; full-state scratch prototype, not serving wiring |
| Radiance branch-aware attention/KV | **Component prototype passes** | 96 fixtures, 624 nodes and 752 commits; strict sibling isolation; bounded numerical comparison to serial evaluation |
| Radiance real forest serving | **Not integrated** | Scheduler still rejects tree speculation; parent metadata, graph plumbing, state ownership and commit remain required |
| Genuine Tiny target-only reference | **Bounded live pass** | Original host ELF plus explicit AMD adaptations completes warmups, HELLO and JSON42 |
| Tiny + linear DFlash reference | **Bounded live pass** | v20 completes warmups and short HTTP checks with real speculative rounds and repaired pitched history copies |
| Tiny + branching forest reference | **Bounded live pass** | v21 reaches original `round_forest` and `round_tree`, commits a real alternate path and passes four HTTP fixtures, including two capped long prompts |
| Same-Tiny target-only versus forest greedy parity | **Bounded pass** | Completed v22/v21 comparison matches 3/12/64 captured IDs; new native short HTTP fixtures match text/usage, with numerical limits recorded separately |
| Sampled-tree serving | **Pending** | v21 explicitly disables sampled draft trees; sampled HTTP and seeded tree component tests do not close this gate |
| Reference launcher | **Implemented, CPU-tested; live smoke pending** | Hash-pinned restoration/configuration, port/process ownership and late-error guards; default launcher's own GPU smoke has not run |
| Fast matrix replacements | **Native HIP bounded pass** | FP8 DOT4/WMMA reads unchanged native packing; 71 arithmetic/checkpoint and 96 adapter cases pass; old FP16 PTX candidate remains excluded |
| Larger-row drafter PIPE/GEMM | **Pending** | Current reference restricts chunks/routes; do not infer coverage of unexercised large-M kernels |
| Reference observer overhead attribution | **Pending measurement** | Synchronization/readback costs confirmed in code; cost fractions not measured |
| Representative performance / traffic baseline | **Fresh bounded times recorded; representative pending** | Matched short timings and original held-out replays are in the native HIP report; no general throughput/quality claim |
| Rejection attribution / selector calibration | **Pending on grounded path** | Recapture candidate recall, actual Q, rejections and committed yield; no earlier preferred setting carried forward |
| Fusion, load lookahead, scheduling, launch tuning | **Pending experiments** | Choose experiments from actual native profiling; earlier documentation-derived verdicts excluded |
| Broad quality / sustained / concurrent validation | **Pending** | Long reference responses are capped reasoning prefixes, not completed tasks |
| Production rollout | **Pending** | ABI-28 prototype has not replaced ABI-27 deployment; deployment changes are authorized when technically ready |

## What the working reference actually proves

The final v21 report is
`experiments/megacapybara/results/20261031-unchanged-engine-branch-tree-v21/forest-milestone.json`.

- Exact HELLO and JSON `{"answer":42}` return normally, with all accepted IDs
  captured: three and twelve tokens respectively, including stop tokens.
- The held-out coding prompt has 2,045 input tokens; the sampled prompt has 2,052.
  Both reach **64 output tokens**, all task-specific reasoning. Original fixture
  output caps were 1,024; these are explicitly reduced diagnostic runs, not full
  benchmark completions or completed-task quality gates.
- Coding-request stacks reach both original forest and tree rounds. One actual
  16-node tree commits `[0,8,9,10,11]`, following alternate branch parent links.
- An independent audit of all 23 captured commit metadata objects passes:
  15 contain branches and six select noncontiguous paths. This is metadata
  validation, not an independent readback of every round's GPU state.
- Final log/tensor/runtime801 scans are clean and executable hashes unchanged.
- The final observed-route inventory maps 37 named launch submissions to seven
  recovered modules. This is **not a pipeline coverage percentage**.
- The sampled request uses temperature1/top-k20/top-p.95/seed42, but the profile
  sets `--no-draft-tree-sampled`; do not claim sampled-tree serving from it.

The v20 linear milestone is
`experiments/megacapybara/results/20261031-unchanged-engine-linear-dflash-v20/linear-dflash-milestone.json`.
Both milestones use explicit replacement kernels/runtime adapters, not an
unchanged MegaCapybara CUDA stack.

## Why it is currently slow

The reported timings are real: 300 prefill tokens in approximately83seconds
is about3.6tokens/s; 16 generated tokens in31seconds is about0.5tokens/s.
They belong to a diagnostic compatibility path, not optimized Radiance serving.
Do not dismiss them as an arithmetic typo or claim the slowdown is all tracing.

Two confirmed costs are present, with their separate fractions **unmeasured**:

1. `lower_mxf.py` and `lower_tf32.py` expand unsupported NVIDIA matrix operations
   into operand decoding, warp shuffles and long serial FP32 FMA sequences.
   The working FP6 reconstruction also uses scalar arithmetic. This is not
   native high-throughput matrix execution.
2. With the observer sentinel enabled, every eligible small GEMV adds a real
   stream synchronization, blocking output readback and CPU finite scan.
   Normalization/quantization and SiLU producers add synchronization and multiple
   input/output readbacks. These occur on every eligible launch, even after the
   first few printed log lines. Graphs are also disabled in the reference profile.

Correction verified during the 2026-10-31 native HIP follow-up: these Python
scripts generate PTX ahead of execution. ZLUDA compiles that PTX to AMD device
code; Python does not interpret the matrix arithmetic during inference. The
original engine is also a native ELF. Replacing the scalar/shuffle arithmetic
with direct HIP matrix instructions is the relevant optimization. A new C++
timing harness and process memory maps separately verify inference without a
loaded Python runtime. See the fresh native HIP receipts linked below when
assessing speed; removing Python from an offline generator is not a measured win.

The accepted-token GDB observer was **not installed during v22 warmups**.
Their slow rate cannot be attributed to that observer. Debugging, tracing and
other synchronous observers are additional costs; measure rather than guess.
Those quoted warmups are target-only: they include no drafter, proposal or
forest-commit work. The reference's conservative prefill routing is active too.

The launcher already supports config fields `observer_enabled=false` and
`trace_enabled=false`, preserving arithmetic and critical adapters while removing
the heavy inspections/trace library. The launcher itself uses no GDB. These are
**untested timing configurations**; some host hook/capture-query overhead remains.
First compare output correctness and measure overhead with a short matched run.
Disabling checks is not a substitute for replacing slow arithmetic.

## Important implementation learnings

- Keep numerical semantics separate from execution strategy. Match Q, candidate
  ordering, filtering and verifier law without forcing scalar FP32 matrix work.
- Original host control distinguishes single-position, block and forest RRS
  verification. One verifier cannot silently stand in for all three.
- A forest is not extra draft IDs alone. Preserve logical positions, physical KV
  ownership, branch-specific GDN/convolution histories, selected hidden taps,
  drafter history, grammar/RNG state, commit and rollback.
- Radiance's tree GDN component currently bounds a folded-convolution group at
  eight nodes. The separate recurrent staging bound16 does not make it a
  16-node serving graph. Its full-state prototype costs roughly144MiB per state
  across Swift GDN layers; optimize only after proving ownership/continuation.
- Radiance already has an anchor/factor recurrent representation. Avoid proposing
  accepted-path replay as though it did not exist; preserve its page markers,
  read-before-write rules and prefix-cache semantics.
- Attention testing caught masked-sibling numerical influence through wave-wide
  softmax rescaling. The tree variant uses a row-local rebase decision and now
  passes strict invisible-sibling perturbation tests.
- Original lowered FP6 GEMV produced incorrect/nondeterministic whole-kernel
  outputs despite smaller diagnostics appearing sound. It is excluded. The
  replacement reads unchanged native FP6 packing and passes160 strict matrix
  cases plus repeated real drafter FC weight replays. Do not reactivate the bad
  body because a primitive or operand dump passes.
- The latest experimental fast candidate is `ptx-port/lower_mxf_f16.py`.
  Three primitive attempts fail `cuModuleGetFunction` with error500 before
  launch. A subsequent distinct-scratch-register revision passes64 CPU layout
  cases but has **no device result**. Neither an acceleration nor a root cause
  is established; it is not in the working native payload.
- Native cap16 GDN originally exceeded64KiB shared memory. The tested virtual
  padding remap reduces67,520bytes to62,400 and passes complete module tests.
  Preserve vector/scalar access mapping; do not merely lower the allocation.
- A real pitched `cudaMemcpy2DAsync` history copy was unsupported. The tested
  same-stream row-copy adapter preserves pitch, bounds, capture behavior and
  errors; clearing runtime801 without doing the copy would be incorrect.
- Native routing flags have different meanings. `DN_SPLIT=0` selects the tested
  unclustered route. `DN_VERIFY_SEQ` and `TREE_FIXED` are presence switches:
  assigning the string `0` still enables them. The tested forest profile leaves
  the former unset. Do not assume a flag spelling is a numeric boolean.
- Useful tokens per round and whole-round latency must be measured together.
  More shadow yield or a faster isolated kernel does not establish higher
  serving throughput.

## Where to work and what to read

Read these in order; their linked receipts supply the detailed provenance:

1. `docs/megacapybara-experiment-plan.md` — evidence reset and current scope.
2. `experiments/megacapybara/native-forest-recovery.md` — PTX, host recovery,
   selector/tree/RoPE contracts, actual native forest milestones.
3. `experiments/megacapybara/host-glue-recovery.md` and `host_glue.hpp` —
   recovered orchestration and direct original-native comparisons.
4. `experiments/megacapybara/mcproto/README.md`, `block-verifier.md`,
   `rrs-verifier.md`, `host-parity-audit.md`, `tree-state-components.md` —
   Radiance integration and exact component limits. These filenames after the
   first are relative to `experiments/megacapybara/mcproto/`.
5. `experiments/megacapybara/forest-implementation-brief.md` — smallest Radiance
   forest and remaining branch/state requirements.
6. `experiments/megacapybara/ptx-port/matrix-lowering.md` and
   `experiments/megacapybara/native-gdn-sequential-contract.md` — tested and
   excluded kernels, layouts, routing and repairs.
7. `experiments/megacapybara/unchanged-engine-translators/run-native.md` and
   `native-linear-config.json` / `native-forest-config.json` in that directory —
   reproducible reference configuration and hash-pinned snapshots.

Native implementation starting points:

- `core/engine.cpp`, `core/engine_draft.cpp`, `core/sample/sampler.cpp`,
  `core/sched/advance*` — existing recovered verifier prototype integration.
- `core/sched/batch.cpp` — still refuses `spec_is_tree` around line853–857 and
  publishes a null parent pointer around1156. **Do not just remove the refusal.**
- `libr4d/r4d_attn_decode_h256_gqa6.hip` — branch-aware attention component.
- `libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip` — branch-aware
  convolution/GDN component and ordinary optimized arithmetic.
- `arch/common/rad_block_dflash2.h`, `rad_block_gdn_fp8.h`, `rad_block_attn_gated_fp8.h`
  under `arch/common/` — drafter and target graph plumbing.
- `experiments/megacapybara/ptx-port/forest_support.hip` — editable support,
  deterministic/seeded tree and RoPE reconstructions.
- `experiments/megacapybara/ptx-port/{gemv_lowered_probe.py,fp6_checkpoint_probe.py,
  gdn_multi_probe.py,attn_verify_probe.py,drafter_attention_probe.py}` — independent
  whole-operation references. `radiance_adapter.cpp` is a benchmark adapter,
  not an already completed engine/weight-format bridge.

## Artifact identities and operational constraints

- Original engine:
  `build/megacapybara-release/unpacked-v1.38/MegaCapybara/megacapybara`.
  SHA256 `8711b19ae0dc136db545e577c045b3a908195c170b6f76c975d1417a18238843`.
- Genuine target: `/tmp/mc-unchanged-translators/models/qwen3.8-27b-tiny.mcapy`,
  16,594,763,776bytes; SHA256
  `5bec1521fd7f1c99a5150ae37dca06122fbf5745f1b7baa167cf20cfd7c41118`.
- Genuine drafter: `/tmp/mc-unchanged-translators/models/qwen3.8-27b-dflash2.mcapy`,
  1,293,942,784bytes; SHA256
  `e6cb73f63d7c85d8a3f8e15ff222b3d99b375c3437c2d61f031115fb04013854`.
- ZLUDA v7 runtime: `/tmp/mc-unchanged-translators/zluda-v7/zluda/`;
  ROCm libraries: `/opt/rocm/core-10.0/lib`; compiler:
  `/opt/rocm/core-10.0/bin/hipcc`.
- Model files and runtime state in `/tmp` are ephemeral and consume host RAM.
  Recent free space was tight. Recheck before downloads; do not delete/replace
  genuine checkpoints. Launcher configs pin publisher URLs and complete hashes.
- Native ELF/default settings, compatibility library and PTX payloads have
  durable local snapshots under `experiments/megacapybara/results/`; launcher
  configs identify the exact archives. Existing mismatched files are preserved
  and rejected rather than silently overwritten.
- HEAD at handoff is `ce6875a`; substantial subsequent implementation/reports
  are uncommitted, including untracked files. Inspect the full working tree;
  do not reset, clean, overwrite or omit it. No commit is requested by this handoff.
- `llama-swap.service` was inactive; no production bundle was promoted in these
  experiments. Verify current service state before operational changes.

## Live work at handoff — check before using the GPU

At approximately04:54UTC, the existing subagent
`/root/unchanged_engine_translators` is finishing only the already-running v22
target-only control. It has been told to start no additional workloads afterward.
Its detailed `experiments/megacapybara/unchanged-engine-translators/handoff-native.md`
contains exact observer readback costs and will be updated with the control's
final cleanup state. Consult that file and the actual final receipt for updates
after this document's timestamp.

- Output: `experiments/megacapybara/results/20261031-unchanged-engine-target-greedy-v22/`.
- Harness PID935012 owns the GPU lock; GDB935323; native child935333;
  localhost port18948; tool session98251. PIDs are a snapshot, not permanent IDs.
  `live-process-chain.json` records the observed process chain.
- Warmups, original `Engine::forget` return and pre-API accepted-token capture
  handoff pass. HELLO/JSON response files pass, but the final run receipt remains
  provisional until cleanup. The 2,045-token coding prefill was at640tokens.
- This control uses an explicit, baseline-only EAX4096→1024 warmup-length override
  to shorten startup. Engine/Settings snapshots remain unchanged, actual context
  remains4096, and original history reset is observed. It is **modified warmup
  execution**, not an observation-only unchanged-engine claim.
- `receipt.json` is written provisionally at startup and finalized on shutdown.
  A startup `passed:false` is not a concluded failure; response files alone are
  also not final success. Inspect process liveness and final fields.
- Ask the existing agent for final status, or inspect the receipt and lock after
  it exits. Do not kill a healthy run merely to obtain the GPU.
- The shared launcher live smoke and the next matrix compilation diagnostic are
  **pending and have not been started** under this handoff redirect.

Once v22 finishes, compare all three greedy phases using the existing strict tool:

```sh
python3 experiments/megacapybara/compare_native_greedy.py \
  --left experiments/megacapybara/results/20261031-unchanged-engine-target-greedy-v22 \
  --right experiments/megacapybara/results/20261031-unchanged-engine-branch-tree-v21 \
  --phase code-greedy --out /tmp/mc-native-greedy-comparison-NEW
```

Repeat with `--phase hello` and `--phase json`, each with a fresh output directory.
The comparator has13 synthetic evidence-validation tests. It requires final
successful cleanup, unchanged engine identities, matching checkpoint/settings/
request, complete token counts/ordinals and valid warmup/reset evidence. These
host tests themselves establish no inference parity. Investigate mismatches;
do not weaken the gate to make them disappear.

CPU-only reference preparation:

```sh
python3 experiments/megacapybara/unchanged-engine-translators/run_native.py --prepare-only
```

The same launcher with `--smoke-test-and-exit` uses the GPU and is still pending.
Use the GPU lock for all device probes, for example:

```sh
env LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib \
  flock /tmp/radiance-gpu-experiments.lock python3 PATH_TO_PROBE --out FRESH_OUTPUT
```

## Remaining work, in priority order

1. **Close the current correctness comparison.** Read final v22 evidence, compare
   all greedy phases, preserve failures and update statuses. Keep this reference
   available while developing the native route.
2. **Establish fresh native Radiance and reference baselines.** Separate prefill,
   decode, startup, diagnostic overhead and actual kernel costs. Use matched
   inputs/settings and short bounded measurements first. Do not spend repeated
   hours on original warmups without a specific gate to resolve.
3. **Choose the native architecture and first checkpoint route.** Prefer Radiance
   orchestration and optimized AMD arithmetic, grafting in recovered semantics.
   Inventory weight packing, tensor shapes and state layouts. State any Tiny
   loader/format adapter work separately from supporting existing Radiance files.
4. **Replace the matrix hot paths.** Reuse existing native kernels or implement
   supported RDNA4 matrix/vector execution for actual decode and verification
   row counts. Test packing, per-block scales, tails, split-K, aliasing, guards
   and repeated real checkpoint rows. Keep scalar implementations as oracles.
   Do not make the failed FP16 PTX candidate a prerequisite for native HIP work.
5. **Wire the smallest real Radiance forest.** Connect parent/depth/physical-slot
   metadata and RoPE, branch attention/KV, GDN/convolution and selected hidden
   history, RRS with actual conditional Q, grammar/RNG and deferred path commit.
   Include rollback, EOS, cancellation, cache boundaries and warm continuation.
6. **Compare subsystem alternatives.** Keep whichever correct implementation
   wins actual whole-round/serving comparisons. Compare original recovered
   behavior, native reconstruction and existing Radiance arithmetic rather than
   assuming MegaCapybara is faster everywhere.
7. **Measure forest economics and optimize.** Recapture rejection attribution;
   compare committed output against actual total round latency and traffic.
   Then tune selector widths, budgets, scheduling, launch/graph strategy and
   kernel fusion with new evidence.
8. **Validate completed tasks and sustained operation.** Use the original longer
   benchmark prompts with their declared output budgets, multiple seeds and
   workload types. Cover longer contexts, sampled-tree behavior, concurrency and
   ComfyUI co-residency, with serialized GPU experiments.
9. **Deliver a usable native configuration and promotion.** Rebuild compatible
   ABI artifacts, document launch/rollback, validate the actual live endpoint,
   and update the project status with measured results and remaining limits.

Keep correctness ahead of performance. Keep measuring. The slow reference is
valuable because it supplies behavior to compare against; the next milestone is
to make that behavior useful at native AMD speed.
