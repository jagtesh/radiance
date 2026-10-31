# Radiance experiments inspired by MegaCapybara

Prepared 2026-10-29. Basis: [bandwidth research and source references](megacapybara-bandwidth-research.md). Scope: dense Swift 27B, one R9700, TP1/C1, DFlash2, the existing target weights and normal reasoning/tool behavior.

## Current status and evidence rule — 2026-10-31

Operator correction: experiments inferred from documentation, upstream analogies
or guessed MegaCapybara behavior are **inconclusive and excluded** from current
conclusions. Their workstreams are **pending / not tested against recovered code**,
not completed successes or rejections. Historical runs and production changes are
preserved as records; this classification neither denies that they ran nor reverts
installed software. It withdraws their use as evidence for this project.

Only identify an operation as tested to the extent supported by recovered PTX,
binary inspection and the matching executable receipts. A reconstructed verifier
checked against a reconstruction oracle is not direct original-verifier parity.
Documentation-derived bandwidth forecasts remain hypotheses, not measured ceilings.

Operator scope clarification: the current deployed bundle may be rebuilt,
modified or replaced as part of this project without separate permission.
Rollout timing is an engineering decision based on validation, coordinated
engine/plugin ABI compatibility and rollback, not a deployment authorization gate.

Native HIP follow-up, 2026-10-31: compiled AMD FP8 DOT4/WMMA now replaces the
eight small projection entries in the genuine Tiny reference, preserving its
checkpoint packing. The final library passes 71 arithmetic/checkpoint and96
adapter/capture cases and executes target-only, linear DFlash and forest HTTP
fixtures. Fresh matched timings, exact limits and original held-out replays are
in [the native HIP report](megacapybara-native-hip-results.md). This is a partial
engine port with ZLUDA retained for other work, not Radiance forest integration
or broad quality validation. The former v22/v21 greedy control comparison is
also closed within its 3/12/64-token captured scope.

| Subtask | Current status | Admissible basis / next gate |
| --- | --- | --- |
| Representative performance baseline | Partial | Small recovered-selector integration screens exist; fresh held-out, sustained workload baseline pending |
| Bandwidth target / achievable 100–200 tokens/s | Pending / unverified | Requires measured traffic, round cost and committed yield; earlier forecasts do not prove it |
| Fusion / register-streaming comparison | Pending / not tested against recovered code | Earlier documentation-inspired verdict excluded; current routes must be audited for a new comparison |
| MXFP4 load-lookahead / broader kernel tuning | Pending / not tested against recovered code | Earlier success/failure conclusions excluded; define a recovered-code-grounded experiment |
| Candidate-recall / rejection attribution | Pending on recovered integration | Earlier attribution excluded; recapture with the current sampler/verifier |
| Edge scaling, selector width and calibration | Pending on recovered integration | Earlier winner/rejection claims excluded; retest without assuming a preferred setting |
| Earlier documentation-derived DFlash2 coupling | Pending as a MegaCapybara comparison | Existing production implementation is a deployment fact, not recovered-code parity or an accepted performance result |
| Linux binary extraction / signatures / headers | Completed within documented scope | Native ELF inspection and recovered PTX/layout artifacts; no original engine source recovered |
| Recovered selector PTX on R9700 | Tested for isolated operations | Translated pair/walk entries execute through HIP; not a whole-engine port |
| Shared reconstructed HIP selector | Tested in bounded fixtures | Direct comparisons to translated original PTX, CPU reference, Q/path and guard checks |
| Observed type matching | Implemented and bounded-tested | FP32 selector features/Q, BF16 codebooks, FP64 verification; existing weight formats retained |
| Original host sampler and verifiers | Bounded direct comparison passed | Unchanged original constructor, distribution, draw, single-position, block and RRS bodies execute in a native harness; 367,472 final RNG-state comparisons pass; request seed/lifecycle routing remains open |
| Recovered block verifier in Radiance | Implemented and bounded-tested | AMD recurrence and explicit accepted-prefix commit pass fixtures and serving checks; adapted RNG and existing target filtering remain explicit parity limits |
| Combined sampler/verifier serving | Bounded prototype tested | Route-proven block and per-position screens and behavior checks; retained per-position path is faster in the short fresh comparison, no representative winner established |
| Forest RRS verifier on AMD | Isolated direct comparison passed | 8,192 cases match original CPU decisions and consumed words; remaining FP64 probabilities agree within declared bound; child-generation policy is still open |
| Branch-aware attention/GDN and path commit | Component prototypes tested | Shared Radiance arithmetic passes every-node serial comparisons, strict sibling isolation and selected-state/KV commit checks; full-state GDN continuation passes; no forest serving graph yet |
| Full compressed PTX recovery | Completed within extraction scope | 22 modules / 1,167 distinct entries, including 1,071 missed by the original debug-ELF scan; original C++ source still unavailable |
| Further forest/drafter support and RoPE | Component ports tested | 125 support, 90 deterministic tree-builder, 270 seeded child-reorder and 48 RoPE cases pass against translated originals and CPU references; Radiance host wiring pending |
| Explicit matrix / attention fallbacks | Bounded arithmetic and complete kernel tests pass | 54 TF32, 80 corrected MX instruction cases, 96 FP4/FP8 small GEMV, 24 FP4 PIPE and 160 scalar FP6 GEMV cases pass AMD/CPU checks; actual drafter FC replay passes; original lowered FP6 GEMV is incorrect and excluded; repaired original attention passes causal/forest-mask checks; larger-row drafter PIPE/GEMM routes remain separate gates |
| Native forest/scheduler/history recovery | Partial, selected glue directly tested | 61 bodies and five dispatch tables recovered; editable host protocols match 1,993 bounded original-native comparisons, including commit/history order; full scheduler/serving integration pending |
| Radiance forest shadow / real forest | Pending / not integrated on recovered path | Earlier shadow-yield conclusions excluded; branch-correct components exist but Radiance serving wiring and selected-path commit remain required |
| Confidence scheduling, long context and launch tuning | Pending | Need current tracing and recovered-code-grounded candidates |
| Native target inference with Tiny | Bounded live pass | Genuine 790-blob Tiny checkpoint, unchanged original ELF with explicit PTX/launch adaptations: four warmups, exact HELLO and arithmetic JSON 42 finish normally; no valid throughput claim from the instrumented run |
| Native Tiny + linear DFlash | Bounded live pass | Original engine completes four warmups, exact HELLO and JSON 42 with real speculative rounds; pitched hidden-history copies use an independently tested adapter; longer-prompt parity, full forest and throughput remain separate gates |
| Native Tiny + branching forest | Bounded live pass including held-out prompts | Original round_forest and round_tree execute; a 16-node tree commits path [0,8,9,10,11]; HELLO/JSON42 stop normally; 2,045-token greedy and 2,052-token sampled prompts reach their 64-token caps with complete accepted-token captures and clean final scans; same-Tiny target-only parity pending |
| Original compact GDN verification / commit | Bounded components pass | 24 chain-verifier, 40 compact-commit, 24 joined chain and 84 original multi-verifier/selected-path commit cases pass; repaired capacity16 passes 192 complete-module cases covering all active-row counts; complete forest serving pending |
| Complete MegaCapybara engine on R9700 | Partial / not complete | Target-only, linear DFlash and branching-forest generation pass with explicit adaptations, including capped held-out long prompts; paired parity, completed-task quality and sustained performance remain pending |
| Broad quality, sustained/co-resident/concurrency validation | Pending | Short fixture tests are insufficient |
| Latest prototype production rollout | Pending | Isolated ABI-28 prototype is not the deployed ABI-27 bundle |

Current admissible implementation evidence is in the
[integration record](../experiments/megacapybara/mcproto/README.md) and
[recovered selector tests](../experiments/megacapybara/ptx-port/README.md), with
[full forest recovery progress](../experiments/megacapybara/native-forest-recovery.md),
[native glue comparisons](../experiments/megacapybara/host-glue-recovery.md),
and the separate [unchanged-engine translator experiment](../experiments/megacapybara/unchanged-engine-translators/README.md).
The corrected status above supersedes earlier experiment verdicts below and in
linked historical reports. Do not reuse their percentages, winner selections,
rejection attribution or shadow-yield estimates to prioritize or forecast work.

### Learnings retained under this rule

- Recovered selector PTX can execute on R9700; CUDA origin alone is not a blocker.
- The shared HIP reconstruction has an executable original-PTX comparator.
- The native comparator now directly executes selected original host bodies,
  including the distinct block and forest RRS verifiers. This improves the earlier
  reconstruction-only evidence, within its explicitly bounded object/runtime
  harness. Request RNG/state mapping, target filtering/order and full engine
  lifecycle/control routing remain incomplete.
- The follow-up [host parity audit](../experiments/megacapybara/mcproto/host-parity-audit.md)
  finds direct `Engine::round` calls to a distinct `Sampler::block_verify` and
  `round_forest` calls to `rrs`. The prototype's single-position `speculative`
  reconstruction alone does not establish parity with these routes. The follow-up
  [block integration](../experiments/megacapybara/mcproto/block-verifier.md) checks
  the original block law and explicit prefix/bonus commit. The separate
  [RRS component](../experiments/megacapybara/mcproto/rrs-verifier.md) passes direct
  original-CPU versus AMD checks. Neither proves a complete forest forward pass.
- Real Radiance layouts matter: compacting padded slots improved the new verifier
  in the current integration tests. Kernel savings did not measurably improve
  full-request throughput in that small same-sampler comparison.
- Earlier documentation-based tests do not establish a bottleneck, winner,
  rejected optimization, forest benefit or achievable sustained throughput.

### Remaining work, in order

1. Extend the now-bounded block/RRS parity: original control routing, request
   RNG/state mapping, target filtering/order and forest child-generation policy.
   Preserve explicit prefix/bonus commit and compare candidate subsystem behavior
   before choosing on performance.
2. Establish a representative baseline and fresh rejection/round attribution on
   the current recovered-selector integration, without importing earlier verdicts.
3. Rerun the forest shadow on that path, then implement the smallest real forest:
   primary spine plus one alternate leaf with branch-correct attention/KV,
   GDN/convolution state, selected-path commit and rollback.
4. Measure actual forest round time and committed yield together. No assumed gain
   from the earlier shadow is admissible.
5. Revisit kernel, selector, calibration and scheduling hypotheses as pending
   experiments, grounded in recovered operations and current route evidence.
6. Validate held-out prompts/seeds, completed-task quality, longer context,
   continuous sustained output, ComfyUI co-residency and dedicated concurrency.
7. Decide on a coordinated ABI-28 rollout only after those gates; keep rollback.

The detailed E0–E7 descriptions below are historical hypotheses/instructions,
not accepted results or a validated priority ranking.

## Goal and decision rule

Measure whether approximately 75 generation tokens/s can become approximately 150 under the operator's actual workload. Treat 100 and 200 as useful lower and upper targets, not universal guarantees. Improve committed tokens per full speculative round (`A`), reduce round time (`T`), or both: `TPS = A / T`.

For any candidate, its throughput multiplier is `(A_new / A_old) / (T_new / T_old)`. For example, 20% more tokens per round with 10% longer rounds yields about 9% more throughput, not 20%. Twofold throughput needs half the latency at unchanged acceptance, twice the yield at unchanged latency, or a measured combination such as 1.5 times the yield and 0.75 times the round time. Do not add percentages from independent component tests.

Execution started on 2026-10-29 with the [serial resident baseline runner](../experiments/megacapybara/README.md). It leaves the resident service, critic reservation and existing prefix cache in place. Keep the existing weights, configured context, GPU reserve, sampler semantics and tool constraints as the primary comparison. Put precision changes and concurrency in separately identified tracks.

Earlier baseline/attribution/calibration reports are retained for provenance only.
Their conclusions do not establish the recovered-code workstream's status; use
the current status table above and collect fresh evidence where marked pending.

## Priorities

Operator reset, 2026-10-30: **recovered-code DFlash2 logic first, then retry the
forest with that path enabled.** Open upstream analogies are not MegaCapybara
parity. The earlier E5 runbook is an archived implementation reference only.

Earlier E5 throughput and shadow-yield conclusions are excluded. Forest work is
pending on the recovered path. The [one-alternate-leaf brief](../experiments/megacapybara/forest-implementation-brief.md)
is an implementation proposal, not evidence of benefit or recovered forest parity.

| Order | Experiment | Why it could help | Cost and confidence |
| --- | --- | --- | --- |
| E0 | Current workload and round attribution | Determines whether the lost throughput is latency, acceptance, unspeculated steps or load | Small instrumentation task; required for every later decision |
| E1 | Retained gate/up fusion versus newer register-streaming GEMV | A retained optimization may bypass a substantially newer weight path | Small initial ablation; concrete source evidence, speedup unmeasured |
| E2 | Register-streaming MXFP4 kernels for the dominant shapes | Reduces time in the largest historical kernel family | Medium kernel work; profile only shapes shown to matter |
| E3 | Drafter candidate recall and selector improvements | Raises useful tokens per round without changing target weights | Medium; most useful when E0 identifies poor acceptance |
| E4 | Long-context attention and recurrent-state traffic | Prevents context growth from consuming bandwidth gains | Medium to large; prioritize if E0 shows context-dependent latency |
| E5 | Stochastic DFlash2 logic, then draft forest | Exploits proposal/target distribution overlap, then recovers alternate branches | Coupling prototype implemented; batched forest still architectural |
| E6 | Submission, recording and chained launches | Reduces exposed gaps if the current pass has them | Medium; conditional on current trace evidence |
| E7 | Head/sampler work and alternate precision | Removes a smaller bottleneck or trades quality for bytes | Secondary; separate exact and quality-changing variants |

E0–E7 are historical task labels. Do not interpret their old receipts as completed,
successful or rejected recovered-MegaCapybara experiments. Consult the current
status table; documentation-derived comparisons and forest evaluation are pending.

## E0 Measure the actual gap

Use the selected executable and plugin bundle, not historical 1.3 throughput as the baseline. Record executable/plugin hashes, model receipt/hash, resolved kernel names, GPU/driver/runtime, clocks, memory clocks, temperature, power, headroom, effective context length and all sampling/tool settings. The [profile](../deploy/llama-swap/profiles/radiance-swift.json) and [executable build specification](../deploy/radiance-update/tool-strict/build.json) describe separate artifacts; verify what is actually loaded.

Build a small set of fixed, hashed fixtures representing code generation, ordinary prose, thinking-heavy answers and schema-constrained tool calls. Start at 2K and 8K context with up to 1024 output tokens. Extend only relevant cases to 32K and 128K actual context if they fit the existing resource budget. Include growing conversations and warm follow-up turns as a distinct final workload. Preserve medium reasoning and representative nonzero-temperature settings. Temperature zero is an additional diagnostic, not a substitute for normal requests.

Capture these quantities per request and per matched interval:

- Generated/committed tokens including reasoning, first-token latency, generation duration, request duration and finish reason. Preserve token IDs and prompt hashes for deterministic parity checks.
- Decode rounds, charged decode seconds, proposed/accepted drafts, per-position reached/accepted counts and steps that ran without speculation.
- Target, draft context, draft query, head, sampler and checkpoint costs where the current profiler can separate them. Correlate dependent work and overlapping intervals rather than adding kernel-family times.
- Available memory transaction counters, plus achieved bandwidth and compute utilization when supported. Inventory bytes divided by round time are only a proxy for useful weight throughput.

Existing metrics include `radiance:engine_steps_decode_total`, `radiance:engine_step_seconds_decode_total`, `radiance:decode_tokens_total`, `radiance:draft_tokens_total`, `radiance:draft_accepted_total`, `radiance:decode_rows_unspeculated_total` and `radiance:draft_position_*`. See [metrics implementation](../core/server/metrics.cpp). Use counter deltas from a dedicated steady C1 decode interval with no mixed/prefill steps. In that interval estimate `A = delta(decode_tokens) / delta(decode_rounds)` and `T = delta(decode_seconds) / delta(decode_rounds)`. Cross-check against the request timings. Do not divide counters spanning different work or use the shortest host bracket as GPU execution time; the [decode-floor investigation](DEVLOG-decode-floor.md) explains the issue-ahead timing trap.

Read the resulting diagnosis directly:

| Observation at approximately 75 tokens/s | Main implication |
| --- | --- |
| `A` near 5, `T` near 67 ms | Latency and traffic are the major opportunity |
| `A` near 2.5, `T` near 33 ms | Acceptance is the major opportunity; matching fast historical round time does not double output |
| Frequent unspeculated steps | Determine why drafting is unavailable before tuning a path that rarely runs |
| `T` rises strongly with actual context | Prioritize attention/state traffic and the long-context branch of E4 |
| Throughput falls only with other GPU work | Set separate dedicated and co-resident targets |
| Weak sampled acceptance but strong greedy acceptance | Sampling agreement/proposal quality matters; greedy speed cannot predict normal speed |

First compare candidates serially in one forward baseline/candidate pass, consistent with the previous experiment convention. Do not infer significance from a small pair. A candidate advancing to a sustained claim needs a longer matched run and enough additional evidence to distinguish its gain from baseline variation. Use a 10-minute final generation workload, logging rolling windows as well as the pooled rate; report stalls and context growth. Measure a dedicated GPU condition and, separately, the normal competing-work condition without silently changing that workload.

## E1 Test the retained fusion against the newer kernel

Live eligibility finding, 2026-10-29: the resident critic-enabled process declares `max_seqs=2`, despite normal concurrency one. The live graph has no fused MXFP4 op, and its eight-row gate/up and down bands already select `gemm_mxfp4a8_gemv`. See [route evidence](../experiments/megacapybara/results/20261029-e0-live/routes.json). The four environment variants below would be no-ops on that graph and are not a valid speed comparison. An isolated no-critic C1 graph could still test the original hypothesis, but its configuration differs from the current service and must be reported separately. Do not remove the critic lane merely to claim an improvement from this experiment.

The target [MLP declaration and issue path](../arch/common/rad_block_mlp_fp8.h) prefer `gemm_mxfp4a8_gated` for eligible TP1/C1 MXFP4 shapes at M up to 8. The [drafter](../arch/common/rad_block_dflash2.h) has the same retained fusion. Its [kernel](../libr4d/r4d_gemm_mxfp4a8_gated.hip) stages weights through LDS. The newer generic [GEMV kernel](../libr4d/r4d_gemm_mxfp4a8_gemv.hip) streams packed weights directly into registers, and is registered for these small row counts in [kernel rows](../libr4d/r4d_rows.cpp). Generic GEMV registration does not override a different fused op chosen by the architecture.

Hypothesis: the small historical fusion benefit was measured against the older matrix path; the fused route may now be slower than a newer matrix kernel plus a separate activation/quantization operation. This is a plausible interaction, not a measured regression.

On an isolated experiment process, compare four configurations:

| Variant | Environment override in the inspected source |
| --- | --- |
| Baseline | Default environment |
| Target fusion disabled | `RADIANCE_EXP_MXFP4_TARGET_GATED=0` |
| Draft fusion disabled | `RADIANCE_EXP_MXFP4_DRAFT_GATED=0` |
| Both disabled | `RADIANCE_EXP_MXFP4_GATED=0` |

Confirm these controls in the exact source/plugins being exercised and prove the resolved/issued route. They exist in the inspected tree and pinned source directories; do not assume unrelated historical experiment variables remain supported. For every variant measure the entire gate/up → activation/quant → down → residual chain and full target-plus-drafter round. Use cycling real weights, production strides and M=1..8, not a repeatedly cached single matrix.

If disabling a fusion wins, use that as the comparison for a new fusion that retains the register-streaming weight path. Do not reintroduce LDS staging to save one small intermediate operation. A changed accumulation order may change near-tie tokens; classify numerical differences explicitly rather than assuming exact old-fusion parity.

Advance only if route-proven unprofiled serving improves beyond the observed noise and the numerical/sampling checks pass. Otherwise retain the current route and use the attribution to narrow E2. The old fusion's approximately 0.4% serving improvement does not predict this comparison against a different kernel generation.

## E2 Improve the dominant MXFP4 weight stream

MegaCapybara's relevant principle is minimizing a step's work beyond reading its weights. Our implementation already follows it in some kernels; the task is to find the remaining expensive paths on this graph. On RDNA4 the inspected kernel folds MXFP4 to FP8 register operands, so the NVIDIA path is not a direct instruction substitution. See [MXFP4 conversion helpers](../libr4d/r4d_mxfp4.h) and [current kernel design](../libr4d/README.md#the-ocp-mxfp4-gemm-by-row-count).

Use E0/E1's issued shapes and timings to select at most a few dominant matrices. Initial candidates are `ffn_gate_up` at N=34816/K=5120, `ffn_down` at N=5120/K=17408 and the large GDN projections. Gate/up across the target alone accounts for roughly 6 GB of stored payload, making its route worth checking before many small fusions.

Test weight-load lookahead, the number of waves splitting K within a block, one versus multiple N tiles, exponent/reference reuse and register pressure. Preserve one weight read across all speculative rows. Keep the existing register-streaming kernel as the comparator; its row has no generic tuning axes, so ordinary tuning pins are not an automatic sweep of its geometry. Add explicit research variants with shape checks if needed.

Separate changing packed layout from changing math. Layout variants need canonical roundtrip and production-stride tests; accumulation variants need error/near-tie analysis and M=1 versus verification-row consistency. Preserve zero activation-scale behavior, exponent folding, BF16 rounding and downstream quantization boundaries. Inspect compiled resource use and spills, but decide from full-chain serving. Retrying the old LDS scale-table copy or hot-weight tile winners without a new mechanism is low priority because prior serving comparisons were neutral.

Estimate whole-model value using the newly measured critical-path fraction `f`: a component sped up by `s` gives at most `1 / ((1-f) + f/s)` under a valid nonoverlapping decomposition. Do not substitute weight-byte fraction or summed overlapping trace durations for `f`.

## E3 Increase useful draft yield

The existing DFlash2 pipeline already generates candidates from a U2 coarse head, reranks its top 32 with the target FP8 head, retains the selector's candidates and chooses one path with a learned bilinear edge score. Re-adding target reranking is not new work. Sources: [DFlash2 implementation](../arch/common/rad_block_dflash2.h), [recipe audit](swift-recipes-audit.md).

First measure the first rejection's cause on fixed held-out fixtures: whether the verified target token was absent from coarse candidates, removed by reranking/truncation, or present but missed by the selector path. Inspect thinking and tool-call regions separately. Store candidate IDs, scores, positions and verifier outcomes for controlled fixtures; do not equate top-k recall with accepted-prefix length.

If candidate recall is the problem, test a wider coarse candidate set, for example 32 → 64 → 128, while keeping the final selector width fixed initially. Check each operator's actual supported candidate dimensions before changing constants. Measure extra head/rerank work and the whole round. The retained selector tables are indexed gathers, so an inventory of their full size does not predict the traffic increase.

If coarse quantization is the problem, prototype refitting a U2 proposal head against decoded values of the existing FP8 target head. This can preserve target weights and does not require pretending that deleted BF16 source shards are available. It needs a conversion utility and a separate container; it is not an existing recipe-only switch. Higher draft precision is a later candidate if a small held-out study shows recall benefits worth its additional bytes.

If the selector is the problem, test candidate/path ranking changes with the
recovered-code integration. The earlier fixed-parameter study is inconclusive
for this workstream: calibration and candidate width are pending, with no
accepted winner or rejection. Learn on one capture set and evaluate frozen on
held-out prompts; preserve target sampling and grammar semantics.

The direct [DFlash2 comparison](megacapybara-bandwidth-research.md#direct-dflash2-comparison-2026-10-30) changes the next priority. Radiance's DFlash2 always proposes the selector argmax, then accepts agreement with a target draw. The open upstream [selector and verifier](https://github.com/z-lab/dflash/blob/main/dflash/model.py) instead sample each conditional selector distribution, retain its probabilities and use rejection/residual sampling. The noncausal backbone does not prevent defining this law conditional on fixed block features and previously selected draft tokens. A stochastic implementation must actually draw from the stored law; scores from the existing argmax path are not sufficient.

Prioritize a default-off stochastic DFlash2 prototype before another constant-weight sweep. Reuse the local [coupling arithmetic](../abi/rad_spechub.h) and sampler integration where appropriate, while extending the current serial-MTP-only engine binding to block proposals and supporting the selector's 16 candidates (or explicitly labeling a K=8 prototype). Verify target-distribution preservation statistically, including disjoint/overlapping supports, predecessor-dependent paths, grammar, penalties, EOS, issue-ahead and continuation. Then compare sampled and greedy serving with the same target/configuration and held-out fixtures. Stochastic coupling changes fixed-seed outputs; message identity is not its correctness criterion. MegaCapybara's precise acceptance rule remains unknown because its engine source is unpublished.

## E4 Keep bandwidth gains as context grows

Compare measured round time at 2K, 8K, 32K and 128K actual context, holding other conditions fixed where resources permit. Fit a descriptive curve and attribute its slope using current attention and recurrent-state timings; do not assume a linear curve proves DRAM saturation. The research note calculates why KV and speculative state can become material.

For full attention, inspect reuse of K/V tiles across the eight verification queries, split-KV choice, workgroup geometry and intermediate reductions in [the GQA6 kernel](../libr4d/r4d_attn_decode_h256_gqa6.hip). Prefer reading a tile once for several queries when the measured register/occupancy tradeoff wins. Verify page tails, positions, causal visibility and the single-row path.

For GDN, preserve the existing register-resident recurrence and inspect the selected state representation before proposing traffic savings. The live graph declares `state_form=anchor`: anchor storage plus replay factors already avoids a full state write per candidate. Do not propose accepted-prefix replay as if it were absent. A new experiment would need to improve the actual factor layout, duplicate page-shift writes, replay cost or register/workgroup geometry while preserving the anchor's page-marker and read-before-write invariants. Include convolution state, next-round dependencies and checkpoint costs in `T`. Do not discard state or factors on which subsequent issue-ahead work depends. Prior cached/non-temporal store-policy changes did not win; retrying those alone needs new evidence.

The existing `fp8_v4` and `k6_v4` KV options are a separate quality-affecting branch for long context. FP16 recurrent state, if exposed and supported by the complete graph, is also a quality experiment. Compare long-horizon continuation and held-out quality, not just a short greedy answer. Neither may be reported as a lossless kernel speedup.

## E5 Test whether a draft forest is worth building

MegaCapybara documents alternate candidates at uncertain positions and shared verification of trees. Its [v1.35 release](https://github.com/perkel666/MegaCapybara/releases/tag/v1.35) shows the strongest gains at concurrency above one, while single-agent coding remains approximately unchanged. Do not use its multi-agent gains as a C1 forecast.

Start with an offline first-divergence study using E3's captured candidates: how often is the target's next token the second or third proposal when the linear path fails? This is an optimistic bound for recovering that divergence only. Later logits on the original linear path are conditioned on the wrong prefix and cannot establish how far a corrected branch would continue.

If that bound is promising, use a shadow verifier on controlled fixtures to price a small tree, initially a single alternate at one position. Compare fixed verification-row budgets such as 8, 12 and 16, plus an unrestricted linear baseline. Only include larger budgets after checking kernel bands, graph buffers and VRAM. The decision is `A_tree / A_linear > T_tree / T_linear`, with a margin above measured noise.

Full implementation needs:

- Parent indices and absolute positions for every node, with attention visible only to that node's ancestors and the committed prefix.
- Branch-specific GDN recurrence and convolution state. The current rolling linear window is not a tree state layout; a mask alone cannot fix this.
- Branch-correct target hidden taps and drafter context. Commit only the chosen path and restore its state at rejection, stop, prefix save/restore and the next round.
- Grammar states and RNG coordinates consistent with sequential target sampling. At each prefix, a correctly coupled target outcome (or ordinary target draw on the agreement path) selects an eligible child or emits a correction. Do not choose among independent branch draws for better acceptance.
- Valid lifetimes under device acceptance, issue-ahead, cancellation, preemption and cache eviction.

Use a CPU reference for a tiny tree and correctness cases before a full-model performance run. Validate shared-prefix equivalence and stale-state isolation. Shadow evaluation never commits its branch state into the serving cache. Reject the C1 implementation if added state/rows erase the yield gain; revisit batching only in the separate concurrency track.

## E6 Remove measured submission gaps

The current engine already has recorded pass playback, device acceptance and issue-ahead. Historical statements that block drafting cannot pipeline are superseded by the [rebase](RADIANCE-REBASE.md). A full device loop is not the same as existing pass recording. Sources: [recorded passes](../core/runtime/ctx.h), [scheduler advance](../core/sched/advance.hip).

Correlate queue dependencies, dispatches and host events before calling an uncovered interval GPU idle. Check recording/playback hit rates and shape churn. If exposed packet/barrier gaps are material, investigate the backend's chained-launch machinery for this Qwen/DFlash route in an isolated build. Existing documentation enables chaining for selected Gemma routes after measurements; it is not a generally beneficial switch for Qwen.

Test unchanged kernel order and data dependencies first. Only then consider a wider device-executed loop, with explicit stop, cancellation, grammar/RNG state, bounded progress and issue-ahead ownership. Measure added polling and reduced scheduling flexibility. If kernels already cover the critical path, deprioritize this work rather than inferring a gain from fewer host calls.

## E7 Bound the head and sampler opportunity

Use the current FP8 target head, not an assumed BF16 head. Profile full-distribution sampling, grammar and reranking separately. A greedy GEMM-plus-argmax variant can be evaluated as a limited temperature-zero fast path, but it cannot replace stochastic or grammar sampling without preserving their distributions and constraints. Reuse production-contiguous strides; the earlier apparent head-alignment win disappeared when the fixture matched serving.

The approximately 1.27 GB head is a modest part of the approximately 16 GB inventory allowance. Halving it saves roughly 0.64 GB, only about 4% of that allowance. Changing target-head precision may affect quality and requires a separate conversion and evaluation; it cannot explain or promise a twofold gain on its own. MegaCapybara's mixed quantizations motivate a quality-versus-bytes study, not an assumption that a smaller model preserves Swift's behavior.

## Confidence scheduling and concurrency

MegaCapybara's confidence scheduler suggests choosing draft effort by expected yield per cost. For C1 DFlash2, depth is relatively cheap because a block is proposed in one pass. The historical local sweep favored all seven drafts. The executable logic in [Scheduler::init](../core/sched/scheduler.cpp) supports `--draft-window adaptive` for block drafters: the block is proposed whole and the verified prefix is selected from observed acceptance and measured costs. The controller header's serial-only comment is stale. This is not a fresh confidence-head policy; such a policy would need a scheduling point after proposals exist or a predictor for the next round, with all costs included. Prove active flags and verification row counts on the exact tested build. Sources: [controller](../core/sched/draft.h), [speculation guide](GUIDE.md#46-speculative-decoding).

Implement a block-depth/row-budget policy only if E0 shows a cost curve and held-out acceptance patterns that beat the fixed block. Compare static legal depths first; retain native block generation semantics and verify which flags alter actual drafter rows. Do not claim that the old 1.3 verify-prefix switch remains an active 1.12 ablation. Likewise, `--draft-short-from` is a concurrency-driven short-block feature, not an automatic C1 win.

Continuous batching, shared prefix pages and queue-aware cache eviction mainly improve multi-agent aggregate throughput, memory capacity or request latency. They are useful later, but cannot establish doubled C1 generation speed. The selected profile currently permits one sequence. Treat any C2/C4 experiment as a separate resource/configuration study with per-stream latency and aggregate TPS both reported; preserve the configured headroom and prove allocation fit before running it.

## Evidence required to keep a change

For each experiment retain an invocation/configuration receipt, source and binary identities, route evidence, raw request results, metrics before/after, correctness results and a concise decision. Failed/error/truncated responses cannot silently enter successful throughput totals. Calculate pooled rates from sums of tokens and time, not the arithmetic mean of per-request TPS. Report each workload/context slice as well as the pooled result.

Exact arithmetic/layout changes should retain exact outputs where their contract requires them. Changes to accumulation order need numerical bounds and sampling/acceptance checks. Proposal changes must preserve target verification. Target/cache precision changes need explicit quality evaluation. Include grammar, reasoning, rejection at different offsets, EOS, warm continuation and cancellation checks where the changed path touches them.

Keep only improvements demonstrated in uninstrumented full-model runs and a final sustained workload. A diagnostic trace, higher native bandwidth, more accepted drafts or fewer launches alone is not a serving speedup. Inspect register/spill and resource regressions under the normal competing-work condition before selecting defaults.

## First experiment batch

1. Fingerprint the selected executable and plugin bundle and establish E0's C1 baseline on code, thinking and tool fixtures at 2K/8K context.
2. Check E1 eligibility first. The current two-slot graph has no fused op, so skip its no-op toggle comparisons. A future isolated no-critic configuration is a separate track.
3. Recapture attribution on the recovered integration; kernel changes require native parity and fresh repeated timing gates. Earlier lookahead verdicts are excluded.
4. Test the winner at longer actual context and under a sustained growing-conversation workload before calling the 150 tokens/s goal achieved.

This sequence can reveal a useful existing-kernel adaptation before committing to the much larger draft-forest or execution-loop projects.
