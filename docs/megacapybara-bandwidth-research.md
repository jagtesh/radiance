# MegaCapybara bandwidth comparison and Radiance performance targets

Recorded 2026-10-29 against Radiance application commit `7bf98abfec12a025c29d5546d69fcd4e8d462c13`. Companion: [experiment plan](megacapybara-experiment-plan.md).

Operator correction, 2026-10-30: this is historical documentation-based research,
not recovered-code validation. **100–200 tokens/s and the optimization conclusions
below remain pending / unverified.** Earlier inferred kernel, coupling, calibration
and forest tests are inconclusive and excluded from current conclusions. Do not
use their results, positive or negative, to establish headroom or priorities.
Use the [corrected status](megacapybara-experiment-plan.md#current-status-and-evidence-rule--2026-10-30)
and its recovered-PTX/binary-derived evidence links. Preserved deployment facts and
bandwidth arithmetic are not proof of achievable MegaCapybara-like performance.

## Conclusion and scope

For one R9700 running the local dense Swift 27B MXFP4 target with DFlash2, 100–200 output tokens/s is a plausible optimization range. Approximately 150 tokens/s would double the operator's reported current average of approximately 75. That is a credible target, not a measured improvement or a guaranteed minimum. Two hundred requires favorable speculative acceptance, efficient weight reads and suitable context/load conditions.

The 75 tokens/s observation already includes thinking tokens when the client uses Radiance's output usage. There is no uncounted reasoning work that explains away the gap. Cherry Studio's standard throughput field measures generation rather than the whole request; prompt ingestion is therefore not a sufficient explanation for that reading. The bandwidth comparison still supports investigating substantial headroom.

The MegaCapybara comparison is a bandwidth-scaled benchmark estimate, not a physical ceiling. Its model quantizations, kernels, speculative policy, sampling and test prompts differ from ours. Sustained means averaging over committed output during continued generation, not the instantaneous rate of an SSE burst. A guarantee across every prompt, context and competing GPU workload is not established.

## Deployment being estimated

The selected [Swift profile](../deploy/llama-swap/profiles/radiance-swift.json) names:

- One GPU, TP1 and one active sequence.
- `models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad`.
- The staged `build/tool-strict-pinned/bin/radiance` executable and `build/radiance-1.12-m2xfp/radiance_home` plugins.
- FP8 attention KV, training context selected with `--max-model-len 0`, 6144 MiB headroom, medium reasoning and function-level tool strictness.

That no-critic profile was the initial configuration reference. Subsequent live inspection on 2026-10-29 found the resident process using [the critic-enabled profile](../deploy/llama-swap/profiles/radiance-swift-with-critic.json), executable `build/critic-2k/bin/radiance`, and the same plugin home. It declares two physical slots, one normal and one reserved critic, while normal concurrency remains one. The live graph has no `gemm_mxfp4a8_gated` op: the retained fusion requires `g.max_seqs == 1`, so toggling it is a no-op on this deployment. Gate/up and down select register-streaming GEMV at the eight-row verification band. See the [live route receipt](../experiments/megacapybara/results/20261029-e0-live/routes.json).

The [build specification](../deploy/radiance-update/tool-strict/build.json) pins the earlier executable source separately from the plugin bundle. Performance experiments must fingerprint both rather than assuming the profile or working tree identifies the resident process. The inspected application, `build/upstream-update` and `build/tool-strict-source` contain the newer register-streaming MXFP4 kernel and the retained gate/up fusion.

The target has 64 layers: 48 Gated DeltaNet layers and 16 full-attention layers. Its width is 5120, vocabulary 248320 and FFN width 17408. DFlash2 has five layers and an eight-position block: one anchor and seven draft positions. Eight positions do not mean eight accepted tokens or eight concurrent conversations. Sources: [target config](../models/swift-abliterated/source/config.json), [drafter config](../models/swift-abliterated/draft/config.json).

## What the token rate counts

For this server, output usage counts committed answer text, reasoning and generated tool-call tokens. Accepted speculative tokens count once. Rejected proposals consume execution time but do not count as output. Prompt tokens do not belong in an output-throughput numerator.

Radiance exposes two useful calculations:

```text
generation TPS = 1000 * (predicted_n - 1) / predicted_ms
request TPS    = 1000 * predicted_n / total_ms
```

Here `predicted_ms` spans the first generated token to the last. `total_ms` includes the initial server wait. This convention excludes the first token from the generation numerator because it is produced by prefill. Sources: [timing implementation](../core/server/server.cpp), [usage and rate serialization](../core/server/oai.cpp), [timing definitions](GUIDE.md#510-response-timings).

Cherry Studio v2.1.8's normal message rate uses output tokens divided by generation duration; its legacy timing path explicitly subtracts time to first token. A separate end-to-end rate uses full duration. Radiance's reasoning count is a subset of completion tokens, not an additional count to add. Pi's denominator depends on the installed display/extension; the specific operator display has not been identified. Some extensions estimate tokens while streaming and use provider usage when finished. These clients cannot see discarded internal draft tokens through ordinary completion usage. Sources: [Cherry calculation](https://github.com/CherryHQ/cherry-studio/blob/v2.1.8/src/renderer/components/chat/messages/frame/messagePerformance.ts), [Cherry display selection](https://github.com/CherryHQ/cherry-studio/blob/v2.1.8/src/renderer/components/chat/messages/frame/MessageTokens.tsx), [one Pi extension's definitions](https://github.com/adamcjm/pi-tps-live#how-the-number-is-measured).

## Bandwidth normalization

R9700 peak bandwidth is 640 GB/s. RTX 5090 stock bandwidth is 1792 GB/s. Their ratio is `640 / 1792 = 0.3571`. If the 5090 memory bandwidth scales with the documented 20% memory overclock, the ratio becomes `640 / (1792 * 1.20) = 0.2976`.

The README explicitly identifies the overclock for its earlier headline table; its later v1.35 model table does not repeat that clock condition. Both normalizations are shown rather than treating every published table as an identical experiment. Sources: [AMD specifications](https://www.amd.com/en/products/specifications/professional-graphics.html), [NVIDIA specifications](https://www.nvidia.com/en-gb/geforce/graphics-cards/50-series/rtx-5090/?trk=article-ssr-frontend-pulse_little-text-block), [MegaCapybara README](https://github.com/perkel666/MegaCapybara#features), accessed 2026-10-29.

Applying those ratios to the README's v1.35 single-agent coding figures gives:

| MegaCapybara size | Published tokens/s | R9700 equivalent if stock 5090 | R9700 equivalent if 20% memory OC |
| --- | ---: | ---: | ---: |
| Tiny | 537 | 191.8 | 159.8 |
| Small | 499 | 178.2 | 148.5 |
| Medium | 436 | 155.7 | 129.8 |
| Large | 372 | 132.9 | 110.7 |
| XXL | 307 | 109.6 | 91.4 |

These are calculated equivalents, not AMD measurements. No size is established as equal in quality or streamed bytes to Swift. The published run uses DFlash2 with a draft forest and coding completions up to 2000 tokens. The README's earlier headline conditions specify greedy decoding with thinking disabled. Our reasoning and sampled workloads need their own comparisons. Source: [published model measurements](https://github.com/perkel666/MegaCapybara#models).

The operator's “one third” assumption is sensible as a ratio between cards. It must not be confused with using only one third of the R9700's own bandwidth: at five output tokens and 16 GB per round, one third of 640 GB/s supports only about 67 tokens/s before additional costs.

## Weight traffic model

Summing the displayed tensor sizes in the retained [weight inventory](../models/swift-abliterated/rad-info.txt) gives the following approximate payloads. They are rounded inventory sums, not measured memory transactions.

| Component | Approximate decimal GB | Treatment in text decode |
| --- | ---: | --- |
| Target `blk.*` tensors | 12.98 | Major weight stream |
| Target FP8 `output.weight` | 1.27 | Major weight stream |
| All `dflash.*` tensors | 1.66 | Inventory allowance; not every table is fully streamed |
| BF16 token embedding | 2.54 | Selected rows, not the entire table |
| Vision tensors | 0.92 | Not a full read on every text generation round |

Approximately 16 GB is a useful first approximation for target-plus-drafter weight traffic per round. In particular, the drafter's two approximately 127 MB selector tables are gathered by candidate ID; their full sizes overestimate actual reads. Conversely, repeated reads, activation traffic, recurrent state, KV, candidate reranking and synchronization are outside this simple allowance. The 18.05 GiB RAD file is not the number of bytes obligatorily read per generated token. See [DFlash2 implementation](../arch/common/rad_block_dflash2.h) and [recipe audit](swift-recipes-audit.md).

Define `A` as average committed tokens per round, including the target/bonus token, and `T` as full round time. Then:

```text
TPS = A / T
T_weight = W_round / B_effective
T_round includes weight work plus the remaining critical path and overlap effects
```

With `A = 5` and an assumed `W_round = 16 GB`:

| Output tokens/s | Required round time | Implied weight bandwidth | Fraction of 640 GB/s |
| --- | ---: | ---: | ---: |
| 75 | 66.67 ms | 240 GB/s | 37.5% |
| 100 | 50.00 ms | 320 GB/s | 50.0% |
| 150 | 33.33 ms | 480 GB/s | 75.0% |
| 200 | 25.00 ms | 640 GB/s | 100.0% |

The last row leaves no bandwidth for other traffic. With `A = 6`, however, 200 tokens/s requires a 30 ms round and about 533 GB/s for the assumed weights. At `A = 2.5`, a 33.33 ms round yields 75 tokens/s. Thus acceptance and round latency must be measured independently.

There is material traffic beyond weights. For FP32 GDN state, one complete state across 48 layers is `48 * 48 * 128 * 128 * 4 = 150,994,944` bytes. A hypothetical per-candidate eight-position layout would read one state and write eight candidate states, approximately 1.36 GB of logical state traffic before cache effects. **The live graph instead declares `state_form=anchor`: it uses an anchor plus replay factors, so 1.36 GB must not be charged to every current round.** Read the selected kernel's anchor/factor traffic before assigning a bandwidth budget. Full-attention FP8 K+V payload across 16 layers is `16 * 2 * 4 * 256 * context_tokens` bytes: approximately 0.27 GB at 8192 tokens and 4.29 GB at 131072. These are payload counts, not measured DRAM reads; scales, repeated loads, reuse and other traffic change actual transactions. Sources: [GDN kernel](../libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip), [live graph](../experiments/megacapybara/results/20261029-e0-live/graph.json), [FP8 attention kernel](../libr4d/r4d_attn_decode_h256_gqa6.hip).

## Local measurements that constrain the forecast

The [historical verification sweep](deepinfer-followup-results.md#c1-verification-cost-curve) used two 256-token prompts and 1024-token outputs. At seven verified drafts it measured 33.18 ms per charged round, 151.81 generation tokens/s on code, 240.38 on prose and 186.09 pooled. The pooled round yielded 6.18 tokens. These results establish favorable short-context capability, not performance of the selected 1.12 bundle or a general sustained average.

Historical [ordered comparisons](rdna4-ordered-kernel-results.md) show approximately 153 generation tokens/s and 140 request tokens/s on a 2K-input/1K-output workload. A different 8K-input/512-output workload measured approximately 110 generation and 72 request tokens/s. Those different denominators must not explain a client reading that already excludes time to first token.

Five prior kernel candidates showed no meaningful serving improvement despite some attractive isolated timings. The promoted MXFP4 fusion's historical gain was around 0.4% on one expanded workload. Hot repeated weights, incorrect production strides and inactive routes previously produced misleading conclusions. The [rebase audit](RADIANCE-REBASE.md) records which features survived; old 1.3 experiment switches do not automatically test the new engine.

## Implications for adaptations

MegaCapybara documents weight-efficient kernels, a draft forest, confidence scheduling, compact model/cache formats and shared context management. Its engine source remains unpublished as of the [v1.38 release](https://github.com/perkel666/MegaCapybara/releases/tag/v1.38); these are ideas to implement and test, not CUDA kernels available to port.

The [v1.35 release table](https://github.com/perkel666/MegaCapybara/releases/tag/v1.35) shows approximately unchanged single-agent coding speed and larger gains with many agents. Its changelog separately attributes modest single-agent gains to the forest. These are different comparisons and do not establish a large C1 forest speedup. Full tree verification is particularly nontrivial for Qwen's recurrent GDN state. The companion plan therefore starts with the observed fusion-versus-streaming route interaction, then tests acceptance improvements and branches only when their measured benefit justifies the cost.

The target remains 100–200 generation tokens/s, with approximately 150 as the central engineering goal. The calculations above preceded new GPU measurements. Execution has now started with the [serial resident baseline runner](../experiments/megacapybara/README.md); its live observations supersede configuration assumptions, not the historical results or bandwidth arithmetic. No kernel change, conversion or service reconfiguration was needed for that first baseline.

The [first measured report](../experiments/megacapybara/results/20261029-e0-report.md) now refines the forecast: sampled reasoning fixtures pool at 79.05 tokens/s with approximately 32 ms rounds and only approximately 2.2–2.7 tokens per round on their reasoning segments. A greedy/no-thinking code fixture already reaches 160.86 tokens/s with approximately the same round time. The 150-token/s normal-workload goal therefore needs substantial proposal-yield improvement or a combination of yield and latency gains; the existing data do not support expecting a twofold reasoning speedup from kernels alone.

## Direct DFlash2 comparison, 2026-10-30

This section records the pre-E5 assessment. The later [production promotion](../deploy/radiance-update/dflash2/README.md) makes TP1 Qwen DFlash2 coupling automatic; the historical experimental flag below is no longer required by current source. [Binary inspection artifacts](../experiments/megacapybara/recovered-v1.38/README.md) now provide actual symbols/PTX debug text, but do not establish complete engine parity.

The comparison changes the next experiment priority: implement and evaluate a stochastic DFlash2 proposal with probability-based verification before further global selector-weight sweeps. The completed scalar/K experiments tested one deterministic proposal policy; they did not test this mechanism. Their modest gains do not establish the limit of DFlash2 optimization.

MegaCapybara still publishes documentation and binaries rather than its engine source. Its exact selector arithmetic, sampling law, branch budgets and recurrent-state representation therefore cannot be audited line by line. The distinctions below separate its documented features from observable Radiance code and the open upstream DFlash2 reference.

| Mechanism | Radiance in this checkout | MegaCapybara / upstream evidence |
| --- | --- | --- |
| Drafter model | `incoai/Qwen3.8-27B-DFlash2`, five layers, block 8, two-tap convolutions, rank-256/top-16 selector | MegaCapybara's model card names the same source checkpoint; converted weights need not be identical |
| Proposal topology | Selector commits to one path of seven proposals | MegaCapybara documents second/third-choice branches and shared tree verification |
| Positive-temperature proposal | Selector takes argmax regardless of target sampling temperature | Open upstream selector samples from conditional candidate scores and returns its probabilities; MegaCapybara's exact implementation is unknown |
| Positive-temperature verification | Target samples normally; draft accepted only when the tokens match | Open upstream uses proposal/target probability ratios and residual sampling; MegaCapybara's exact implementation is unknown |
| Draft effort | Current scheduler source supports history-based adaptive block verification, although its header still says serial-only | MegaCapybara documents confidence scheduling and draft length auto/1–7; its precise confidence estimator is unpublished |
| Rollback | Target GDN uses an anchor with replay factors along one accepted prefix | MegaCapybara's forest requires branch-correct state, but its storage/rollback design is unpublished |

MegaCapybara's shared drafter provenance is documented in [its model card](https://huggingface.co/perkel/Qwen3.8-27B-MC). The forest is described in [v1.35](https://github.com/perkel666/MegaCapybara/releases/tag/v1.35), scheduling in [the README](https://github.com/perkel666/MegaCapybara#features), and draft-length controls in [the usage guide](https://github.com/perkel666/MegaCapybara/blob/main/docs/USAGE.md). Local sources are [DFlash2 architecture](../arch/common/rad_block_dflash2.h), [selector kernel](../libr4d/r4d_dflash_select_bf16.hip), [acceptance contract](../core/sample/accept.h), [scheduler initialization](../core/sched/scheduler.cpp) and [GDN state](../libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip).

### The actionable sampling gap

The upstream [PyTorch implementation](https://github.com/z-lab/dflash/blob/main/dflash/model.py) implements `CandidateSelector.select`: at each position it adds the unary score and the predecessor-dependent edge score, samples when temperature is positive, and stores the exact normalized candidate law used for that draw. Its `_rejection_sample` accepts using the target/proposal ratio and samples from the positive residual on rejection. The [MLX implementation](https://github.com/z-lab/dflash/blob/main/dflash/model_mlx.py) uses the same procedure on Qwen3.8, including GDN rollback. This is also stated in the [DFlash2 authors' explanation](https://inco.ai/blog/dflash2/#a-lightweight-path-selector).

Radiance's `r4d_dflash_select_body` instead always takes argmax and publishes token IDs only. `ADV_ACCEPT` compares those IDs with the target sampler's outputs. This preserves the target law under the existing acceptance contract, but forfeits the distribution overlap a stochastic proposal and maximal coupling can exploit.

For a simple analytical example, let the target and a stochastic proposal both give A and B probability 0.5. The current deterministic proposer chooses A and matches a fresh target draw only half the time. A correctly sampled proposal with probability-based verification accepts every proposal because target and proposal laws coincide. Both methods emit the same target distribution; their acceptance differs. This example demonstrates a mechanism, not a measured model speedup. A poor stochastic proposal can underperform the current deterministic choice.

For fixed block features, each position's proposal law can be defined by normalizing its selector scores conditional on the already selected predecessor. The noncausal backbone does not itself prevent constructing these conditional probabilities. The earlier plan overstated that obstacle. Merely normalizing scores from an unchanged argmax proposer would still be incorrect: the actual draw must use the stored law, and the verifier must use its matching residual and independent RNG coordinates.

At the pre-E5 comparison, reusable [coupling arithmetic](../abi/rad_spechub.h) and [sampler integration](../core/sample/sampler.cpp) existed only for top-8 serial MTP, and engine initialization refused block coupling. E5 has now extended that machinery with a separate top-16 DFlash2 state and default-off `RADIANCE_EXP_DFLASH_COUPLE=1` path, publishing actual conditional Q and binding it across issue-ahead. The [E5 runbook](../experiments/megacapybara/E5-runbook.md) records the implementation and gates. Grammar masks, penalties, stop/EOS and continuation still use the target's final sampler plane. Coupling uses FP64 normalization/53-bit uniforms rather than ordinary picking's FP32/24-bit arithmetic: mathematical distribution checks replace fixed-seed message equality, without claiming bit-identical numerical sampler laws.

### Forest and scheduling implications

Keeping several paths is a second concrete mechanism. Current top-K tuning changes which single path survives before verification; it does not implement a forest. A forest can reuse target weight reads across alternate prefixes, but requires attention visibility and GDN/convolution state for each branch. Existing captures show candidate membership only on the reached linear prefix; they cannot measure a corrected branch's later acceptance. Start with the actual frequency of target tokens among the top two/three selector successors, then price a branch with a shadow verifier.

The published forest gains are not internally uniform: the changelog claims approximately 5% code/10% prose for one agent, whereas the v1.35 model table has roughly unchanged single-agent coding rates and much larger multi-agent gains. Treat these as different reported comparisons, not a promise of a large C1 boost. The headline table also uses greedy decoding with thinking disabled; it is not a matched comparison to our sampled reasoning workload.

The prior plan's statement that adaptive verification is restricted to serial drafters is stale relative to executable logic in this checkout: `Scheduler::init` enables it for `RAD_DRAFT_BLOCK` too. This is based on observed acceptance and measured step costs, rather than a fresh confidence-head prediction. Header comments disagree with the implementation, so future experiments must prove active settings and actual row counts from the tested artifact.

At a 32 ms round, 150 tokens/s requires 4.8 committed tokens per round and 200 requires 6.4. Current reasoning segments are far below those yields. Correct stochastic proposal coupling and branch verification are concrete ways to investigate that gap. The subsequent [E5 experiments](../experiments/megacapybara/results/20261030-e5-report.md) now measure coupling in serving and branches in a serial shadow, but a real batched forest remains unimplemented. These results, rather than the bandwidth ceiling alone, determine how much of the gap is recoverable.
