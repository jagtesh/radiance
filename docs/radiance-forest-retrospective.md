# Forest retrospective: recover yield before adding machinery

2026-10-31. Read-only investigation of implementation commits `45f26c69` and `d13f0243`, pinned GPU receipts, and the newly collected linear rejection diagnostic. This report changes no implementation, checkpoint, service, or measurement. **Measured** means a receipt supports the observation; **inference** means the code or arithmetic supports an explanation; **hypothesis** means an experiment is still needed. Earlier documentation-derived E1–E5 winner claims are excluded.

## The user was right about 150–161 tok/s

The successful runs were real sustained 4,096-token measurements, not all short bursts. On `reason-quorum`, all five deployed greedy runs exceeded 150 tok/s; the median was **160.721**. The BF16 selector/block comparison also exceeded 150 in all five runs, median **160.823**. Those successes deserve to be the starting point. They do not establish the separate coding/reasoning and sampled acceptance gates, but calling the whole effort simply “below 150” obscures useful evidence.

The strongest clue is that successful and unsuccessful prompts cost almost the same time per round. In the deployed five-repeat medians:

| Greedy prompt | Decode tok/s | Charged round ms | Committed tokens/round |
|---|---:|---:|---:|
| code-cache | 140.256 | 31.936 | 4.477 |
| code-log | 139.663 | 31.932 | 4.457 |
| code-dag | 133.940 | 31.939 | 4.276 |
| reason-quorum | **160.721** | 31.961 | **5.133** |
| reason-schedule | 143.674 | 31.945 | 4.587 |
| reason-inference | 132.261 | 31.944 | 4.223 |

These are separate medians, not a ratio estimator. The arithmetic nonetheless makes the explanation clear: quorum amortized essentially the same round over more accepted tokens. At 32 ms, 150 tok/s requires 4.8 committed tokens/round. The successful path already delivered more than that. We should study why its proposals survived, then improve weaker contexts without disturbing the working route.

Evidence: [successful-run receipt](../experiments/megacapybara/results/20261031-successful-serving-study-v1/receipt.json), with underlying measurement hashes; [deployed measurements](../experiments/megacapybara/results/20261031-sustained-deployed-v2/measurements); [BF16 block measurements](../experiments/megacapybara/results/20261031-bf16-block-sustained-v2/measurements).

## What the current forest actually buys

**Code-supported finding:** serving does not yet use the recovered adaptive tree builder or sampled RRS. It uses the recovered conditional score arithmetic, then constructs one fixed tree:

```text
anchor → 1 → 2 → 3 → 4 → 5 → 6
                             ↘ 7 (alternate at logical depth 6)
```

The eight-row budget includes the anchor. Seven linear draft positions became six primary positions plus one alternate at the sixth position. This protects only a rejection after five correct draft tokens. It cannot rescue an earlier failure and has no continuation below the alternate. Its maximum ordinary commit is six accepted drafts plus a bonus: **seven tokens**, versus **eight** for seven accepted linear drafts plus a bonus.

Under identical primary predictions, target arithmetic, and starting prefix, the expected yield change versus seven linear drafts is:

```text
P(first five drafts correct AND alternate sixth token correct)
  - P(all seven linear drafts correct)
```

This is a structural comparison, not a measured counterfactual: our actual implementations also change arithmetic and subsequently token histories. It explains why a correctness scaffold can be a bad performance topology even when every component works.

**Measured:** the six 1,024-token post-pack-fix runs executed 1,676 forest rounds and selected the alternate only **39 times (2.33%)**. Each alternate can buy at most one token versus that same six-primary chain at that prefix. The observed local salvage ceiling is therefore about **0.0233 token/round**, or **0.70 tok/s at 33.3 ms**, before charging the sacrificed seventh linear position. This is not a full-run counterfactual; different accepted paths change later proposals. It is enough to reject the idea that the present alternate leaf is delivering a large yield benefit.

Source: [proposal kernel](../core/sched/forest_proposal.hip), [proposal contract](../core/sched/forest_proposal.h), [greedy verification](../core/sched/forest.h), [six post-fix measurements](../experiments/megacapybara/results/20261031-native-forest-pack-skip-screen-v1/measurements).

The recovered support builder instead admits the highest remaining cumulative probability mass across eligible children, recursively extending admitted nodes. It can put breadth where probability warrants it. Its optional child sampling and RRS are separate requirements. The serving implementation presently bypasses that selection policy. **A poor result from this fixed leaf fork does not measure the potential of the recovered forest algorithm.** Conversely, mass-priority allocation is not automatically optimal on this hardware: fork reconstruction and depth-dependent acceptance have costs the probability objective does not include. Source: [recovered support builder](../experiments/megacapybara/ptx-port/forest_support.hip), functions `tree_distribution` and `mc_tree_build_body`.

## The new rejection evidence points much earlier in the tree

**Measured, diagnostic only:** the proven BF16 linear path captured all 1,310 reached first rejections across six 1K outputs. Of those, 123 missed the coarse candidate set, 47 were truncated before the retained set, and **1,140 (87.0%) retained the target token among the final 16 but selected another token**. Offsets zero, one, and two account for 788 failures, **60.2%**. The current alternate only addresses offset five, which accounts for 103 failures, **7.9%**, and then only if the target is the runner-up under the forest scoring law.

This is strong evidence to investigate ranking and early branching before widening candidate retrieval. It is not evidence that all 1,140 failures are cheaply recoverable: membership does not tell us target rank, margin, calibration, or whether descendants remain useful after switching predecessor. The diagnostic also disables issue-ahead and performs extra readbacks; its rates are not the production throughput baseline.

Evidence: [per-request attribution and capture coverage](../experiments/megacapybara/results/20261031-proven-linear-acceptance-study-v1/attribution.json). No historical edge-scale or width winner is imported into this recommendation.

The subsequent 4K diagnostic strengthens this interpretation while preserving the known-good text: DAG had 651 selector misses among 748 first rejections; quorum had 436 among 482. All captures matched, and both complete 4,096-token streams exactly matched the earlier BF16 block baseline. Thus selector misses remain dominant beyond the first 1K, including on the successful prompt. Their existence alone does not explain the speed difference; frequency, failure depth, and rank must be compared. Diagnostic timings remain excluded. Evidence: [long attribution](../experiments/megacapybara/results/20261031-proven-linear-acceptance-study-long-v1/attribution.json), [long token parity](../experiments/megacapybara/results/20261031-proven-linear-acceptance-study-long-v1/token-parity.json).

## Separate four changes that have been conflated

1. **Topology loses a draft depth.** This is the exact structural effect above. Measure it with identical arithmetic and common starting states.
2. **Proposal scoring changed.** The deployed-compatible selector uses BF16 hidden projection output. Current architecture declares `df_hp` FP32. The recovered lattice uses explicit `__fmaf_rn`; the established selector accumulates multiply/add under the native no-contraction build convention. Native selector ties prefer the lower candidate index; forest ties prefer the lower token ID. All can change the primary path before any alternate helps. More precise arithmetic is not necessarily more compatible with a trained/established selector. BF16 restoration matched all six deployed 4K greedy cases in the recorded ablation, but that does not alone identify a forest throughput cause.
3. **Target attention arithmetic changed.** Packed linear query waves can trigger lazy rescaling across queries. Forest requires sibling independence. The new one-query-per-wave route preserves within-query behavior while isolating siblings, but changes packing and rounding. This can change target argmax, text, and all subsequent acceptance statistics independently of proposal quality.
4. **Scheduling and commit work changed.** Forest disables issue-ahead, reads status/parents back, republishes topology through the scheduler, and performs a selected-path commit pass. These costs affect the denominator even with identical output tokens.

Sources: [native selector](../libr4d/r4d_dflash_select_bf16.hip), [native compilation convention](../libr4d/CMakeLists.txt), [recovered lattice arithmetic](../experiments/megacapybara/ptx-port/selector_pairs_body.hpp), [architecture buffer declaration](../arch/qwen35_fp8/qwen35_fp8.cpp), [BF16 parity receipt](../experiments/megacapybara/results/20261031-selector-bf16-greedy-parity-v2/greedy-parity.json), [attention](../libr4d/r4d_attn_decode_h256_gqa6.hip), [engine proposal/commit](../core/engine_draft.cpp), [issue-ahead policy](../core/engine.cpp).

## The costs are real, but denominator tuning alone is insufficient

The original cumulative instrumented forest profile attributed 1,162.447 of 8,585.280 ms to selected-path commit, 5,758.222 ms to target projections, and 192.213 ms to attention/positions. These include warmup and prefill; they are not an uninstrumented round decomposition. They support inspecting commit work, not forecasting a 13.5% serving speedup.

The identity-path optimization was useful: the five-repeat matched code-cache control improved from median **101.621 to 104.865 tok/s (+3.19%)**, with identical 1,024 output tokens and separated observed ranges. It avoids copying state/history/KV/hidden rows that already occupy the selected prefix. Keep that improvement. The kernels still launch, traverse/validate paths, and return; the engine still issues the auxiliary pass. Eliminating those launches or using indirection could save more, but needs measurement.

After that fix, the six 1K forest controls cost approximately **33.19–33.34 ms/round**, yielding **3.38–4.08 output tokens/round**. Their throughput medians are about 102 coding and 121 reasoning. Comparing those directly with 4K medians of 140/144 exaggerates a causal claim: output length, generated history, selector precision, scheduling, and numerical route differ. Even the fresh same-length linear diagnostic is instrumented. Nonetheless, the post-fix forest is not spending twice as long per round; its low yield is central. At 33.3 ms it needs roughly **5.0 tokens/round** for 150. Recovering a millisecond cannot turn 3.4 into five.

Sources: [instrumented profile](../experiments/megacapybara/results/20261031-native-forest-profile-v1/profile.json), [matched five-repeat receipt](../experiments/megacapybara/results/20261031-native-forest-pack-skip-repeat-v1/receipt.json), [state compaction](../libr4d/r4d_forest_state.h), [KV/hidden compaction](../libr4d/r4d_forest_pack.hip).

The implementation also builds all seven 16×16 score planes although the fixed topology selects from only six conditional rows; for position zero only one predecessor is meaningful. It calls the existing drafter selector before overwriting its proposal. This redundancy is a code-supported optimization opportunity, not a measured bottleneck. Keep the full lattice if adaptive branching needs it; avoid optimizing an intentionally weak fixed tree into permanence. Buffer/weight name searches every round are another cleanup opportunity, unlikely by themselves to explain the yield deficit.

Compact GDN anchor/replay already avoids full recurrent state per node. Its remaining fork work reconstructs a parent from the advanced anchor and retained factors, with synchronization. A broader tree may increase that cost. The eight-row primary-plus-leaf case understates costs of multiple early forks; a sixteen-row win cannot be assumed from a larger node count. Source: [native recurrent update, TREE=3](../libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip).

## Correctness investigation was necessary, but the experiment order was weak

The attention investigation found a real numerical isolation issue. Latest native attention checks pass 28 fixtures/182 nodes, including high scores and sibling poisoning; 178 nodes are byte-identical to serial callback output. This is useful groundwork. Whole-engine controls show that both ordinary speculation and forest differ from one-token decoding. The revised forest moves its first divergence from the serial reference from index 38 to 114; the linear route already differs at index 20. Thus “match linear bytes” and “match serial bytes” were not interchangeable specifications.

The mistake would be to keep chasing complete-answer token identity without freezing the reference arithmetic and locating the first logit-margin crossing at a common prefix. Conversely, passing a numeric tolerance does not prove all selected state or sampling laws correct. Preserve node isolation, state/commit gates, and completed-sequence sampled tests. Use identical-prefix layer/logit diagnostics to resolve numerical differences; do not let free-running text divergence masquerade as evidence of poor proposals.

Source: [routing audit](../experiments/megacapybara/results/20261031-forest-routing-audit-v1/receipt.json), [attention receipt](../experiments/megacapybara/results/20261031-native-forest-abi-attn-v3/receipt.json), [anchor/state receipt](../experiments/megacapybara/results/20261031-native-forest-abi-anchor-v2/receipt.json), [KV/hidden receipt](../experiments/megacapybara/results/20261031-native-forest-abi-pack-v2/receipt.json).

The larger process error was optimizing infrastructure before establishing that the proposed topology could repay its cost. The plan explicitly called for a small correctness scaffold, so building it was justified. Treating it as the main performance candidate for too long was not. Successful 160.8 runs, stable round cost, and first-failure position/rank should have driven the next experiments sooner. The current implementation is a reusable branch-state substrate, not yet a fair performance test of the recovered forest.

## Ranked experiments and decision rules

| Priority | Experiment | Expected information/value | Decision rule |
|---|---|---|---|
| 1 | On the proven BF16 path, capture retained target **rank**, top-score margins, unary/edge components, position, and continuation phase at reached first failures. Keep this separate from throughput. | Very high; tells us whether rank-2 rescue, reranking, or broader retrieval addresses actual failures. | If target is mostly rank 2–3 early, test early branches. If ranks are diffuse, do not assume one alternate helps. |
| 2 | Common-prefix replay comparing native BF16/no-contraction/index-tie and recovered lattice arithmetic; distinguish selected IDs, target logits, and near-tie margins. | High; separates proposal arithmetic from target packing and topology. | Freeze one explicitly documented reference for subsequent paired tests. Preserve the known-good bundle. |
| 3 | Shadow topology evaluator: same captured anchor/state, compare seven-node chain, current leaf fork, early fork with descendants, and recovered mass-priority admission. Actually evaluate target nodes along each branch. | Highest direct information about forest potential; avoids free-running history confounds. | Advance only trees with measured expected committed yield sufficient to repay measured round cost. Candidate membership alone cannot supply descendant values. |
| 4 | Adaptive eight-row policy: retain full linear depth when confident; spend a row on an alternate only when calibrated rescue value exceeds the lost depth value. Give useful early alternatives descendants. | High potential; retains the successful quorum behavior and targets expensive early failures. | Beat the seven-draft chain on held-out prefixes and then matched end-to-end runs; no prompt-specific policy. |
| 5 | Bounded reranking/configuration study on the proven path, calibrated on one split and evaluated on held-out prompts. No checkpoint modification. | Potentially cheaper than forest; addresses retained-target failures without new state machinery. | Choose by realized accepted-prefix length per full round, not top-1 accuracy alone. Reject historical undocumented scale/width winners. |
| 6 | Once topology earns its rows, eliminate redundant selector work, cache handles, retain metadata on device, and capture fixed-budget proposal/commit graphs; then restore issue-ahead with ownership tests. | Medium; removes overhead without relying on hypothetical matrix gains. | Keep only repeated matched gains. Do not sacrifice cancellation, sampler ownership, or sibling isolation. |
| 7 | Sixteen-row cost/yield sweep after eight-row correctness, using cost-aware admission penalties for forks/replay. | Conditional; more breadth/depth may outweigh extra projection/state work. | Require `yield16 / round16 > yield8 / round8`, measured end to end, with headroom intact. |

Creative hypotheses worth falsifying:

- **The best forest policy may frequently choose a chain.** A fixed branching mandate spends scarce rows even when the successful path is already predictable. Allowing zero forks is essential.
- **Optimize survival, not local classifier accuracy.** A reranker could improve early acceptance while harming the rare long accepted streaks that make quorum fast. Measure the entire survival curve and expected committed length.
- **Calibrate admission against target agreement rather than raw selector probability.** The recovered selector is a proposal law, not proof of acceptance calibration. A frozen lightweight calibration table over margin/depth may allocate rows better without modifying checkpoint weights. For sampled operation, any proposal changes must be reflected in actual Q and the joint verifier tests.
- **A cheap alternate without descendants is often wasted budget.** An early alternate can save one token, but alternate continuation is what can amortize a whole target round. Measure two short branches against a long trunk rather than equating branch count with useful coverage.
- **Logical commit/indirection may beat copying.** Preserve immutable branch factors and map the selected path into the next round. This could remove per-layer pack work, but risks lifetime bugs and more complex KV/state indexing. Attempt only after expected yield justifies forest.
- **Precision compatibility may matter more than nominal precision.** BF16 restoring deployed behavior does not prove a training bug or quantization mismatch; it does justify treating precision and tie conventions as explicit variables instead of quietly “upgrading” arithmetic.

Stop conditions are economic rather than aesthetic. Retire the current fixed leaf topology as a speed candidate unless matched replay demonstrates positive net yield. Pause broader forest optimization if its measured yield upper bound cannot cover its measured time cost. Keep verified improvements such as identity-pack skipping and reusable state correctness work. Continue the proven linear acceptance route in parallel with bounded forest experiments. Do not start a ten-minute qualification soak until the required repeated category medians pass; do not present that administrative gate as a denial of the already-real 160.8 result.

Sampled forest remains a separate missing feature: greedy selection is not sampling without replacement, and the integrated verifier does not yet implement recovered RRS. Component RRS fixtures and completed two-token toy laws are valuable references, not a completed serving distribution test. Grammar/tools, stops, and constrained requests currently fall back to linear; their throughput must be labeled as fallback. Source: [engine eligibility gate](../core/engine_draft.cpp), [recovered RRS evidence and integration boundary](../experiments/megacapybara/mcproto/rrs-verifier.md).

## Addendum: fresh rank tracing narrows the next experiment

The ABI29 BF16 linear diagnostic reproduces both full 4,096-token outputs exactly against the proven ABI28 BF16 block reference. It ranks all 748 DAG and 482 quorum first rejections. **These ranks describe retained head-rerank candidate order before conditional edge scoring, not conditional proposal probability or selector-score order.** They cannot establish that the target is the conditional selector's runner-up.

| First-rejection trace | Target head rank 0 | Rank 1 | Rank 2 | Wrong selected token at head rank ≥8 |
|---|---:|---:|---:|---:|
| DAG | 66 | 263 | 100 | 18 / 748 |
| Quorum | 40 | 209 | 77 | 11 / 482 |

The concentration near the front of head-rerank order makes a comparison between head-ranked alternatives and conditionally ranked alternatives informative. It does **not** predict a rank-two branch recovery rate: the current forest uses conditional scores, and alternate descendants still require actual target evaluation.

It also weakens the case for blindly narrowing retained width from 16 to eight. Only **29 / 1,230 (2.36%)** observed wrong selections lie outside the first eight head-ranked candidates. With unchanged scores and predecessor at those recorded prefixes, simply excluding ranks eight and above could change only those observed first-failure choices. This is a local choice bound, not a full-run benefit bound; changed continuations can alter later failures. Harm to currently accepted rounds is unmeasured. Width narrowing could still affect runtime, but neither acceptance benefit nor a net speedup follows from these traces.

Refine priority one to capture **conditional selector ranks and score margins**, alongside head-rerank order, at both rejected positions and a representative sample of accepted positions. That supplies the missing comparison: whether conditional edges correctly rescue head mistakes, create mistakes, or merely fail to resolve close alternatives. Then test head-based versus conditional-based branch admission on common prefixes, with accepted-prefix survival and full round cost as the objective. Evidence: [rank summary and output parity](../experiments/megacapybara/results/20261031-proven-linear-rank-study-v1/rank-summary.json), [matched attribution](../experiments/megacapybara/results/20261031-proven-linear-rank-study-v1/attribution.json).
