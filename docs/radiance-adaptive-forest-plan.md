# Adaptive forest implementation plan

2026-10-31. This plan implements the chosen direction: **an adaptive eight-row policy that often retains the complete seven-draft linear chain**. It builds on the [retrospective](radiance-forest-retrospective.md) and the proven BF16 selector/recovered-block baseline. It does not modify or deploy that baseline. Source interface inspection began at `616a580a`; the ABI30 promotion proceeding separately, with mode-specific selection and unchanged linear default, must supply its final commit and bundle hashes before paired experiments. That promotion subsequently completed as `1517c534`; all 60 sustained streams and all 12 8K regression streams matched. Current implementation work is tracked in [the working status](radiance-adaptive-forest-status.md).

“Required” below means a correctness or experimental requirement. “Candidate” means a policy or optimization whose value must be demonstrated. No new checkpoint, weaker sampler, reduced thinking requirement, or reduced GPU headroom is proposed.

## Objective and the decision made each round

Let `x` contain information available before target verification: candidate IDs and conditional scores, selected predecessor IDs, depth, context length, request constraints, and measured device cost features. Let `T` be an ancestor-closed tree with at most eight verification rows, including the anchor. The action set always includes `L`, the established seven-draft linear proposal using its established execution route.

Choose the action with the highest predicted **committed tokens divided by complete round time**:

```text
r(T | x) = E[committed output tokens | T, x]
           / E[full round seconds | T, x]
```

Full round cost includes policy evaluation, proposal/lattice construction, target verification, drafter work, sampling, selected-state commit, host/device submission, and any lost overlap. The accounting boundary is identical for chain and tree. Cost models must not omit the full-lattice calculation merely because its cost has already been paid when making a decision; a policy that always computes it must charge it on chain rounds too.

For unconstrained greedy verification without EOS, expected committed yield can be expressed as `1 + sum(probability of accepting each non-anchor node)`: one terminating target token plus all accepted draft nodes on the selected path. EOS and output caps truncate this expression; use verifier simulation for those cases. Probability estimates represent **agreement with the target**, not automatically the softmax of proposal logits. The tree builder's recovered path-mass calculation is a candidate estimator, not a calibrated acceptance oracle.

Branch only if predicted improvement over the full linear action clears uncertainty and measurement noise. One equivalent comparison at estimated baseline rate `rL` is:

```text
DeltaYield > rL * DeltaTime + uncertainty_margin
```

Use conservative held-out estimates, not an arbitrary fixed threshold chosen from benchmark wins. `DeltaTime` includes the route transition and policy overhead. Report predicted versus realized yield/cost and decision frequency. Optimize measured `sum(committed tokens) / sum(full round time)` over a sequence of rounds; do not average per-round ratios. Whole-request measurements remain necessary because each action changes future contexts and proposal opportunities.

**Required:** choosing a chain must retain all seven draft positions. It must eventually execute the established fast linear route, not merely encode a chain inside the slower forest route with issue-ahead disabled. The latter is a useful correctness control only.

Here `LINEAR` denotes an unbranched topology, not a command to change `--dflash-mode` back to `linear`. If the pinned fast reference uses recovered `mc-block` verification, chain decisions must preserve that verifier, coupling, and proposal convention. The adaptive wrapper must not silently substitute another baseline.

## Freeze the working baseline and numerical contract first

Record the promoted baseline's executable, architecture/plugin ABI versions, model/configuration/prompt hashes, compiler options, sampler mode, selector precision, and tie conventions. Use the actual promoted bundle, not a rebuilt approximation to it. Preserve its rollback bundle and launcher.

The initial proposal contract is the **actual promoted mode's** proven BF16 hidden-projection selector, arithmetic, and tie rule. At the inspected pre-promotion revision, the established native selector uses lower-candidate-index ties and compilation disables contraction; the recovered lattice uses explicit FMA and fixed forest selection breaks ties by token ID. Verify these conventions again in the promoted mode rather than assuming its defaults. Do not change all three while evaluating topology. Either construct the adaptive lattice with baseline-compatible arithmetic/ties, or explicitly retain the baseline primary proposal and measure alternate scoring differences separately. A lattice mode with different arithmetic is an ablation, not a silent replacement.

Target attention needs its own declared contract. Packed linear verification and one-token serial evaluation already diverge in some near-tie cases; the forest query-per-wave route enforces sibling independence but is not byte-identical to every packed result. Maintain three named references: deployed linear route, isolated serial node evaluation, and forest evaluation. On common prefixes, record earliest layer/output-logit discrepancy and argmax margin. Do not silently relax exact greedy comparison gates. Any proposed numerical contract change must be explicit, supported by node/state evidence, and separately qualified before production promotion.

Files: `arch/common/rad_block_dflash2.h`, `arch/qwen35_fp8/qwen35_fp8.cpp`, promoted `libr4d/r4d_dflash_block_select.hip` and `libr4d/third_party/megacapybara/selector_walk_body.hpp`, ordinary-linear `libr4d/r4d_dflash_select_bf16.hip`, `experiments/megacapybara/ptx-port/selector_pairs_body.hpp`, and `libr4d/r4d_attn_decode_h256_gqa6.hip`. The baseline promotion owns those changes; this plan starts from its resulting manifest.

## Milestone 1: obtain the missing conditional evidence

The existing rank trace describes **head-rerank order before conditional edge scoring**. It is insufficient to identify the conditional selector's runner-up. Add an opt-in, bounded diagnostic output at the point where the native selector has computed `ssc[c]` and knows its actual predecessor. Trace the actual forward computation; do not recompute scores in Python under different rounding.

For each traced position record:

- Request/sequence identity, generation, round, absolute committed offset, context length, and numerical-contract version.
- Candidate IDs in retained order; head-rerank position; actual conditional score for each retained candidate; unary and edge terms; predecessor token; native selected ID; tie result. Derive conditional ranks and margins from this exact score vector.
- Target selected token and, for numerical investigations, its top-logit margin at the same prefix.
- Whether the position was reached, accepted, the first rejected position, or unreachable after an earlier rejection. Unreachable target rows are not valid continuation labels.
- Accepted-prefix length, full-accept indicator, EOS/cap/fallback reason, and the chain/tree topology actually used.

Capture reached accepted positions as well as first rejections. A tweak that fixes failures but destroys accepted streaks can reduce throughput. Use complete traces on a bounded diagnostic corpus initially; if subsampling is needed, sample deterministically independent of the label and record the inclusion probability. Preserve request boundaries for analysis rather than treating correlated positions as independent trials.

Concrete changes:

1. Add optional trace buffers/operands to the promoted mc-block selector in `libr4d/r4d_dflash_block_select.hip`, its shared `libr4d/third_party/megacapybara/selector_walk_body.hpp`, and its declaration in `arch/common/rad_block_dflash2.h`. Trace `libr4d/r4d_dflash_select_bf16.hip` separately only when evaluating the ordinary linear mode; it is not the pinned mc-block selector. Do not add host copies or synchronization when tracing is disabled.
2. Extend existing capture/readback ownership in `core/engine_draft.cpp` and matching/labeling in `core/engine.cpp`; retain generation/round checks that prevent stale matches.
3. Extend `experiments/megacapybara/sustained/rejection_by_request.py` or add a neighboring conditional-trace analyzer with a versioned record schema. Emit accepted survival curves, conditional target-rank distributions by depth, head-versus-conditional disagreements, and coverage counts.
4. Test exact diagnostic score capture against native selection, ties, absent targets, stale records, and unreachable rows. Confirm debug-disabled outputs and diagnostic outputs match baseline greedy tokens on the fixed cases. Diagnostic TPS is excluded.

**Milestone exit:** accepted and rejected labels join unambiguously to their native score vectors, with no missing matched records in the bounded audit and no change in generated tokens. This is the smallest useful next implementation slice.

## Milestone 2: construct a common-prefix replay oracle

Create a compiled diagnostic runner that restores the same committed model/drafter/sampler state and anchor before evaluating each candidate action. Reuse existing checkpoint machinery where sufficient; explicitly include KV, GDN anchor and factors, convolution history, hidden taps, drafter history, and sampler identity. A token prefix alone is not a snapshot of these states. Snapshot copying and oracle serial evaluation occur only in diagnostics.

At each sampled round evaluate:

1. The original seven-draft chain.
2. The existing six-primary-plus-leaf control.
3. A small library of early forks with continuation, with total rows still eight.
4. The recovered mass-priority eight-row topology.
5. Later, the adaptive cost-aware proposal.

For every branch, evaluate its node against serial target execution from the actual parent state. Do not substitute target logits from the rejected continuation of the linear batch. Use the existing full-state tree reference to cross-check compact anchor/replay reconstruction. Verify final selected state by continuing several rounds from both the committed tree and the equivalent serial selected path.

Save per-action topology, token IDs, parent/depth/ancestry, target decisions, realized committed yield, selected state checks, and eligibility. Pair action outcomes within the same snapshot. Separately measure uninstrumented action cost at representative context lengths; do not treat oracle timing as serving latency. This produces counterfactual **local** yield labels, not a claim about whole-request speed or final answers.

Concrete locations: add a runner under `experiments/megacapybara/sustained/`; reuse metadata/verification in `core/sched/forest.h`, reference probes under `experiments/megacapybara/mcproto/`, and selected-state kernels under `libr4d/`. Pin reference/source hashes in receipts.

**Milestone exit:** the oracle predicts known linear and leaf-control commits, detects intentionally poisoned sibling state, and distinguishes numerical differences from topology differences. Reject candidate topologies whose optimistic paired yield cannot repay measured cost before integrating them into serving.

## First experiment slice: improve the hard cases without taxing the easy ones

The first performance question is whether adaptive branching can improve the low-yield cases, not whether it can add branches to quorum. In the proven BF16 block five-repeat baseline, greedy `reason-inference` reaches **132.259 tok/s**, **4.223 tokens/round**, and **31.944 ms/round**; greedy `code-dag` reaches **133.977 tok/s**, **4.276 tokens/round**, and **31.930 ms/round**. At those round costs, 150 requires approximately **4.79 tokens/round**: about **0.57** additional committed token per inference round and **0.51** per DAG round. Those are zero-extra-cost targets, not predictions; any policy/branch overhead raises the required yield. Sampled inference is **125.656 tok/s** and is a later target because sampled forest still requires the joint-law gates in milestone six. Evidence: [baseline per-prompt rates, yield, and costs](../experiments/megacapybara/results/20261031-successful-serving-study-v1/receipt.json).

The worst **individual** full baseline sample is `reason-schedule-sampled-2` at
**114.263 tok/s**, **3.677 committed tokens/round**, and **32.192 ms/round**.
At unchanged cost, 150 requires about **1.15 additional committed tokens/round**.
The migrated native sample reproduced **114.232 tok/s**. This is distinct from the
worst five-repeat prompt median and is a named sampled hard case, not evidence that
the greedy-only first forest milestone fixes it. Sources: the matching sample JSONs
under the baseline and native measurement directories linked below.

Difficulty also changes within a request. In the same completed BF16 block baseline, median client-arrival rates across five greedy repeats include these slow, burst-aligned windows of approximately 512 tokens:

| Prompt | Output-token boundaries | Median window tok/s |
|---|---:|---:|
| code-log | 514–1028 | 103.41 |
| reason-schedule | 1541–2051 | 106.53 |
| code-dag | 1536–2050 | 106.68 |
| reason-inference | 2561–3077 | 116.04 |

These exclude the first window containing prefill and the final tail; they are client intervals, not direct per-round device measurements. Boundaries match across the five deterministic greedy repeats. They show why policy decisions must be **per round**, not a “hard prompt” label: even a reasonably fast request can contain poor-survival stretches. Use these windows to request aligned diagnostic state/score captures, then determine whether yield or round time caused the slowdown; interval TPS alone does not identify the cause. Raw evidence is the `intervals` array in each prompt's `greedy-0.json` through `greedy-4.json` under [baseline measurements](../experiments/megacapybara/results/20261031-bf16-block-sustained-v2/measurements).

The native promotion is preserving the successful route so far: its first 4K greedy quorum measurement is **160.923 tok/s**. The migration receipt now contains **60 matching completed samples, zero failures, and zero pending**. This is a completed same-algorithm migration check, not a distribution proof for a different sampler. Evidence: [quorum measurement](../experiments/megacapybara/results/20261031-native-main-sustained-v1/measurements/reason-quorum-greedy-0.json), [migration receipt](../experiments/megacapybara/results/20261031-native-main-sustained-v1/migration-parity.json). The deployment profile and 8K release screen are tracked separately in the promotion report.

Implement this bounded experiment after the conditional trace and replay oracle:

1. **Define hard contexts using information available before verification.** On separate calibration tasks, estimate early-prefix survival from actual conditional score margins, conditional/head-rerank disagreement, conditional mass concentration among the first few alternatives, and depth. Context length supplies cost information. Past committed-round acceptance may be a causal feature, but must be recorded explicitly and must not leak the current target result. Low margin alone is insufficient: diffuse uncertainty across many tokens can make every eight-row tree poor. Promising cases combine low primary survival with a small number of plausible alternatives and useful descendant survival. Apply existing request eligibility gates first.
2. **Replay a fixed, small action set at identical prefixes.** Include the full seven-draft chain and two illustrative early-fork templates: parent array `[-1,0,1,2,3,4,0,6]` gives a five-draft primary branch and a two-draft alternate from the anchor; `[-1,0,1,2,3,1,5,6]` shares the first draft, then gives each alternative three further drafts. Both use eight rows including the anchor. Assign alternatives from the actual conditional ranking, and separately evaluate head-ranked admission as an explicit ablation. Do not assume head rank one is conditional rank one. Construct each continuation conditional on its own predecessor and verify it through the target oracle. These templates are hypotheses, not predetermined winners.
3. **Charge displaced depth explicitly.** The first template replaces linear depths six and seven with an early alternate and its continuation; the second can commit at most five tokens on either fully accepted branch instead of the linear chain's eight. They win only if early rescue outweighs lost long accepted streaks plus full round overhead. For every snapshot report rescued committed tokens, tokens lost by shortening a successful trunk, net yield, and cost. Count improvements and regressions on easy contexts too, not only the failures selected for investigation.
4. **Gate decisions with held-out confidence.** Fit survival/cost estimates and choose thresholds on separate tasks split by complete prompt. On validation tasks, require a positive lower confidence bound for paired net value `DeltaYield - rL * DeltaTime`, with runtime variability charged; cluster/resample by task rather than treating adjacent rounds as independent evidence. Report coverage and abstentions. Unsupported or poorly represented feature regions choose the full chain. If bounds are too wide, collect more separate-task evidence rather than lowering the gate.
5. **Run the frozen policy on the hard-case diagnostics and easy-case controls.** DAG and inference are priority diagnostic evaluations; quorum checks that high-survival contexts retain the fast chain. The six acceptance prompts remain excluded from fitting, calibration, threshold selection, and policy-template winner selection. Diagnostic observations can expose bugs and falsify the design; they must not be used to repeatedly tune a policy against the final acceptance suite. If that happens, designate a new untouched acceptance set rather than calling the old one held out.
6. **Judge the lower-performing contexts as well as the aggregate.** Report the fraction of low-yield rounds, committed-prefix survival by depth, each task's full-run throughput, branch frequency/placement, and runtime tails. A higher overall average that leaves the hard tasks unchanged or damages quorum is not the desired result. Require matched end-to-end improvement beyond noise on the hard-case validation tasks before broadening the action set or moving to sixteen rows. The 150 category gates remain the final acceptance criterion.

This slice tests the hypothesis that forest breadth is valuable where the target often rejects early but a small set of alternate continuations covers the uncertainty. It also provides an early exit: if even the common-prefix oracle cannot deliver the required additional yield at plausible cost, preserve the proven chain and investigate selector calibration rather than spending more time accelerating this tree family.

## Milestone 3: learn a small policy on held-out evidence

Use a separate calibration corpus containing coding and reasoning; keep the six acceptance prompts out of policy fitting and threshold selection. Split by complete prompt/task, not token or round. Reserve a validation split and freeze the policy before the final six-prompt runs. Five repeats of one greedy prompt estimate runtime variability, not five independent acceptance examples.

Start with a small interpretable table or calibrated model over depth, conditional margins, head/conditional disagreement, estimated prefix survival, context length, and action cost. No prompt IDs, desired benchmark answer, future target logits, or user identity may drive decisions. Retain raw conditional logits as the proposal law; calibrated agreement probabilities are for tree admission, not a covert change to target sampling.

The first candidate action set should be deliberately small: full chain; one early fork with useful continuation; the old leaf control; recovered mass-priority tree. Precompute/enumerate legal templates for eight rows, then assign candidate tokens conditional on each parent's token. A broader best-first search is justified only if this small set leaves demonstrable yield on the table. Admit descendants only with their ancestors. Penalize fork reconstruction and route transitions using measured costs. Prefer chain when estimates are uncertain or tied.

**Milestone exit:** policy calibration and paired oracle results support a positive improvement after charging all decision costs, without sacrificing high-survival cases such as the successful quorum path. Report chain fraction and branch depths; no minimum branching percentage is a goal.

## Milestone 4: replace the fixed topology with an explicit proposal packet

Extend the private proposal contract in `core/sched/forest_proposal.h` and implementation in `.hip`. The packet should carry:

```text
schema_version, sequence/generation, prefix/output coordinates
kind = LINEAR | TREE | FALLBACK
active_count (including anchor), budget = 8
token[8], parent[8], depth[8], ancestry[8]
primary_path[8], primary_count
policy_id, decision_reason, predicted_yield/cost (diagnostic optional)
status
```

Keep physical KV slots owned by the scheduler/KV allocator; bind them when constructing the verification batch rather than deriving them from logical depth. Use logical depth for RoPE and ancestor masks for attention. The first serving version uses eight active rows for ordinary full-budget rounds; shorter caps fall back or explicitly mask inactive rows. Never let padded rows become children or stale state.

Parents must precede children; sibling token IDs must be unique, although the same token may occur under different parents. Reorder selected topologies into a deterministic parent-before-child physical order. Explicit `primary_path` matters: current mixed-request fallback scans a contiguous leading chain, which need not represent the desired primary path after mass-priority admission. Update fallback to extract a validated chain or retain a separately owned baseline proposal. Never linearize siblings.

Integration points:

- `Engine::issue_forest_proposal` / `finish_block_drafter` in `core/engine_draft.cpp`: publish LINEAR through the established draft path; publish TREE with an owned packet; cache buffer handles at setup.
- `Scheduler::set_tree_draft` and planning/commit in `core/sched/scheduler.cpp`: validate identity, count, ancestry, cap, path, and in-flight ownership; preserve existing stale-publication rejection.
- `core/sched/forest.h`: reuse/extend `ForestLayout`, `ForestSelection`, and `forest_verify_greedy`; add explicit packet validation rather than parallel ad-hoc rules.
- `core/sched/advance.h` / implementation: maintain device decisions and compact accepted-token/selected-leaf output; preserve failure sentinels and transactional publication.
- `arch/common/rad_block_gdn_fp8.h`, `arch/common/rad_block_attn_gated_fp8.h`, `arch/qwen35_fp8/qwen35_fp8.cpp`: select the existing linear route for LINEAR, ancestor-aware route for TREE, and selected-state commit only when required.

Add experimental configuration for tree policy and policy artifact/version in `core/config.cpp` and the actual `Config` declaration, keeping `--dflash-mode` and `--dflash-tree-nodes` intact. Use configuration, not an undocumented environment-only serving policy. Keep linear production defaults. Bump engine/plugin ABI together if public `RadBatch`/builder/operator contracts change; a private packet alone does not justify falsely claiming ABI compatibility or incompatibility.

**Milestone exit:** all-chain policy reproduces baseline tokens; variable valid topologies pass node/state gates; unsupported features and mixed batches preserve a valid linear continuation with an explicit reason counter. No speed claim yet if all-chain still uses conservative scheduling.

## Milestone 5: preserve the fast chain route and branch ownership

The current blanket `cfg_.dflash_mode == "forest"` disables issue-ahead. Replacing it with a simple per-batch boolean is unsafe: the next proposal type and selected state may not yet be known. Introduce an explicit transition protocol and double-buffer proposal/decision storage before enabling overlap.

Required transitions are LINEAR→LINEAR, LINEAR→TREE, TREE→LINEAR, TREE→TREE. A buffer remains owned until both verification/commit and any consumer using its factors or metadata have completed. The device-selected path must be committed before scratch reuse, next drafter context construction, or next target reads. The host must not publish a new topology against stale prefix/output coordinates. Cancellation and request replacement invalidate generation, not merely a pointer.

First prove all four transitions with issue-ahead disabled. Then restore the existing linear issue-ahead path only when ownership and next-action readiness permit it; keep tree transitions serialized until equivalent device ordering exists. Measure the transition penalty as part of the policy cost. A phase that chooses chain frequently but still pays forest-only synchronization on every round has not met the design objective.

Retain proposal probabilities and topology on device. Capture fixed-budget chain/tree graphs with stable buffer addresses where the runtime permits it; graph parameters include active count and validated metadata. Return only compact committed-token/leaf/status information required by host scheduling. Maintain a slow reference path for diagnostics. Remove duplicate selector/lattice work only after establishing which quantities the policy genuinely needs. A cheap early chain decision that avoids lattice materialization is a **candidate optimization**, not permission to skip required conditional evidence.

**Candidate: score alternatives only after a cheap admission decision.** The promoted
`selector_walk_body.hpp` already computes 16 conditional scores at every primary-chain
position. A small policy could consume those exact scores and retain the complete baseline
chain without constructing all predecessor/candidate pairs. Only an admitted fork would score
its alternate descendants, using the existing per-position candidate/unary/hidden-projection
planes and each alternate's actual predecessor. This exploits the current selector structure;
it is not a measured speedup. Preserve its arithmetic, candidate order and tie rule, charge any
extra reductions/metadata and discarded primary work, and compare disabled versus chain-only
policy overhead. Greedy margins are not calibrated target probabilities. Sampled admission
must additionally satisfy milestone six's joint-law constraints. Keep the full lattice as an
oracle/control until lazy construction is validated against it at identical prefixes.

Sources: `core/engine.cpp` issue/collect path, `core/engine_draft.cpp` proposal and commit ordering, `core/engine_priv.h` / related engine state declarations, `libr4d/r4d_forest_state.h`, `libr4d/r4d_forest_pack.hip`, native GDN anchor/replay implementation.

**Milestone exit:** chain-only adaptive overhead is measured against the fast baseline; lifecycle and transition tests pass; combined policy improves total committed tokens/full time beyond repeated measurement noise on held-out requests. Otherwise return to policy/cost selection rather than widening the tree.

## Milestone 6: sampled adaptive forest is a separate correctness milestone

Initial adaptive serving remains greedy with explicit linear fallback for sampled requests. Extend it only after the greedy path earns its cost.

For sampled children, use the actual conditional proposal distribution Q after the defined transforms, sampling siblings without replacement. Preserve each parent's original and remaining Q needed by RRS; do not substitute calibration probabilities or head-rerank order. Compute target P after the same temperature/top-k/top-p and supported target constraints as baseline. Verify proposal construction and recursive rejection sampling jointly, including rejection residuals, bonus tokens, EOS, and policy-selected topology.

Policy topology selection must not inspect future target outcomes. If topology selection depends on realized proposal draws, its conditioning must be included in the joint law; do not assume an independently validated RRS component makes an adaptive wrapper unbiased. Prefer a deterministic pre-draw budget/admission policy initially, while defining descendant conditional distributions correctly after ancestor tokens are drawn.

Use explicit RNG ownership: distinguish proposal draws, acceptance draws, and residual/bonus draws. Stable logical path/generation identifiers prevent physical node reorder or graph scratch reuse from silently changing ownership. Rejected siblings must not advance the committed sampler history; stateless keyed draws are a candidate implementation, subject to the engine's existing RNG contract. Fixed-seed identity with another speculative algorithm is not the distributional correctness criterion.

Concrete interfaces: `core/sample/sampler.h/.cpp`, `core/sched/advance.h` and implementation, the new proposal packet, and recovered verifier references in `experiments/megacapybara/mcproto/rrs-verifier.md` / `ptx-port/forest_support.hip`. Add exhaustive small-vocabulary completed-sequence tests for multiple depths and adaptive policies, then statistical completed-answer tests through the actual compiled engine. Test target/proposal support mismatch, repeated candidate handling, zero residual edge cases, and variable child counts.

**Milestone exit:** end-to-end sampled law tests pass before sampled performance results are labeled forest results. Unsupported features continue through the established linear path.

## Gates, delivery, and stop criteria

Each milestone is a reviewable commit with source/build hashes, test receipts, and an explicit pending list. Useful tests belong primarily in `tests/forest_test.cpp`, `tests/sched_test.cpp`, `tests/advance_test.cpp`, architecture/runtime tests, and the existing native ABI probes. Required coverage includes every rejection depth; alternate paths with descendants; FP8 KV; convolution/GDN factors and hidden taps; EOS/caps/string stops; grammar/tools fallback; cancellation; checkpoint restore; warm continuation; mixed admission; and all issue-ahead transitions. Re-run exact relevant checks after changes rather than repeating unrelated suites without a reason.

Once correctness and held-out economics pass, benchmark the frozen policy and baseline using the compiled runner, the six ~2K prompts, medium thinking, greedy and temperature 1/top-k 20/top-p .95, five repetitions, and 4K caps. Charge all speculative work, report 512-token interval rates, prefill/TTFT, total latency, yield, round time, acceptance, fallback decisions, failures, and GPU memory. Separate profiles from uninstrumented measurements and short natural stops from sustained results. Require the specified category medians, then the ten-minute sequential soak, completed-answer checks, and 8K regression screen. Preserve 6 GiB GPU headroom and the critic reservation; validate co-residency rather than inferring it from a configuration flag.

Stop or redirect when:

- The common-prefix oracle's optimistic yield cannot repay the measured policy/branch cost: do not optimize that topology further.
- Calibration improvements disappear on held-out tasks: retain chain and gather broader evidence, not prompt-specific rules.
- Frequent chain choices remain slower because of unavoidable policy/synchronization overhead: simplify policy execution before adding nodes.
- A numerical or state discrepancy cannot be explained at the first common-prefix divergence: freeze performance promotion and resolve the contract/bug.
- Eight-row adaptive forests fail to beat the proven path: retain useful correctness and pack improvements; do not infer sixteen rows will fix it. Sixteen rows require a new measured cost/yield case and allocation/register/attention/dispatch validation.

Deliver an isolated reproducible bundle, versioned policy/configuration, benchmark receipts, and rollback instructions. Production activation remains separate from experiment construction. The first concrete changes are conditional score tracing and its accepted-position labels, followed by the common-prefix oracle; dynamic topology comes only after those measurements identify a defensible action set.

## Follow-up from the nine-row schedule loop

Keep the sampled scheduling prompt and seed 44 as the focused case. Do not broaden
performance testing or activate production while this case remains slower.

The native-primary/no-rescue control still changed its continuation at output 31.
The paired round trace found matching acceptance groups, proposal draw bases and
coupling bindings through output 23. Tensor snapshots then located differences
before the first tree's state commit, in selected target taps. The identity-path
commit preserved those taps exactly. Localize target attention arithmetic using
`tests/gpu/forest_attention_replay.py` and the captured serving input before treating
this as either harmless rounding or state corruption. All 64-token traces are
numerical diagnostics, not throughput qualification.

After that numerical gate, reduce policy-estimation variance. The reviewed formula
for a fixed seven-token primary proposal is:

- Compute all native block acceptance probabilities rho[1..7], with rho[0]=1.
- The probability of stopping at depth d is rho[d] times the product of
  (1-rho[j]) for every j>d through seven.
- Form the verifier's terminal residual R[d] and proposal Q'[d] with the primary
  child removed. The expected extra committed token count is the stop probability
  times sum(min(R[d][v],Q'[d][v])) over non-EOS v.
- Return zero if a primary prefix token is EOS, the cap leaves no room for a bonus,
  or Q' has no mass. Use the verifier's exact numerical/fallback conventions.
- Return all five fork estimates from each probe and average only committed
  observations for future routing. Subtract the measured episode overhead; do not
  multiply by a second empirical reach estimate.

This integrates the acceptance and alternate draws instead of learning mostly from
zero realized rescues. It needs no extra target rows and no alternate-leaf logits
for the expected token-count estimate. It is mathematically reviewed, not yet
implemented or measured.


## Superseding priority after AMD shadow measurements

Pause numerical localization and broad suites. Keep the schedule case fixed.
The shadow diagnostic found all five fixed-depth eight-row topologies lose yield
before overhead; perfect per-round selection gains only 0.280884 tokens/round.
The nine-wave-only change did not improve serving and was reverted.

Next design: preserve the native eight-row primary computation, add a specialized
alternate rather than route the whole chain through general-tree kernels. Retain
seven primary proposals. Prototype packed primary attention plus an isolated
alternate, and contiguous primary GDN plus parent replay at the fork. Preserve
ancestor visibility and selected-state commit. Check one focused state/attention
case after the relevant kernel change, then measure the same schedule workload.
Keep only a measured full-episode improvement; expand workloads after a win.
Admission must use cheaply available proposal features or past committed feedback;
current-target oracle information is diagnostic only. Deferred rescue would make
that information available but adds a weight pass and is unlikely to pay for just
one rescued token. No server activation is requested.
