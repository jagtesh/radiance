# DeepInfer-inspired Radiance follow-up measurements

GPU cache promotion: the latest compatible draft snapshot per conversation is now GPU-resident and enabled without flags. See [promotion validation](../experiments/deepinfer/results/gpu-promotion/README.md). Earlier benchmark sections describe the historical experimental build.
The strongest completed result is **aligned DFlash2 draft-cache snapshots**: repeated-prefix
requests reach their first token about 625 ms sooner while preserving baseline decoding speed
and exact output tokens. Moving context projection into the target forward is implemented and
tested, but the completed long-context comparisons show essentially neutral performance.

This document reports 39 completed follow-up cases: the main suite, growing-prefix/eviction and
moving-checkpoint tests, natural-EOS chat, corrected serving profiles and a verification-shape
sweep. Three native component repeats are also complete. The generated report lists individual
completion states. Results below are observations for this model and machine, not predictions
for other models or GPUs.

## Operating point and evidence

All serving comparisons use **one hosted sequence, TP1 and an 11 GiB GPU reserve**
(`--max-num-seqs 1`, concurrency 1, `--gpu-headroom-mib 11264`). The GPU is one 32 GiB AMD
RDNA4 `gfx1201` card. The target is the local Swift/Qwen hybrid MXFP4 container with FP8 KV
and DFlash2's trained eight-row proposal block. ComfyUI was stopped for these dedicated
measurements. A separate active-diffusion comparison below uses the same C1/context/reserve settings.

The startup allocation reports one full-length session at the configured 114,656-token context
limit and 114,624 full-attention KV token slots. This establishes the measured C1 allocation;
it does not justify eight concurrent sessions at useful context lengths. Follow-up runs peak
near 20.635 GiB of sampled card VRAM while keeping the requested reserve.

The main baseline/experimental comparisons use ABBA order with two separate server runs per
variant. Each prefix run has five requests: one cold request and four warm cache hits. The
steady decode runs have two requests per run, 8K or 32K prompts, and 512-token outputs.
Temperature is zero and these synthetic tests ignore EOS to fix generation length. They
therefore complement, rather than replace, natural-EOS chat tests.

The completed main runs use binary SHA256
`c24e32bc70060faaee319d823a28ae784a334f7a63d062db6b1aeeba9dcd2207`.
The later moving-checkpoint pair uses guarded binary SHA256
`7a2690244ef2c00f920657b94fe79be9ffd0151ca9d1143887d9eefeaa80446e`.
Each baseline/experimental comparison stays within its own binary cohort.
Each invocation and raw input file hash is retained in
[measurements.json](../experiments/deepinfer/results/followup/measurements.json), alongside
request timings, matched prompt/token evidence, snapshot logs and board telemetry. The
[generated readout](../experiments/deepinfer/results/followup/README.md) is regenerated with:

```bash
python3 experiments/deepinfer/followup_report.py
```

Means below give equal weight to the two run-level observations. Two observations per variant
remain exploratory; small differences do not establish a speedup. Board power, temperature and
reported clocks are observed, not held fixed by this experiment.

## Exact draft snapshots: a useful cache improvement

This prototype snapshots the draft KV window at a compatible target checkpoint, restores it
on an exact matching prefix hit, and preserves DFlash2's ready-to-use context. It retains one
most-recent snapshot in pinned host memory. This is distinct from the earlier no-refill
ablation, which reused more target cache without restoring a valid DFlash2 window.

| Repeated 8K prompt, 128-token output | Baseline | Exact snapshot |
|---|---:|---:|
| Warm cached target tokens | 6,144 | 8,192 |
| Warm prompt tokens recomputed | 2,062 | 14 |
| Warm TTFT, mean of run medians | 679.15 ms | 54.19 ms |
| Warm generation time, mean of run medians | 1,711.12 ms | 1,715.39 ms |
| Warm request latency, mean of run medians | 2.388 s | 1.768 s |
| Complete-case output throughput, including cold request | 46.64 tok/s | 56.86 tok/s |

Warm request latency falls approximately 26%; full-case throughput increases 21.77% and 22.07%
in the two paired repeats. Generation-only throughput changes by approximately −0.24%, which
is neutral at this sample size. The improvement comes from avoiding target prefill replay,
not faster token decoding.

Execution proof is stronger than merely enabling a flag: each snapshot repeat records four
restores for its four warm requests **after the benchmark's last prefix-cache reset**. Snapshot
captures occur at positions 2,048, 4,096, 6,144 and 8,192; each retained capture holds exactly
20 MiB of pinned host data. The rolling draft KV allocation itself is about 20.16 MiB. Cold
requests pay capture work, and the full-case throughput above includes their cost.

All **10/10 paired requests have identical token arrays and output hashes**, including the
cold request and eight total warm hits. Draft proposal and accepted-token counts also match.
These checks establish correctness for the tested deterministic requests; they do not prove
correctness for all cache lifecycles, sampling settings or workloads.

The production follow-up is a bounded multi-prefix snapshot cache with explicit invalidation,
checkpoint/window identity and measured hit rate. The current one-entry prototype is useful
evidence, not a production cache policy.

Four additional ABBA runs append a fixed user-text suffix on successive requests. Warm TTFT
falls from 695.40 to 66.30 ms, warm request latency from 1.387 to 0.759 s, and complete-case
throughput rises from 62.85 to 83.35 tok/s (about 32.62%). Generation-only throughput remains
neutral; all 10 paired token arrays match, and all eight warm requests restore their snapshots.
This validates a growing suffix at a **stable 8,192-token checkpoint**. Every logged restore is
still at 8,192, with no later capture, so this workload does not establish moving-checkpoint or
ring-origin correctness. It also does not append generated assistant history.

An additional alternating-prefix test forces only one recurrent-checkpoint slot. All four
requests are cold in both configurations: the snapshot run captures 16 times, restores zero
times, and produces identical token arrays on all four paired requests. Throughput is
33.10 versus 32.93 tok/s. This exercises safe miss/eviction fallback with no measured hit benefit;
it does not establish a useful multi-prefix retention policy.

The moving-checkpoint pair appends a locally tokenized 2,245-token code suffix per request.
It records restores at **8,192 → 10,240 → 12,288**, plus new captures at 10,240, 12,288, 14,336
and 14,912. All four paired token arrays match. Each restore copies only one intersecting page;
this validates a moving checkpoint with a partial window intersection, not a complete 128-page
window restored at multiple different origins.

This last case is intentionally a **benefit boundary**: both paths reuse 30,720 cached target
tokens in total and compute 15,568 prompt tokens. The new uncached tails contain 2,258, 2,454
and 2,650 tokens, already exceeding the 2,048-token draft window. Baseline prefill therefore
rebuilds all draft context naturally; snapshots save no target replay. Throughput is neutral at
50.05 versus 50.10 tok/s, and warm TTFT is 844.96 versus 847.64 ms. Snapshot restoration helps
the tested short-tail requests where valid deeper target reuse would otherwise leave a draft
context hole; it is not a universal long-context acceleration.

## Target-integrated context: implemented, currently neutral

`RADIANCE_EXP_DFLASH_CONTEXT_IN_TARGET=1` moves context projection and KV stores into the target
forward, after the target head. It removes a standalone context batch and barrier pair. It does
not remove context computation, make proposals device-resident throughout scheduling, or
implement next-step block look-ahead.

| Prompt length; 512-token output | Baseline total tok/s | Inline total tok/s | Generation-only change |
|---|---:|---:|---:|
| 8K | 79.552 | 79.531 | −0.002% |
| 32K | 34.470 | 34.502 | +0.144% |

The total throughput changes are −0.027% at 8K and +0.094% at 32K. They are practically neutral.
All eight matched requests across these comparisons have identical token arrays. Moving this
execution boundary is a concrete implementation experiment and a prerequisite candidate for
further device-state integration, but it has not established a serving performance benefit.

Four ABBA runs using rendered Qwen chat prompts agree with that result: baseline/inline
throughput is 145.42/145.14 tok/s, and all six paired token arrays match. The function-writing
and small JSON tasks terminate at EOS; all four review responses reach the 512-token cap.
All four generated Python snippets parse as Python ASTs and all four JSON responses parse.
These are parse-only checks: generated code was not executed, and task correctness is not
established. The capped review task is not a completed natural-length answer benchmark.

Full block look-ahead remains unimplemented. There is also no unfenced CPU/GPU timeline proving
that host commit, metadata staging or proposal readback creates a material idle gap. The earlier
fenced stage diagnostics must not be interpreted as the speedup available from pipelining.

The later native `rocprofv3` timeline attempt failed during model upload with
`HSA_STATUS_ERROR_MEMORY_FAULT`, before the server accepted any inference request. Its
[analysis](../experiments/deepinfer/results/followup-timeline/native-aql-code8k-timeline/timeline-analysis.json)
explicitly reports `valid_native_dispatch_trace=false`: one startup copy dispatch, zero sampler
markers and no inference window. Zero sampler issue/dispatch counts are therefore not execution
proof, and the trace cannot establish GPU idle fractions or a pipeline opportunity. The
[startup failure](../experiments/deepinfer/results/followup-timeline/native-aql-code8k-timeline/failure.json)
and raw trace/log files are retained. Both original services were restored, as recorded in the
[post-attempt metadata](../experiments/deepinfer/results/followup-timeline/host-after.json).
The cause of the instrumented startup failure has not been established; the successful
unprofiled moving-checkpoint results remain separate evidence.

## No-refill ablation and sampler components

The separate 16-token no-refill test confirms the TTFT versus decode tradeoff. Warm TTFT falls
from 688.62 to 51.35 ms and warm request latency from 0.923 to 0.447 s, while generation time
increases from 236 to 398 ms. Complete-case throughput increases about 42% for this very short
output. This has only one run per variant, and four warm outputs differ between configurations.
It is an ablation, not equivalent to the exact snapshot implementation or a general recommendation.

These short outputs cannot rebuild a 2,048-token DFlash2 window. Proposals reported in no-refill
warm requests come from the existing prompt-lookup fallback, so their presence does not prove
DFlash2 remained active. The snapshot experiment avoids this tradeoff by restoring valid context.

Three native AQL sampler repeats measure the full synthetic sampling chain with reset copying
included. Mean split/fused chain costs are 337.54/320.09 µs at `M=1` and 335.52/272.16 µs at
`M=8`; median paired latency reductions are approximately 5.37% and 18.80%, respectively.
Candidate/token parity passes in the component records. **`M=8` means eight logits rows in one
speculative block, not eight hosted streams.**

These percentages apply to the sampler component, not complete Qwen inference. Corrected
serving profiles now include sampler events and stage counters:

| Diagnostic workload | Sampler share of summed recorded-operation time | Executed sampling stages |
|---|---:|---|
| Greedy | 0.081% | argmax |
| Sampled | 0.520% | temperature, top-k, top-p, pick |
| Grammar, split | 1.392% | temperature, mask, top-k, top-p, pick |
| Grammar, fused | 1.376% | fused temperature/mask, top-k, top-p, pick |

The grammar runs validate their JSON schemas on both requests in each configuration. Both
requests reach the forced token limit and can include trailing whitespace; these are constrained
sampler diagnostics, not natural-EOS latency comparisons. The fused kernel is confirmed to run
85 times in its grammar diagnostic, while the split path runs separate temperature/mask stages
85 times each. Top-k accounts for most of the grammar sampler time.

These shares describe the **per-op profiling execution path**, including warmup. Profiling
changes scheduling; they are not unfenced serving critical-path fractions or model-speedup
upper bounds. They nevertheless prevent claiming that a 19% sampler-component improvement
means 19% faster model inference. Earlier profiles that omitted sampler events are retained as
superseded and excluded. Only the last cumulative per-op table is counted; repeated periodic
dumps are never added together.

## Verification cost and remaining validation

### C1 verification-cost curve

The follow-up sweep uses two 256-token input workloads, code and prose, with 1,024 output tokens
each. Every proposal-enabled case generates the trained eight-row draft block and varies only
the verified prefix. The separate no-drafter control genuinely disables the drafter.

| Verified draft tokens | Generation-only tok/s, pooled | Code tok/s | Prose tok/s | Mean charged decode iteration |
|---|---:|---:|---:|---:|
| Drafter disabled | 37.71 | 37.74 | 37.69 | 26.51 ms |
| 0, drafter still runs | 32.21 | 32.22 | 32.20 | 31.03 ms |
| 1 | 62.37 | 61.25 | 63.53 | 31.43 ms |
| 2 | 89.92 | 86.19 | 93.98 | 31.76 ms |
| 3 | 115.76 | 108.06 | 124.64 | 32.05 ms |
| 4 | 136.94 | 123.82 | 153.16 | 32.38 ms |
| 5 | 155.90 | 136.31 | 182.07 | 32.61 ms |
| 6 | 167.18 | 139.24 | 209.15 | 32.95 ms |
| 7 | 186.09 | 151.81 | 240.38 | 33.18 ms |

Pooled generation throughput is total post-first-token output divided by summed generation
time. It is not the arithmetic mean of the two workload rates. Charged iteration time comes
from scheduler decode counters and includes target, drafter and driver work, including any
ahead/tail work. It does not isolate the target kernel.

Keeping a drafter that verifies zero proposals adds about 4.52 ms per charged iteration and
reduces generation throughput roughly 14.6% relative to genuinely disabling it. This difference
also includes changed weight/tap residency and the ordinary target look-ahead path available
without a block drafter; it is not a clean measurement of one query kernel's cost. The two
zero-proposal controls produce identical outputs.

Within the retained-drafter sweep, iteration cost rises only about 6.9% from depth zero to seven,
while output tokens per charged iteration rise from 1.00 to 6.18. This is consistent with
amortizing substantial fixed weight-reading/launch work across additional rows on RDNA4. The
experiment does not identify the exact hardware tile or prove bandwidth saturation.

Full seven-token verification wins on both tested workloads. These data therefore establish
no benefit for an adaptive depth controller. A feasible follow-up would estimate accepted-prefix
survival probabilities from recent actual verification history, combine them with measured
costs and evaluate the resulting policy on held-out low-acceptance workloads. Choosing each
request's best depth after observing its outcome would not establish a deployable policy gain.

Cross-depth output equivalence is also unresolved: code output differs from full-depth output
at every shorter depth; prose matches full depth at depths one through six but differs in the
zero-proposal controls. First differing positions and exact prompt hashes are retained in
measurements. Shape-dependent floating-point reductions can affect greedy decisions, but these
differences still need investigation before claiming equivalent behavior across depths. Each
depth has one observation per workload, so the curve is exploratory.

## Snapshot finalist with active ComfyUI

The [shared-load readout](../experiments/deepinfer/results/shared-snapshot-c1/README.md)
and [raw comparison](../experiments/deepinfer/results/shared-snapshot-c1/shared-comparison.json)
record three images per variant with continuous C1 requests (reused 8K code prefix, 128 output
tokens). Both variants retain context 114656 and 11264 MiB reserve. This is the existing
remote-text-encoder/**local VAE** graph, not the intended fully offloaded VAE configuration.

| Shared-load observation | Baseline | Snapshot |
|---|---:|---:|
| Warm TTFT median, 24 equal-count requests completed before both image cutoffs | 808.67 ms | 109.71 ms |
| LLM delivery inside all three image intervals | 26.25 tok/s | 32.97 tok/s |
| LLM delivery during the two later image intervals | 26.21 tok/s | 34.61 tok/s |
| Later-image wall time, median of two | 40.92 s | 38.30 s |
| First-image wall time | 43.70 s | 43.79 s |

The full image-exposure delivery rate rises about 25.6%; the later-image rate rises about
32.0%, while later-image wall time falls about 6.4%. All 24 matched warm token arrays and
prompt hashes agree; the snapshot run records 31 successful restores. Every image and all
58 LLM requests (including final drains) complete successfully. Both original services were
restored and their health was verified.

These are encouraging coexistence observations, not a robust shared-load causal estimate:
there is one baseline-then-snapshot run, three images per variant, differing scene reference
nonces, and no matched diffusion phase per LLM request. Equal-count request medians can sample
different portions of GPU contention; image-window token delivery is therefore reported
separately. The matched warm server-generation median is 50.39 versus 48.32 tok/s; this does
not establish a decode regression or improvement because phase exposure is unmatched. Final
drain requests are excluded from image-window delivery and the primary matched subset.
There is no p95 or image-quality claim.

### Gaps still open

The generated measurements track completed cases under
`results/followup-growing`, `results/followup-native`, `results/followup-chat` and
`results/followup-shapes`, plus `results/followup-moving`. Growing-prefix inputs append fixed user text, not generated assistant
conversation history. Natural-EOS chat and fixed verification-prefix sweeps answer different
questions from the long fixed-length tests above.

Remaining unsupported claims include full block-pipeline gains, an adaptive confidence controller,
complete-window restoration at several moving origins, production multi-prefix snapshot behavior,
mixed-session capacity under the 11 GiB reserve, and
active shared inference with a fully helper-offloaded VAE. The discovered ComfyUI graph uses a
remote text encoder and a local VAE; its behavior must be labeled accordingly.

The results favor this order of work:

1. Expand snapshot lifecycle validation and design bounded retention around real conversation
   prefixes; this is the implementation with a demonstrated end-to-end benefit.
2. Use an unfenced execution timeline and dominant model-operation measurements to choose
   the next GPU optimization. Full device-resident proposal/metadata integration remains a
   distinct implementation task; the neutral inline-context result does not establish its benefit.
3. Investigate cross-depth numerical differences and low-acceptance workloads before building
   a history-based verification controller. Keep the trained full block as the measured default.
4. Treat sampler fusion as a small component improvement for the paths that execute it.
   Greedy argmax bypasses that chain, and component percentages cannot support model-speed claims.
