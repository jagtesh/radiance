# DeepInfer experiment: findings and learnings

Written 2026-11-11, after the experiment, as a standalone record. The bulky binaries in `experiments/deepinfer/artifacts/` and the build tree `build-deepinfer/` are about to be deleted. Everything below comes from files still in this directory, from `results/`, or from git history.

Where a figure comes from a document that has since been deleted from the working tree, the citation gives the git path to recover it, e.g. `git show ca62a522^:docs/deepinfer-followup-results.md`. Commit `ca62a522` (2026-11-10) deleted the experiment's prose documents during a docs cleanup. Its parent still has all of them.

## Summary of conclusions

- **What it was.** On 2026-10-20 (one long day; see the timeline in the appendix), Radiance 1.3 was compared against ideas from DeepSeek's open-source **DeepInfer** engine. The test setup was a single 32 GiB AMD RDNA4 card (Radeon AI PRO R9700, `gfx1201`) serving a dense 27B Qwen-hybrid model with MXFP4 weights, FP8 KV cache and a DFlash2 speculative drafter. The goal was to find DeepInfer techniques that would make this deployment faster.
- **One real win: exact draft-window snapshots.** When a request reuses a cached prompt prefix, the engine now restores the drafter's 20 MiB KV window instead of recomputing about 2K target tokens. Warm time-to-first-token (TTFT) fell from about 680 ms to about 50 ms. Warm request latency fell about 26%, and complete-case throughput rose about 22% on repeated 8K prompts. Output tokens were exact and decode speed was unchanged. This was promoted to production as a GPU-resident cache.
- **Overall, on repeated-prefix work.** Original build versus final defaults: +21.9% total throughput, +56.4% on warm requests, −0.1% on cold requests, warm TTFT 677 → 45 ms. Almost all of that is avoided prefill. Generation speed itself rose only +1.3%.
- **Small, exact, promoted anyway.** Sampler temperature/mask fusion (model throughput change ≈0%), device-resident draft proposals (+0.7% generation) and MXFP4 gate/up+SiLU+FP8 fusion (+0.4% generation) all became defaults. Each was exact, but none was a meaningful model-speed gain by itself.
- **Neutral or negative, not promoted.**
  - Moving drafter context projection into the target forward pass.
  - Trimming obsolete context passes.
  - Shallower verification depth (full depth 7 always won).
  - Time-budgeted prefill chunks (they made things worse).
  - Prepared top-k fusion (its apparent gain did not hold up).
  - MXFP4 row-tile and cache-hint variants (all slower).
  - The "dual-accumulator" MXFP4 kernel.
  - Five follow-up RDNA4 kernel candidates (selected-row norm/gather, MXFP4 LDS scale lookup, BF16 side-projection kernels, recurrent-state store policy, FP8 output-head layout). All landed within −0.1% to −0.8% serving throughput.
- **Main lesson.** Isolated kernel and component speedups did not carry over to serving throughput on this card. Those speedups included 9–51% native latency cuts and a 31% "hot single weight" tile win. Several apparent wins turned out to be measurement artefacts:
  - the host launch path differed from production's native AQL path;
  - fixture strides or metadata did not match production;
  - guards silently bypassed the candidate code path;
  - the run order was fixed.
- **Running ComfyUI diffusion at the same time** slowed diffusion about 52% and cut LLM throughput about 59%. This is real compute contention, and nothing tested here fixes it.
- **After the 1.12 rebase** (2026-10-25), the snapshot cache, sampler fusion and MXFP4 fusion were carried forward. Device proposals were replaced by upstream's own mechanism. All the other prototypes exist only as patches and history. All the numbers here describe the old 1.3 engine.

---

## 1. What the experiment set out to answer

### What "DeepInfer" is

DeepInfer is DeepSeek's public inference engine (github.com/deepseek-ai/DeepInfer). The experiment reviewed it at commit `774ce24`.

- It targets DeepSeek V4.1-Flash (a mixture-of-experts model with specialized attention) on NVIDIA SM100 GPUs.
- Its speculative decoder is "DSpark", which uses a learned confidence head and variable verification lengths.
- It also has TileLang/CUDA kernels, a fused sampler and asynchronous CPU/GPU scheduling.
- Its published benchmarks use 4 GPUs for prefill and 64 for decode, so they say nothing about a single-card setup.

Source for all of this: the original plan, `git show ca62a522^:docs/deepinfer-radiance-optimization-plan.md`.

"deepinfer" in this repo is the name of a local investigation. It asked which DeepInfer ideas could make Radiance faster on this machine. It was never a port of DeepInfer and never benchmarked DeepInfer itself.

### The deployment being optimized

Source: the plan, and `git show ca62a522^:docs/deepinfer-followup-results.md`.

- **GPU:** one AMD RDNA4 `gfx1201` card with about 32 GiB VRAM. Host telemetry reports device `0x7551` with 34,208,743,424 bytes VRAM on a PCIe 5.0 x16 link (`results/followup/host-before.json`). Logs call it the R9700.
- **Target model:** "Swift-1.5", an abliterated Qwen3.8-27B dense hybrid (`models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad`, 18.05 GiB).
  - It has 64 layers: 48 Gated DeltaNet (GDN, recurrent) layers and 16 full-attention layers.
  - Vocabulary is 248,320.
  - Weights are round-to-nearest MXFP4, the output head is FP8, and the draft head is "U2".
  - Source: `git show ca62a522^:docs/swift-recipes-audit.md`.
- **DFlash2:** the trained block drafter. It proposes 7 tokens in an 8-row block and keeps its own 2,048-token rolling KV window (about 20 MiB).
- **Serving profile:** one active sequence ("C1"), tensor-parallel 1 ("TP1"), FP8 KV, max context 114,656 tokens, and 11,264 MiB (11 GiB) of GPU headroom reserved for ComfyUI. ComfyUI is an image-diffusion service that shares the card.

### The ranked questions

The source review of DeepInfer against Radiance commit `68b0215` (2026-10-18) proposed six opportunities, plus some lower-priority research:

| # | Question | Why it looked promising |
|---|---|---|
| 1 | Pipeline the DFlash2 block drafter so the next verification can be queued while results are processed | `Engine::step_loop()` excluded block drafters from Radiance's existing look-ahead. Proposals were read back to the host with a stream sync |
| 2 | Skip drafter context projection outside the 2,048-token window | The context pass mirrored every target prefill chunk |
| 3 | Preserve drafter state across prefix-cache hits | The scheduler capped prefix reuse at `prompt_len − 2048` so the draft window could be rebuilt, recomputing about 2K target tokens on every hit |
| 4 | Separate proposal size from verification depth (verify only a profitable prefix) | DeepInfer picks verification length from expected acceptance divided by cost |
| 5 | Port fused sampling and MXFP4 MLP fusion | Separate sampler stages; MXFP4 gate/up had no fused SwiGLU/quant path |
| 6 | Budget prefill by execution time, not tokens | Fairness for concurrent requests and ComfyUI |
| – | FP4 KV, expert parallelism | Low priority; mostly irrelevant to a dense single-GPU model |

The acceptance bar the plan set was improvements "exceeding measurement noise and roughly 5% end-to-end benefit", with no material worsening of ComfyUI p95 in shared mode.

## 2. How it was tested

### Harness

All scripts are still in this directory.

- `bench.py suite` runs a matrix (`*-matrix.json`) of server cases.
  - It first checks that both service queues are idle and records service state.
  - It then stops ComfyUI and the production Radiance service and starts each experimental server on loopback port 18080.
  - Afterwards it restores the original services.
  - Cases are skipped if `summary.json` already exists, so the suite can resume.
  - Experimental features were default-off `RADIANCE_EXP_*` environment variables in a separately built binary (`build-deepinfer/`).
- `grouped_bench.py` keeps one server resident and runs several logical cases in ABBA order. It was used later for device proposals.
- `bench-comfy.py` and `shared_suite.py` run diffusion jobs while issuing LLM requests. `shared_candidate.py` handles the snapshot coexistence test.
- `rad-native-*` executables (`native_*.cpp`, built through `tools/CMakeLists.txt`) are component fixtures. They replay kernels through Radiance's own native AQL queue path, using real model weights and synthetic activations. They check byte parity before timing.
- `*_report.py` scripts turn raw results into `README.md` and `measurements.json`. They are offline only.

Each serving case saved its invocation, binary SHA256, server log, before/after `/stats`, sampled VRAM, request token arrays, output text, SSE arrival times and a summary. Prompts were synthetic and calibrated with the server's own tokenizer (code, prose and JSON kinds). They were not replays of real traffic.

### Metric definitions used in the later phases

From `rdna4-ordered-kernel-results.md` and `cumulative-defaults/README.md`:

- **Generation TPS** = `sum(predicted_n − 1) / sum(predicted_ms)`. It excludes the first token and is server-side.
- **Request-total TPS** = output tokens divided by client elapsed seconds. It includes prefill and streaming.
- **TTFT** is reported separately. "Warm" means a later request with an identical prompt hash and `cache_n > 0`.
- **M** means the number of logits rows (speculative positions) in one step. It is never the number of concurrent conversations.

### How the method evolved

This matters for judging the numbers.

1. **First suite.** 46 serving cases with 9 requests each, one ordered run per configuration. The "p95" of nine requests is simply the maximum. Concurrency up to 16 was tested with ComfyUI stopped.
2. **Audit** (`docs/deepinfer-experiment-audit.md`, deleted; recover from `ca62a522^`).
   - The owner clarified that 8+ streams are not viable once real context and the 11 GiB reserve are kept.
   - All later runs fixed C1, context 114,656 and the 11,264 MiB reserve.
   - Later runs used ABBA ordering with two server runs per variant, 8K/32K prompts and at least 512 output tokens.
   - They also required execution proof (log lines or counters showing the experimental path ran) and exact token-array parity.
3. **Kernel candidate phase.** This phase used one forward baseline-then-candidate pass with no reverse repeats ("per user policy"). The samples therefore establish no statistical significance.

Temperature was 0 for the follow-up suites. The cumulative and kernel phases used temperature 0.6, seed 42, top-k 40 and top-p 0.9. Many runs ignored EOS to fix output length, so separate natural-EOS checks were added.

## 3. Findings

All numbers are measured values quoted from the cited files. Interpretation is labelled as such.

### 3.1 First suite: configuration and first-pass ablations

Source: `git show ca62a522^:docs/deepinfer-experiment-results.md`. Machine data is in `results/measurements.json`, `results/config/`, `results/experiments/`, `results/calibrated/` and `results/shared-active/`.

**Concurrency** (dedicated GPU, ComfyUI stopped):

| Sequences | Output tok/s | Median TTFT ms | p95 request s |
|---|---:|---:|---:|
| 1 | 88.36 | 612 | 1.97 |
| 2 | 113.55 | 713 | 3.45 |
| 4 | 135.56 | 737 | 6.47 |
| 8 | 145.76 | 1,701 | 12.50 |
| 16 | 159.68 | 2,495 | 23.68 |

Throughput scaled with batching at a heavy latency cost. The audit later ruled these out as deployment options because 8 or 16 streams do not fit with real context and the reserve. Nothing was promoted.

- **Other configuration knobs** made no useful difference. Prefill budget 1024/512 gave 86.18/85.20 tok/s against a baseline of 88.36. Embeddings in VRAM gave 87.85. Keeping 11 GiB reserved with ComfyUI stopped gave 87.87.
- **Verification depth** (fixed prefix of the 8-row proposal). Depth 7 won at every concurrency: 87.75/131.36/147.47 tok/s at C1/C4/C8, against 69.82/122.10/143.72 for depth 3.
- **Context trimming** was neutral: 34.11 vs 34.12 tok/s at long prompts and 10.11 vs 10.05 at 32K.
  - It did remove 69% of projected context rows (24,608 rows).
  - Context work was only about 4.9 ms median per step.
  - A first "V1" profiler had wrongly charged about 604 ms of queued target work to context. That data is kept in `results/superseded-diagnostics/`.
- **"No-refill" ablation.** This lifted the prefix-reuse cap without restoring draft state.
  - Warm TTFT fell from 688.55 to 49.28 ms.
  - Throughput dropped from 49.04 to 36.18 tok/s because the drafter was disabled until its window refilled.
  - A 128-token generation took 3.404 s instead of 1.718 s (`results/audit/reanalysis.json`).
  - This trade-off is what motivated exact snapshots.
- **Sampler ablations.** Identity-temperature skip measured +0.02% and temperature/mask fusion +0.17% in serving. The HIP component showed 33.05 → 16.55 µs. The audit later showed this component timing was mostly launch overhead (see learnings).
- **Calibrated prefill time budget.** At 150 ms and 300 ms budgets, long-prompt throughput was 29.86/30.47 tok/s against 34.12, and long-code TTFT rose to 5,223/4,692 ms from 4,076 ms. This made things worse; it was rejected.
- **MXFP4 activation stage cost** was 9.30 µs at M=1 and 25.84 µs at M=128. **Synthetic INT4 KV packing** measured 0.625 bytes/element with relative L2 error 0.057. Both were feasibility numbers only.
- **ComfyUI coexistence** used the saved workflow, which has remote text encoding and a **local** VAE.
  - Warm diffusion took about 32.5 s alone and about 49.4 s with LLM requests running, roughly 52% slower.
  - Idle-but-resident Radiance changed nothing.
  - LLM throughput dropped 59.1% (80.43 → 32.92 tok/s) and TTFT rose 18% (619 → 731 ms).
- **Correctness.** The original binary and the experimental binary with all flags off matched on 9/9 token arrays. 39/39 host tests passed (`git show ca62a522^:experiments/deepinfer/results/validation/README.md`).

### 3.2 Audit: what the first suite did not show

Source: `git show ca62a522^:docs/deepinfer-experiment-audit.md`.

The audit found that coverage had been overstated. Pipelining, exact draft snapshots, full sampler fusion and MXFP4 GEMM fusion had **not** been implemented; several "negative" results came from weaker substitutes.

Useful facts recovered from the raw data (`results/audit/reanalysis.json`, via `audit.py`):

- **Acceptance varies widely by kind of text.** At C8, full-depth acceptance was 31.35% for code, 66.63% for JSON and 100% for prose. A single global depth cap cannot exploit that.
- **Most benchmark time was not steady decode.** Pure decode was only 57.4% of scheduler time at C1 baseline, 9.6% at 32K prompts and 18.4% at C8. So the first suite was not measuring steady-state decode.
- **The MXFP4 decode kernel tiles M in 16-row groups.** M=1/2/4/8 verification shapes share one tile, so verifying fewer rows does not save matrix work proportionally.

### 3.3 Corrected follow-up suite (C1, 11 GiB reserve, ABBA)

Source: `git show ca62a522^:docs/deepinfer-followup-results.md`. Raw data is in `results/followup*/`, with all numbers in `results/followup/measurements.json`. There are 39 serving cases.

**Exact draft snapshots: the clear winner.** The prototype snapshotted the draft KV window (pinned host memory, one entry) at a target checkpoint and restored it on an exact prefix match. Measured on a repeated 8K prompt with 128-token output:

| | Baseline | Snapshot |
|---|---:|---:|
| Warm cached target tokens | 6,144 | 8,192 |
| Warm prompt tokens recomputed | 2,062 | 14 |
| Warm TTFT (mean of run medians) | 679.15 ms | 54.19 ms |
| Warm generation time | 1,711.12 ms | 1,715.39 ms |
| Warm request latency | 2.388 s | 1.768 s |
| Complete-case throughput incl. cold | 46.64 tok/s | 56.86 tok/s |

- **Correctness and proof it ran.** 10/10 token arrays were identical. Each run logged 4 restores after the last cache reset, and each capture was 20 MiB.
- **Growing user-text suffix** at a stable 8,192 checkpoint: warm TTFT 695 → 66 ms, throughput +32.6%.
- **Moving checkpoint** (8,192 → 10,240 → 12,288): neutral (50.05 vs 50.10 tok/s). This is the expected boundary case. When the new uncached tail is already longer than 2,048 tokens, the baseline rebuilds the window for free, so a snapshot saves nothing.
- **Alternating prefixes with one checkpoint slot:** all requests missed, with no harm (33.10 vs 32.93 tok/s).
- **Snapshots with ComfyUI running** (`results/shared-snapshot-c1/README.md`, three images per variant, one sequential run):
  - Warm TTFT 808.67 → 109.71 ms.
  - LLM tokens delivered during image generation rose from 26.25 to 32.97 tok/s.
  - Later-image wall time fell from 40.92 to 38.30 s.
  - All 24 matched token arrays were equal and 31 restores were logged.
  - This is encouraging, but it was not a controlled comparison.

**Target-integrated context: neutral.** Setting `RADIANCE_EXP_DFLASH_CONTEXT_IN_TARGET=1` moves the context projection into the target forward pass. It was copied from DeepInfer's `update_main_cache`.

- 8K: 79.552 vs 79.531 tok/s (−0.03%).
- 32K: 34.470 vs 34.502 (+0.09%).
- Chat prompts: 145.42 vs 145.14.
- All token arrays matched. It was not promoted.

**The verification-cost curve answered question 4.** The test used C1, 256 input tokens and 1,024 output tokens. The drafter always produces 8 rows; only the verified prefix varies.

| Verified tokens | Pooled gen tok/s | Code | Prose | Charged ms/iteration |
|---|---:|---:|---:|---:|
| drafter off | 37.71 | 37.74 | 37.69 | 26.51 |
| 0 (drafter runs) | 32.21 | 32.22 | 32.20 | 31.03 |
| 1 | 62.37 | 61.25 | 63.53 | 31.43 |
| 3 | 115.76 | 108.06 | 124.64 | 32.05 |
| 5 | 155.90 | 136.31 | 182.07 | 32.61 |
| 7 | 186.09 | 151.81 | 240.38 | 33.18 |

- Iteration cost rises only about 6.9% from depth 0 to depth 7, while tokens per iteration go from 1.00 to 6.18. Full depth wins on both workloads, so an adaptive-depth controller has no headroom here.
- Interpretation: the fixed weight-read and launch cost dominates on RDNA4.
- Unresolved: code output differs from full depth at every shorter depth. This is probably shape-dependent floating-point behaviour, but it was never investigated.

**Sampler, measured on the native AQL path.**

- Native component (`results/followup-native/`): the full sampling chain went from 337.54 to 320.09 µs at M=1 and from 335.52 to 272.16 µs at M=8.
- Share of recorded operation time spent in the sampler: greedy 0.081%, sampled 0.52%, grammar 1.39%. A sampler gain therefore cannot move model throughput much.

**Native timeline attempt failed.** `rocprofv3` crashed with `HSA_STATUS_ERROR_MEMORY_FAULT` during model upload (`results/followup-timeline/native-aql-code8k-timeline/failure.json`). This led to building Radiance's own completion tracer (3.4).

### 3.4 Production candidates: sampler, proposals, tracing, MXFP4, cumulative

Source: `git show ca62a522^:docs/deepinfer-fusion-results.md` and `.../deepinfer-defaults-and-kernel-opportunities.md`, plus the READMEs in `results/` named below. The READMEs were deleted in ca62a522; their JSON remains.

**GPU snapshot promotion.** The cache moved to GPU memory.

- It keeps the latest snapshot per conversation lineage, bounded by checkpoint slots (at most 8 × 20 MiB = 160 MiB), allocated lazily.
- It is counted in the VRAM budget and not taken from the reserve.
- Revalidation (`results/gpu-promotion/validation.json`): warm TTFT 674.52 → 50.92 ms, total throughput 46.62 → 56.90 tok/s, token arrays equal.

**Sampler temperature/mask fusion** (`results/sampler-promotion-final/measurements.json`).

- Model throughput change: grammar +0.07% and +0.11%; plain +0.17% and −0.28%; temp-last +0.47%.
- All token arrays were equal, and returned probability arrays matched exactly.
- Native masked chain: about 2–8% faster.
- Promoted as exact and harmless. It is not a speed win.
- "Prepared top-k" first looked faster at M=8, but order-controlled repeats showed it was slower (e.g. 298.9 vs 201.5 µs masked M8). Not promoted.

**Device-resident block proposals** (`results/device-proposals/measurements.json`). Proposal IDs stay on the GPU and are patched into the next target batch, which removes the query-to-host readback wait.

| Workload | Generation TPS | Request-total TPS |
|---|---|---|
| Greedy 8K | 129.48 → 130.45 (+0.74%) | +0.22% |
| Greedy 32K | +0.68% | −0.04% |
| Stochastic 8K | +0.76% | +0.44% |
| Natural EOS | +0.68% | +0.64% |

- 23/23 token pairs were exact. Five real HTTP disconnects all recovered.
- The trace showed the gap from query end to next target start shrink from 0.375 to 0.021 ms.
- It was later promoted to default (`results/final-defaults-production/deployment.json`, `"default_proposals": true`).

**Native AQL completion tracer.** This is a build-time opt-in (`RAD_ENABLE_NATIVE_TRACE`) and is always compiled out of Release builds.

- Coverage was complete: 3,376/3,388 dispatches, nothing lost.
- Kernel attribution over 4 decode steps (`results/device-proposals/kernel-attribution.json`):
  - MXFP4 decode GEMMs: about 99.6 ms interval union (1,316 dispatches).
  - BF16 GEMMs: 17.3 ms.
  - LM head: 8.4 ms (4 calls).
  - GDN recurrent update: 6.6 ms.
  - Attention: 2.6 ms.
  - Gated FP8 quant: only 1.06 ms.
- This ranking set the order of the later kernel work.

**MXFP4 gate/up + SwiGLU + FP8-quant fusion.** The arc ran as follows:

1. Initial real-weight fixture: about 0.6% faster at M=8.
2. Row-tile and cache-hint sweep: every variant was slower, up to +67% latency (`results/mxfp4-production-abi-analysis/README.md`, deleted; `measurements.json` remains).
3. The first serving attempt failed with `RAD_E_SHAPE` because the fixture used stored metadata, not production's logical metadata (`results/mxfp4-superseded-integration-error/`).
4. After the ABI-corrected rerun: native full-MLP M=8 −1.94% latency, model throughput −0.277% at M=1 and −0.170% at M=8.
5. Extending fusion to the five drafter MLPs as well ("wide"): +0.41% generation and +0.35% total on 2K-in/1K-out (`results/mxfp4-expanded/expanded-measurements.json`). This removed 296 dispatches per 4 steps.
6. The "dual-accumulator" variant measured −0.04% and was not chosen.
7. Native parity: 9,936/9,936 comparisons. "Wide" was promoted to default.

**Cumulative result** (`results/cumulative-defaults/README.md`, deleted; `measurements.json` remains). Two alternating approximately 8K prompts, 6 requests per case, 128-token outputs.

| Original → final defaults | Original | Final | Change |
|---|---:|---:|---:|
| All requests | 53.548 tok/s | 65.297 | +21.94% |
| Warm | 71.363 | 111.621 | +56.41% |
| Cold | 35.716 | 35.681 | −0.10% |
| Generation TPS (all) | 113.823 | 115.306 | +1.30% |
| Warm median TTFT | 677.2 ms | 44.7 ms | −93.4% |

All 36 requests had exact tokens. Interpretation: virtually the entire gain is the snapshot cache on repeated prefixes. The other promoted defaults add about 1%.

### 3.5 Ordered RDNA4 kernel investigations (05 → 01 → 03 → 04 → 02)

Source: `git show ca62a522^:docs/rdna4-ordered-kernel-results.md`, `results/ordered-*/`, and `results/ordered-final-validation/default-decisions.json`. These candidates came from the trace ranking above. Serving used C1, ~2K-in/1K-out (candidate 05 used ~8K/512) and one forward pass each.

| Candidate | Native result | Serving gen TPS | Serving total TPS |
|---|---|---:|---:|
| 05 selected-row final norm/gather | 17.9 → 8.8 µs (−51%) | −0.131% | −0.276% |
| 01 MXFP4 scale lookup in LDS | −2.5% M1, −0.6% M8 | −0.125% | −0.150% |
| 03 specialized BF16 side projections | −17% M1, −9% M8 | −0.234% | −0.261% |
| 04 cached GDN state stores | +1.8% M8 latency | **−0.802%** | −0.759% |
| 04 non-temporal GDN state stores | −0.5% | −0.144% | −0.205% |
| 02 FP8 head LDS scales | +0.7% (corrected) | −0.099% | −0.129% |
| 02 FP8 head alignment + LDS | −0.15% (corrected) | −0.129% | −0.156% |

- **Correctness.** All 14 request pairs had identical tokens and acceptance counts.
- **Verdict.** No candidate promoted; production binaries unchanged (`production-state.json` hash `0713739316d0…`).
- **Why native gains vanished.**
  - 03: 94% of BF16 side-projection intervals already overlap larger MXFP4 work.
  - 01: a "hot" single-weight tile sweep showed BK128/NT2/LDS at −31% on `ffn_down`. Cycling through realistic weights instead gave +2.4 to +29% slower.
  - 02: the apparent 12–14% gain came from a padded fixture layout. With production-contiguous strides it disappeared.
  - 05: the first serving run never executed the fused path because MTP metadata suppressed it (`results/ordered-05-serving/route-audit.json`).

## 4. Decisions and what reached production

Production state on the 1.3 engine at the end of 2026-10-20 is recorded in `results/final-defaults-production/deployment.json` and `results/ordered-final-validation/default-decisions.json`. The binary SHA256 was `0713739316d067456df6c3c5d54e946fb9208a111b1829dc04d237ec7b9c266e`.

| Item | 1.3 decision | Fate in the 1.12 rebase (fd782c03, `docs/RADIANCE-REBASE.md` at `ca62a522^`) |
|---|---|---|
| GPU draft-window snapshot cache | Default on, no flag | **Kept** for TP1/C1, adapted to upstream's issue-before-commit loop, with its own fixed VRAM term |
| Sampler temperature/mask fusion | Default | **Kept** as an optional exact op |
| Identity-temperature omission | Default | Already upstream; upstream's version used |
| Device-resident proposals | Default (after the opt-in phase) | **Superseded** by upstream's `issue_block_drafter`/card acceptance; old transport not restored |
| MXFP4 gate/up+SiLU+FP8 fusion ("wide") | Default | **Kept** for TP1/C1, M≤8; M2XFP4 uses its own kernels |
| Native AQL completion tracer | Build opt-in, out of Release | Kept as build opt-in |
| Prepared top-k | Research only | Dropped |
| Verify-prefix, prefill budget, context trim, context-in-target, no-refill | Never promoted | Not active; preserved only in `legacy-core-1.3.patch` |
| Ordered candidates 01–05 | Never promoted | Not active; exact code preserved in `legacy-native-1.3.patch` |

Nothing was rolled back during the experiment. Each promotion script kept a rollback copy in `artifacts/pre-*`. The deployed engine `engine.patch` still contains snapshot, temperature/mask and MXFP4-gated code (checked by grep on 2026-11-11). Whether the current 1.17 engine behaves the same was not re-measured, and the 1.3 numbers here do not validate it.

## 5. Learnings

**Benchmark fidelity.** Most corrections in this experiment came from fixing how things were measured, not from new optimizations.

1. **Component timings taken on the wrong launch path are misleading.** The first sampler component used ordinary HIP launches. A single identity kernel took about 16.4 µs, roughly the whole "fused" measurement. Production uses Radiance's native AQL queue interception. Fix: native-AQL tape fixtures (`rad-native-*`).
2. **Hot single-weight microbenchmarks lie.** They measure cache bandwidth, not DRAM. Rotate through realistic weights before believing a tile winner.
3. **Fixture layout and metadata must match production.** Two separate mistakes (FP8-head padded strides; MXFP4 stored-vs-logical metadata) produced fake wins or crashes. Check strides and metadata against the real ABI.
4. **Prove the experimental path ran.** Three runs silently measured the baseline:
   - the device-proposals run was blocked by inert DRY separators;
   - candidate 05 was suppressed by MTP metadata;
   - the first MXFP4 run counted SSE error/empty responses as successes.

   Require log lines or counters showing execution (e.g. `proposal_waits=0` collect lines, restore logs, dispatch counts) before using a number.
5. **Profilers perturb, and V1 profiling misattributed queued work.** Keep fenced or profiled runs strictly separate from throughput runs. `rocprofv3` crashed on this stack.
6. **Control run order.** Prepared top-k's gain disappeared under order control. Use ABBA ordering or rotated fixture orders (`RADIANCE_MXFP4_FIXTURE_ORDER`).
7. **Know what the benchmark actually exercises.** Synthetic bursts were mostly mixed prefill/decode, and ignore-EOS runs are not natural chat. Nine-request "p95" is just the maximum. Concurrency results above C1 are irrelevant to this deployment.

**Things that did not matter on this card:**

- Launch-count reduction.
- Small-kernel fusion.
- Sampler speed (at most about 1.4% of op time).
- Verification-depth tuning.
- Prefill chunk sizing.
- Fused or specialized side kernels.

Decode on RDNA4 at C1 looks dominated by MXFP4 weight streaming. Overlapped small kernels are already hidden. (This is interpretation, consistent with the trace and the flat verification-cost curve.)

**What did matter:** avoiding recomputation, i.e. caching drafter state next to the target prefix cache.

**Process pitfalls:**

- `mxfp4_expanded_report.py --out X` writes `README.md` beside `X`. It once overwrote the suite index `results/README.md` with an incomplete (4/10) MXFP4 readout. That is the version in git (06294308). The original index can be regenerated with `report.py`.
- The fine-grained source commits cited in the docs (`0a225f7` snapshot, `5f4c32b` sampler, `4ca32ac` transport/tracing/MXFP4, `a463f1f`) are **unreachable** git objects. They are on no branch and could be garbage collected. Their content survives squashed in `a8dfbabf` (main) and `8844a3ff` (`backup/pre-local-rebase-20261025`). Cite those instead.

**Advice for revisiting:**

- Start from the 1.12+ engine. The old `RADIANCE_EXP_*` switches are not valid ablations there.
- Port a candidate only with a new hypothesis, plus parity tests and one uninstrumented serving A/B.
- Use the follow-up protocol: C1, 11 GiB reserve, ABBA, execution proof, exact token parity.

## 6. Open questions and untested areas

From the follow-up, fusion and ordered-results "gaps" sections:

- **Full DFlash2 block pipelining / combined target→sampler→query replay** was never implemented. It is the original top-ranked idea. No unfenced timeline ever showed a material idle gap.
- **Production multi-prefix snapshot policy and hit rates** on real conversations. Only appended user text was tested, not generated assistant history. Complete-window restore at several moving origins was also not tested.
- **Why outputs differ across verification depths** (code workload, every shorter depth). A history-based adaptive depth controller was never tried on low-acceptance workloads.
- **The MXFP4 decode GEMMs themselves** (the dominant cost): down-projection tiling, split-K, scale/weight loading. Only gated-activation fusion and LDS scale lookup were tried.
- **2–4 concurrent conversations, and C1 with ComfyUI co-resident,** for the kernel candidates.
- **ComfyUI with a fully helper-offloaded VAE** (the intended setup). No remote-VAE graph existed, so only the local-VAE workflow was measured.
- **Any cross-process fairness mechanism** for the roughly 52% diffusion slowdown under contention.
- **Model-quality work:** real FP4/low-bit KV (only a synthetic INT4 pack was done), refitting the U2 draft head, GPTQ, or an I8 head. Original BF16 weights are not available locally (`swift-recipes-audit.md`).

## 7. Appendix

### 7.1 Timeline

Every result timestamp and binary mtime falls on 2026-10-20 UTC. The build tree was configured at 14:16, the follow-up suite started at 16:15, binaries are dated 18:13–21:01, and the commits landed at 20:27, 21:12 and 21:57. The rebase decisions are dated 2026-10-25. The docs were consolidated and deleted on 2026-11-10.

### 7.2 What `artifacts/` contained (4.2 GiB, git-ignored)

Eighteen frozen build snapshots. Each holds `radiance` (about 165 MiB), and most also hold a `radiance_home` plugin tree (`kernels/libr4d.so` about 30 MiB, `architectures/*.so`, `kernels*.rkb`, quantizer/test plugins) and `rad-native-*` fixture executables. In total there are 319 shared objects, 74 executables and 30 `.rkb` kernel bundles. The only non-binary files are two `hashes.json` files, whose contents are summarized below.

The `radiance` SHA256 values (first 16 hex characters) link each snapshot to result directories:

| Snapshot | Size | Role (from names, scripts and hash matches in `results/`) | `radiance` sha256 |
|---|---:|---|---|
| original | 122M | Frozen pre-experiment production 1.3.0 build (2026-10-17), baseline for "original" cases | 2910c495cc6ee03d |
| pre-gpu-snapshot | 87M | Same binary, kept as rollback before snapshot promotion | 2910c495cc6ee03d |
| pre-sampler | 122M | Build after GPU snapshot, before sampler fusion (sampler baselines) | 2509170d3f4ab6cd |
| sampler-candidate | 296M | Sampler fusion candidate + `rad-native-sampler` | e3e119d947047c6b |
| sampler-final | 296M | Deployed sampler build | 1ae989397cef5683 |
| pre-default-proposals | 98M | Rollback before device proposals became default | 1ae989397cef5683 |
| device-proposals-fixed | 209M | Corrected proposal transport (inert-DRY fix); MXFP4 serving | 7382e796b52c3cd7 |
| fusion-sweep / fusion-abi-fixed | 209M each | MXFP4 row-tile sweep and ABI-corrected fixture builds | 7382e796b52c3cd7 |
| native-trace-diagnostic | 136M | Tracer-enabled build + `device_test` | 69505a52b182e6a3 |
| trace-free-before-default | 136M | Trace-off comparison build + `device_test` | 8e409419e48fb6e9 |
| expanded-trace | 209M | Tracing build for expanded MXFP4 and route proofs | 3b1856b08e5b79f2 |
| expanded-release / final-defaults / pre-final-defaults | 209M / 209M / 98M | Final 1.3 production engine (snapshot + sampler + proposals + wide MXFP4); `pre-final-defaults` holds the rollback plugins | 0713739316d06745 |
| ordered-05 | 209M | Candidate 05 plugins on the final binary | 0713739316d06745 |
| ordered-candidates | 643M | Candidate plugins + six `rad-native-*` kernel fixtures | 0713739316d06745 |
| ordered-head-aligned | 730M | As above + FP8 head layout fixture (`libr4d` 7da80dfb…, `qwen35_fp8.so` 54675caf…) | 0713739316d06745 |

`hashes.json` in `ordered-candidates/` and `ordered-head-aligned/` lists the SHA256 of every file in those two snapshots. The serving-relevant values are also recorded in `results/ordered-*/` invocation and analysis files.

### 7.3 What `build-deepinfer/` contained (2.7 GiB)

A Ninja/CMake tree configured from `/opt/radiance` source on 2026-10-20, last built at 21:09. It was not a Release build (`CMAKE_BUILD_TYPE` empty). Settings: `gfx1201`, ROCm `/opt/rocm/core-10.0`, `RAD_BUILD_TESTS=ON`, `RAD_ENABLE_NATIVE_TRACE=OFF`. Contents:

- `bin/` (1.3G): `radiance` (sha256 `0713739316d0…`, same as `artifacts/final-defaults`), `rad-native-{sampler,mxfp4,mxfp4-projection,bf16-side,fp8-head,fp8-layout,gdn-state,norm-gather}` and the standard tools.
- `tests/` (749M), `oot/` (290M, out-of-tree install test), `core/` (210M), `vendor/` (106M), `radiance_home/` (35M plugins).

Its last CTest run (21:10) passed the 5 selected tests, matching `results/ordered-final-validation/ctest.log`. The source it was built from is the pre-rebase tree at roughly `b4112675` / `0d26ab5e`.

### 7.4 How to regenerate (if ever needed)

Byte-identical rebuilds are unlikely because compiler and ROCm versions drift, so recorded hashes will not match. A functionally equivalent rebuild:

```sh
git worktree add /tmp/deepinfer-src 8844a3ff   # or 0d26ab5e for the ordered candidates
cmake -S /tmp/deepinfer-src -B build-deepinfer -G Ninja -DRAD_WITH_HIP=ON \
  -DRAD_GPU_TARGETS=gfx1201 -DRAD_HIPCC=/opt/rocm/core-10.0/bin/hipcc \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.0/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm/core-10.0 -DRAD_BUILD_TESTS=ON
cmake --build build-deepinfer --target radiance rad-native-sampler rad-native-mxfp4
```

- For the pre-experiment `original` binary, build `68b02154` instead.
- The exact native research delta for the 1.3 engine is in `legacy-native-1.3.patch` (ordered candidates) and `legacy-core-1.3.patch` (proposal transport, sampler/scheduler experiments).
- Serving suites: `python3 experiments/deepinfer/bench.py suite --binary build-deepinfer/bin/radiance --home build-deepinfer/radiance_home --matrix <matrix>.json --out <new dir>`.
- Reports: `report.py`, `followup_report.py`, `cumulative_report.py`, `device_proposals_report.py`, `mxfp4_report.py`, `mxfp4_expanded_report.py`, `ordered_report.py`, `ordered_native_report.py`, `sampler_report.py`. All are offline.
- These commands stop and restart the production services and use the GPU. The old `RADIANCE_EXP_*` switches only exist in the 1.3 source.

### 7.5 Evidence that remains

- **This directory:** all runners, matrices, report scripts, fixture sources and the two legacy patches.
- **`results/`:** 2,351 tracked files with all raw requests, logs, telemetry, traces and `measurements.json` files. Superseded and invalid attempts are in `*-superseded-*`. Note that `results/sampler-promotion-final/rollback-radiance` (87M, sha256 `2509170d…`, the pre-sampler binary) and `rollback-libr4d.so` are git-ignored binaries kept inside `results/`.
- **Prose write-ups** (deleted from the tree, recover with `git show ca62a522^:<path>`):
  - `docs/deepinfer-radiance-optimization-plan.md`
  - `docs/deepinfer-experiment-results.md`
  - `docs/deepinfer-experiment-audit.md`
  - `docs/deepinfer-followup-results.md`
  - `docs/deepinfer-fusion-results.md`
  - `docs/deepinfer-defaults-and-kernel-opportunities.md`
  - `docs/rdna4-ordered-kernel-results.md`
  - `docs/swift-recipes-audit.md`
  - `docs/RADIANCE-REBASE.md`
  - `docs/RADIANCE-ENGINE-UPDATE.md`
  - `experiments/deepinfer/*.md`
  - every `results/*/README.md`
- **Commits:**
  - `a8dfbabf`: production optimizations and first evidence; squashes 0a225f7/a463f1f/5f4c32b/4ca32ac.
  - `b4112675`: ordered kernel candidates and fidelity audit.
  - `06294308`: first suite, audit, follow-up, verdict.
  - `fd782c03`: rebased engine pinned; `legacy-core-1.3.patch`.
  - `a1ae8dc4`: historical labels.
  - `ca62a522`: docs deleted.
- **Pre-rebase history:** branches `backup/pre-local-rebase-20261025` and `backup/pre-radiance-update-20261025`.
