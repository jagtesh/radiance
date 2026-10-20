# DeepInfer-inspired Radiance experiment results

**Follow-up:** the [efficacy audit](deepinfer-experiment-audit.md) narrows these conclusions. Several tests were proxies rather than implementations of DeepInfer mechanisms, and the HIP component timings do not share serving's native AQL dispatch path. The user's viable operating point preserves one-stream context/KV capacity and the existing shared reserve; eight-stream figures are not deployment recommendations.

Measured on 2026-10-20: 46 serving cases, 460/460 successful measured requests, three corrected component repetitions, and nine successful diffusion jobs across three coexistence profiles. The [investigation plan](deepinfer-radiance-optimization-plan.md) remains the source of motivation. [Raw results and generated tables](../experiments/deepinfer/results/README.md) and [machine-readable measurements](../experiments/deepinfer/results/measurements.json) are the measurement sources. Experimental changes remain disabled in production.

The experiments use the existing single-GPU RDNA4 Qwen MXFP4 + FP8 KV + DFlash2 deployment. Dedicated experiments stop ComfyUI and restore the original services afterward. Experimental controls default off. Implemented experiments are smaller than several optimizations proposed in the plan: this work does not implement DFlash2 pipelining, exact draft-state prefix snapshots, learned verification confidence, MXFP4 GEMM/activation fusion, or FP4 Qwen attention.

## What was built and measured

| Opportunity | Experiment | What the measurement establishes |
|---|---|---|
| 1. DFlash2 pipelining | Context/query/readback stage instrumentation | Diagnostic execution costs and synchronization boundaries. No pipeline implementation or pipeline speedup. Fence-instrumented runs must stay separate from throughput runs. |
| 2. Draft context work | Skip a complete context pass if every live entry is outside the final useful window | Conservative whole-batch trimming, preserving tapped-hidden-state row coordinates. Mixed batches run unchanged when any entry needs context. |
| 3. Draft cache reuse | Disable target-prefix admission backoff and let valid draft context refill naturally | A safe tradeoff between faster prefix reuse and temporarily losing speculation. No exact draft KV snapshots. |
| 4. Proposal versus verification length | Keep trained eight-row proposals; verify prefixes of 0, 1, 3 or 7 proposals | Fixed verification-depth effects separately from proposal-shape changes. No learned confidence model or online controller. |
| 5. Sampling | Skip identity temperature scaling; fuse temperature/mask where eligible | Small opt-in serving changes plus component byte comparisons. Not a complete DeepInfer sampler port. |
| 6. Prefill scheduling | Calibrated cost cap for each prefill chunk | A time-informed chunk-size experiment, respecting checkpoint/quantum geometry. No whole-step deadline or cross-process compute guarantee. |
| MXFP4 MLP fusion | Existing gate activation/quantization component and intermediate-traffic estimate | Cost of a potentially removable stage. Fused MXFP4 GEMM/activation is not implemented. |
| Low-bit KV | Synthetic groupwise INT4 pack/unpack and reconstruction error | Packing feasibility only. Not DeepSeek FP4 KV, not integrated attention, and not a model-quality result. |

The scheduler host fixture was repaired with test-only linker wrappers: production device dispatch had overridden weak fakes and rejected the fixture's deliberately null streams. The repair preserves synchronous fake staging and assertions; production device code is unchanged. Boundary review also identified experimental-budget safeguards for whole-input embeddings and overflowed cost arithmetic. Both safeguards are covered by regression tests. The final isolated rebuild succeeded and all 39 host tests passed; GPU integration observations below are a separate validation layer.

## Tuning findings

These are observed values from completed summaries, not statistically established production improvements.

| Dedicated configuration | Output tok/s | Median TTFT ms | p95 request seconds |
|---|---:|---:|---:|
| Baseline, one sequence | 88.36 | 612.03 | 1.97 |
| Two sequences | 113.55 | 712.79 | 3.45 |
| Four sequences | 135.56 | 737.48 | 6.47 |
| Eight sequences | 145.76 | 1,700.71 | 12.50 |
| Sixteen sequences | 159.68 | 2,495.31 | 23.68 |

Concurrency raises aggregate throughput while increasing request latency. These cases have different load and, at higher concurrency, different request counts; they do not establish a single universally best operating point. The measured throughput profile reaches its highest tested rate at sixteen sequences; eight reaches only 91% of that rate. Interactive service should retain its separate latency objective. No service configuration was promoted.

Reducing the prefill token budget to 1,024 or 512 measured 86.18 and 85.20 output tok/s, respectively, versus 88.36 at baseline. Placing embeddings in VRAM measured 87.85 tok/s. Retaining 11 GiB reserve with ComfyUI stopped measured 87.87 tok/s. These small differences do not establish useful gains or justify removing shared-mode headroom.

Keeping verification depth seven won the completed fixed-proposal sweeps: 87.75 tok/s at concurrency one, 131.36 at four, and 147.47 at eight. Depth three measured 69.82, 122.10 and 143.72 tok/s, respectively. Shallower verification therefore did not improve aggregate throughput in these runs. The smaller difference at concurrency eight needs independent repeats before a tuning conclusion.

Conservative context trimming measured 34.11 versus 34.12 tok/s on the long-prompt workload; median TTFT was 2,481 versus 2,479 ms. That is effectively neutral at this resolution. Stage measurements can explain eliminated work, but a component saving does not establish a serving benefit.

On repeated long prompts, skipping draft reconstruction reduced median TTFT from 688.55 to 49.28 ms while reducing aggregate throughput from 49.04 to 36.18 tok/s. Cached target tokens rose from 49,152 to 65,536 across nine requests. This validates the intended cache-reuse/temporary-speculation tradeoff; it does not demonstrate that exact draft snapshots would achieve both benefits. Cold no-refill runs were effectively unchanged. These are identical repeated prompts, not an extended second-turn chat workload.

At 32K prompt length, trimming measured 10.11 versus 10.05 output tok/s and 11,439 versus 11,515 ms median TTFT; all three token arrays matched. This sub-one-percent difference is not an established gain. Mixed trimming measured about 0.6% lower throughput, with 8/12 matched token arrays; asynchronous batch scheduling can change shapes, but the four differences remain unvalidated and this path is not ready for promotion.

The corrected V2 profiler separated queued target work from draft execution. Context-only steps showed median context work of 4.86 ms and upstream queued work of 592.53 ms; the initial V1 attribution of roughly 604 ms to context was invalid. Trimming avoided 24,608 projected rows (69.0%) and reduced summed context execution from 263.74 to 201.25 ms across logs including warmups. Query-step medians were 0.506 ms context, 3.384 ms query and 0.137 ms readback; these are diagnostic fenced timings, not wholly removable pipeline overhead. See the [stage comparison](../experiments/deepinfer/results/experiments/dflash-profile-comparison.json). V1 raw records remain under superseded-diagnostics and are excluded.

Identity-temperature skipping measured 74.16 versus 74.15 tok/s (+0.02%). Temperature/mask fusion measured 43.97 versus 43.90 tok/s (+0.17%), with 9/9 identical token arrays and valid JSON in both grammar cases. Neither establishes a serving gain. Across three corrected component repeats, single-row split/fused median times were 33.05/16.55 microseconds with zero byte mismatches. Larger row counts also passed byte checks; component savings do not account for the rest of the serving path.

The existing MXFP4 gate activation/quantization component measured about 9.30 microseconds at one row and 25.84 microseconds at 128 rows. Synthetic groupwise INT4 packing measured 20.93 microseconds packing, 29.94 microseconds unpacking, 0.625 bytes per element including metadata, and relative L2 error 0.05698. These are research bounds/fixtures, not integrated MXFP4 fusion or FP4 attention.

All four calibrated budget cases completed successfully. At 150/300 ms, long-prompt throughput was 29.86/30.47 tok/s versus 34.12 baseline, with TTFT 3,019/2,906 ms versus 2,479 ms. Mixed throughput was 92.51/96.93 tok/s versus 101.34 baseline. Although pooled median TTFT fell, per-kind comparisons do not establish a short-request gain: JSON medians were 248/165 ms versus 164 ms baseline; prose 255/197 ms versus 165 ms. Long-code TTFT rose to 5,223/4,692 ms from 4,076 ms. The coarse budget policy should remain experimental.

All nine image jobs succeeded: three ComfyUI-only, three with Radiance resident but idle, and three with simultaneous serial LLM requests. The active phase had approximately 99.995% client request overlap for every image. Warm diffusion execution was about 32.5 seconds without active LLM work and 49.4 seconds under active LLM load—approximately 52% slower. Resident-but-idle Radiance was essentially unchanged. These are two warm repeats per profile, not established p95 values. The matched prose-only idle reference completed 19/19 requests at 80.43 tok/s; active coexistence completed 38/38 at 32.92 tok/s, a 59.1% throughput reduction. Median LLM TTFT rose from 619 to 731 ms (+18.1%). All 19 matched request token arrays were identical. Durations and request counts differ, and the reference ran afterward, so this is an exploratory comparison rather than a randomized estimate.

The coexistence result identifies compute contention in the present setup. None of the measured experimental scheduler/fusion paths establishes a fix for that contention; the dedicated budget experiment does not guarantee cross-process fairness. Do not remove the 11 GiB shared headroom based on dedicated throughput results.

## Correctness and measurement limits

The original binary and rebuilt binary with all experimental controls disabled produced matching token arrays on all nine paired baseline requests. This is useful default-path evidence, not exhaustive correctness proof.

The report compares token arrays and output text hashes only for matched request index, prompt hash, temperature and requested output length. Shape changes can alter floating-point reductions and subsequent generated text. A mismatch needs investigation; matching hashes do not validate every cache boundary, cancellation, rollback or grammar condition. Grammar cases report JSON validation separately. Component byte comparisons and synthetic INT4 error measurements are distinct from end-to-end model quality.

Each configuration currently has a small request sample and one ordered run. Nine-request nearest-rank p95 is the maximum. Thermal state, execution shape warmup and run order can dominate small differences; approximately five-percent changes need independent repeats. Profile fences perturb execution. HIP-event component intervals may include CPU launch starvation gaps and exclude other serving costs; do not translate them directly into server speedups.

Client ITL is derived by assigning each emitted token the timestamp of its SSE event. Multiple speculative tokens in one event create zero gaps. It measures client delivery bursts, not the GPU's true per-token timing. Sampled VRAM peaks can miss short transients.

The active ComfyUI suite uses the discovered saved graph with **remote text encoding and local VAE**. The intended fully helper-offloaded VAE mode is not represented by that graph or available node setup and is not measured. The report separates first/cold repeat from subsequent warm repeats and distinguishes resident Radiance memory pressure from simultaneous LLM execution. A service merely being active is not an interference measurement. Diffusion execution includes model loading, remote encoding, sampling, VAE decoding and saving; it is not isolated denoising time.

## Reproduce and inspect

The runner changes local services and executes workloads; use it only on the designated GPU host with both request queues idle. Preserve original settings and check the saved before/after service snapshots.

```bash
python3 experiments/deepinfer/bench.py suite \
  --matrix experiments/deepinfer/config-matrix.json \
  --out experiments/deepinfer/results/config \
  --binary build-deepinfer/bin/radiance \
  --home build-deepinfer/radiance_home

python3 experiments/deepinfer/bench.py suite \
  --matrix experiments/deepinfer/experiment-matrix.json \
  --out experiments/deepinfer/results/experiments \
  --binary build-deepinfer/bin/radiance \
  --home build-deepinfer/radiance_home

python3 experiments/deepinfer/shared_suite.py \
  --out experiments/deepinfer/results/shared-active --repeats 3

python3 experiments/deepinfer/report.py
```

The suite resumes by skipping case directories containing `summary.json`. For an independent rerun, use a new output directory rather than treating an existing summary as a new repetition. Keep dedicated suites sequential. Run the original comparison with its saved binary/invocation rather than assuming a current rebuild represents the original.

Each case saves its exact invocation, experiment environment, binary hash, raw request/token/event records, server log and statistics. See the [scheduler controls](../experiments/deepinfer/scheduler-experiments.md), [draft diagnostics](../experiments/deepinfer/draft-experiments.md), [cost calibration](../experiments/deepinfer/results/prefill-cost-calibration.json), and [validation records](../experiments/deepinfer/results/validation/). The generated report explicitly lists any missing or failed matrix cases. Completed runs have no missing serving summaries. Runner integration failures (empty unload response and persistent 76 MiB runtime allocation) were fixed before resuming; their logs are retained under validation/.
