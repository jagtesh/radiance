# Radiance + Qwen: DeepInfer comparison and optimization investigation

## Current implementation and experiment status

The assessment below records the original source review. For deployed defaults and measured cumulative gains, use [default optimizations](deepinfer-defaults-and-kernel-opportunities.md). The subsequent five kernel investigations completed in order 05 → 01 → 03 → 04 → 02 in commit `0d26ab5`: **none demonstrated a meaningful serving-throughput improvement, and none was promoted**. The [ordered results](rdna4-ordered-kernel-results.md) document corrected route/stride tests, overlap attribution, exact-output validation and retained production defaults. These serial results do not settle concurrent or ComfyUI co-resident performance. Whole-loop GPU replay remains open.

The [recipe audit](swift-recipes-audit.md) confirms the active custom MXFP4/FP8/U2 conversion rules and explains which repository recipes can be adapted. It adds a canonical recipe without changing model weights.

## Assessment

**The strongest opportunities are improving Radiance’s DFlash2 execution and cache reuse, followed by selective kernel porting and workload-specific scheduling.** Radiance already implements many of DeepInfer’s broad ideas; the useful differences appear in the paths this deployment actually exercises.

This assessment inspected DeepInfer at commit [`774ce24`](https://github.com/deepseek-ai/DeepInfer/tree/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01), Radiance at local commit `68b0215`, and the local deployment configuration and logs. This is a source-based assessment; no new benchmarks ran or service settings changed during the review.

CUDA source can be ported through HIP, and **TileLang explicitly supports RDNA4**. DeepInfer’s TileLang kernels therefore deserve practical evaluation. DeepGEMM’s NVIDIA-specific matrix instructions and memory mechanisms require more substantial adaptation. Portability and performance must be established per kernel. [AMD porting guide](https://rocmdocs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html), [TileLang hardware support](https://github.com/tile-ai/tilelang#platform-and-backend-support), [DeepGEMM requirements](https://github.com/deepseek-ai/DeepGEMM#requirements).

## What differs in this deployment

The latest local startup describes one `gfx1201` GPU with approximately 32 GiB VRAM, a dense Qwen hybrid using MXFP4 weights, FP8 attention KV, and DFlash2. It has 64 target layers: 48 Gated DeltaNet layers and 16 full-attention layers. DFlash2 proposes seven tokens in an eight-row block.

The current configuration permits one active sequence, uses a 2,048-token batch budget, and leaves 11 GiB for other GPU work. That reserve supports the ComfyUI arrangement; it is not wasted capacity. It reserves memory capacity, however, rather than isolating either application’s compute or bandwidth. ComfyUI diffusion inference runs alongside Radiance, while ComfyUI LLM/VAE capabilities are offloaded to a helper computer.

| Area | DeepInfer | Radiance in this setup | Implication |
|---|---|---|---|
| Serving scope | Public release provides offline inference; production cache services and load balancers are omitted | HTTP serving, prefix caching, state checkpoints and optional cache tiers already exist | Borrow components rather than replace the server |
| Model architecture | DeepSeek V4.1-Flash, with MoE and specialized attention | Dense Qwen with GDN and GQA | Many DeepSeek-specific kernels do not perform the operations this model needs |
| Speculation | DSpark, learned confidence estimates and variable verification lengths | DFlash2 with seven proposals; existing adaptive policy applies to serial drafters | Verification budgeting is transferable, but confidence estimation needs additional work |
| CPU/GPU overlap | Asynchronous scheduling supports its speculative path | Look-ahead machinery exists, but explicitly excludes block drafters | **The DFlash2 path misses an optimization already available elsewhere in Radiance** |
| Draft cache | Draft features are incorporated into the model execution/cache pipeline | Separate context/query passes; prefix hits back off to rebuild the draft window | Investigate both synchronization and repeated work |
| Low precision | FP4/FP8 computation and specialized KV formats | MXFP4 kernels, FP8 KV and extensive fused operations already exist | Target remaining gaps rather than repeat existing optimizations |

DeepInfer’s published performance uses four SM100 GPUs for prefill and 64 for decode. Those numbers cannot establish a speedup for this single-card deployment. [DeepInfer release scope and benchmarks](https://github.com/deepseek-ai/DeepInfer#readme).

## Ranked investigations

### 1. Extend Radiance’s pipeline to DFlash2

**Priority: high. Benefits: decode latency and aggregate throughput. Effort: substantial.**

This is the clearest execution-path gap:

- `Engine::step_loop()` explicitly excludes `RAD_DRAFT_BLOCK` from pipelining.
- The block drafter runs after the target results have been collected and committed.
- Its proposals are then copied to the host, followed by a stream synchronization.

See [pipeline eligibility](../core/engine.cpp#L413) and [block-draft readback](../core/engine_draft.cpp#L427).

DeepInfer provides a useful reference for launching the next forward pass while processing the preceding result, and for remapping device-resident results when batch membership changes. [Worker pipeline](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/worker/worker.py#L89), [sequence remapping](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/csrc/engine/zos.cpp#L142).

**Experiment:** first measure the gaps around target collection and draft readback. Then extend Radiance’s existing device acceptance/state machinery to the block drafter, keeping proposals on the GPU and allowing the next verification pass to be queued.

This requires handling buffer lifetimes, GDN rollback, cancellation and sequence retirement. Simply removing the eligibility check would be unsafe.

### 2. Skip draft-context computation outside the useful window

**Priority: high. Benefits: long-prompt prefill and time to first token. Effort: moderate.**

DFlash2’s context pass projects target hidden states into its own KV cache. It attends only to a 2,048-token window, yet the current block-context path mirrors every target prefill chunk. Radiance’s own [DFlash2 implementation notes](../arch/common/rad_block_dflash2.h#L105) identify this unnecessary work.

**Experiment:** during prompt ingestion, compute draft-context projections only for positions needed by the first draft query. Continue computing every required target-model layer and token.

Start with the single-sequence case, then introduce explicit source-row mapping for mixed batches. Otherwise, trimming one sequence’s rows can cause another sequence to read the wrong target features.

This borrows DeepInfer’s principle of restricting auxiliary work to the required suffix. It does **not** apply DeepSeek’s approximate 128-token replay to Qwen’s recurrent state. DeepInfer’s replay optimization depends on its model architecture. [Replay design](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/doc/inference_deployment_qa.md#kv-cache-hits-and-recomputation).

### 3. Preserve draft state across prefix-cache hits

**Priority: high for repeated chat/coding turns. Benefits: time to first token. Effort: moderate to substantial.**

Radiance deliberately limits a prefix hit to leave room for reconstructing DFlash2’s window. The scheduler sets a cap at `prompt_length − 2048`, with checkpoint alignment also affecting reuse. [Prefix admission logic](../core/sched/scheduler.cpp#L924).

The latest startup allocates about **20 MiB for one sequence’s draft KV window**. That suggests a potentially attractive trade: retain a relatively small draft snapshot to avoid recomputing a much larger target-model suffix.

**Experiment:** cache the draft window alongside a compatible target prefix/checkpoint. Associate it with the exact token prefix, position, model/drafter identity and rolling-cache origin. Restore only matching snapshots; retain reconstruction as the fallback.

Measure saved target-prefill tokens, restore latency, snapshot memory and eviction behavior. DeepInfer supplies state-cache design ideas, but its public release does not include a complete production prefix-cache service to transplant.

### 4. Separate proposal generation from verification depth

**Priority: medium; strongest potential under concurrency. Benefits: throughput. Effort: moderate initially.**

DeepInfer chooses verification work using expected accepted tokens divided by measured execution cost. Its implementation includes startup performance curves and runtime corrections. These are useful C++ algorithm references. [Verification controller](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/csrc/engine/mtp_varlen.hpp), [performance profiling](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/worker/model_runner.py#L562).

For Radiance, investigate **generating the trained eight-row block but verifying only a profitable prefix**. This avoids coupling every verification-depth change to a different drafter input shape.

Two qualifications matter:

- The current DFlash2 integration does not expose DeepInfer’s learned confidence head. Begin with measured acceptance histories and cost curves; treat learned confidence as a separate model experiment.
- At concurrency one, verification can be mostly weight-bandwidth bound, so fewer rows may save little. DeepInfer itself reports a small loss at its lowest listed concurrency and gains at higher concurrency. Those percentages are not predictions for Radiance. [Upstream results](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/doc/inference_deployment_qa.md#speculative-decoding).

The existing `--draft-window adaptive` option does not implement this for block drafters.

### 5. Port selected sampling and fusion ideas

**Priority: medium, conditional on profiling. Benefits: both operating modes.**

Start with two concrete candidates:

| Candidate | Existing Radiance behavior | Investigation |
|---|---|---|
| Fused sampling | The active sampler issues separate stages. A separate fused sampler already exists in `libr4d`, with different interfaces and supported behavior | Compare the existing fused implementation and DeepInfer’s radix filtering/reduction strategy at Qwen’s 248,320-token vocabulary |
| MXFP4 MLP fusion | The fused gate-up/SwiGLU/quantization path is explicitly unavailable when gate-up weights are MXFP4 | Prototype an RDNA4 MXFP4 variant that avoids the intermediate write and separate launch |

References: [DeepInfer fused sampler](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py), [Radiance MXFP4 fusion exclusion](../arch/common/rad_block_mlp_fp8.h#L123).

Use TileLang’s HIP target for isolated experiments, or port the relevant algorithm into HIP. Integrate winners through Radiance’s existing kernel interface. Preserve its sampling order, grammar handling, penalties and RNG semantics.

General rejection sampling is not automatically an acceptance improvement here: Radiance’s current deterministic draft proposals are a different case from DeepInfer’s sampled proposal distributions.

### 6. Budget prefill by execution time

**Priority: medium. Benefits: concurrent LLM responsiveness and ComfyUI coexistence.**

Radiance already reserves token space for competing work with `--busy-prefill-chunk`. DeepSeek describes a stronger approach: estimate prefill cost from chunk size and existing context, then choose work within a time budget.

**Experiment:** fit a local cost model and choose legal chunk sizes from a small measured set. Maintain separate calibration for shared and LLM-only operation.

Treat this as a design to implement locally: the public scheduler inspected uses token/context limits; the production quadratic time-budget policy described in the deployment document was not found in that implementation. [Production scheduling description](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/doc/inference_deployment_qa.md#data-parallel-load-balancing).

A smaller chunk may improve fairness, but cannot guarantee GPU scheduling fairness between processes. Measure ComfyUI directly.

**Lower-priority research:** FP4 attention KV could reduce long-context memory and bandwidth, but requires Qwen-compatible attention kernels and quality validation. DeepInfer’s cache packing code is a reference, not a complete replacement. Expert parallelism, expert replication and Mega MoE have little immediate relevance to this dense, single-GPU model.

## Benchmark plan and operating profiles

**Execution follow-up:** the [saved experiment results](deepinfer-experiment-results.md) found that the available ComfyUI graph uses remote text encoding with local VAE decoding. Coexistence measurements use that discovered graph; the fully helper-offloaded VAE profile described above remains unmeasured.

Maintain three explicit profiles:

| Profile | Initial configuration | Optimization objective |
|---|---|---|
| **Shared with ComfyUI** | Preserve 11 GiB headroom, one LLM sequence and the helper computer’s existing role | Improve LLM latency while preserving diffusion responsiveness |
| **LLM-only interactive** | ComfyUI temporarily stopped; one sequence; conservative 1 GiB initial headroom | Lowest response latency, including repeated turns |
| **LLM-only throughput** | ComfyUI temporarily stopped; sweep 2, 4, 8 and 16 sequences | Highest useful throughput with the latency tradeoff reported |

For dedicated profiles, test headroom reductions and embedding placement separately. Extra free VRAM does not inherently make single-sequence decoding faster.

The user authorized temporarily stopping ComfyUI for benchmarks and configuration tuning, particularly concurrency tests. Capture the prior service state and restore it after dedicated-GPU runs. The existing `scripts/inference-switch` enforces exclusive service operation, so it must not be used as the mechanism for establishing the shared profile.

Run the investigation in this order:

1. **Establish baselines.** Record model/build identity, effective flags, clocks, memory, draft acceptance, prefix reuse and pipeline counters.
2. **Tune existing configuration.** Sweep concurrency first; then prefill budgets of 512, 1,024 and 2,048 tokens. Test larger chunks with a correspondingly larger checkpoint interval—raising only the token budget can leave actual chunks capped at 2,048.
3. **Measure speculation.** Compare existing legal depths `0, 1, 3, 7`. Label these as drafter-shape experiments; later test verification-only truncation with the eight-row proposal block unchanged.
4. **Prototype the ranked changes independently.** Profile before and after each change, then benchmark without profiling enabled.
5. **Validate finalists under simultaneous ComfyUI inference.** Measure both diffusion execution time and end-to-end completion time, including helper-machine work.

Use fixed code, prose and structured-output workloads; short and long contexts; cold prompts and repeated turns; and mixed arrivals with a long prefill competing against decoding. Record:

- Median/p95 time to first token, inter-token latency and total request time.
- Aggregate output tokens/second and per-request generation rate.
- Accepted tokens per verification step, draft overhead and GPU idle gaps.
- Cache reuse, recomputed tokens, peak VRAM and ComfyUI completion latency.

Warm each execution shape, repeat measurements, and retain raw results. Use full-model runs to confirm kernel improvements: Radiance’s kernel benchmarks explicitly warn that repeatedly reading a small weight matrix can measure cache bandwidth rather than DRAM behavior.

Correctness checks must cover partial/all draft rejection, GDN rollback, window/checkpoint boundaries, mixed sequence lengths, cancellation, EOS, grammar/tool output, and cache eviction/restore. Use numerical and distribution checks where batching changes floating-point reductions; fixed seeds alone do not guarantee identical text.

Keep prototypes opt-in and leave public inference APIs unchanged. Prefer improvements exceeding measurement noise and roughly 5% end-to-end benefit. For the throughput profile, select the lowest concurrency reaching at least 95% of measured peak throughput and report its latency. For shared use, reject candidates that materially worsen ComfyUI’s p95 completion time against the shared baseline.

The first implementation targets should be **unused draft-context work and DFlash2 pipelining**, followed by draft-cache persistence. These have the strongest direct connection to the code this deployment currently runs.
