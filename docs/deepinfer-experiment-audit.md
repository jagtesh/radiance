# DeepInfer experiment efficacy audit and corrected work

The first suite established configuration tradeoffs and several small ablations. It did **not** establish that DeepInfer's principal transferable techniques are ineffective on RDNA4. Coverage was overstated: pipeline integration, exact draft-state restoration, full sampling fusion and MXFP4 GEMM fusion were not implemented. Several negative results were overgeneralized from narrower substitutes.

The user clarified that eight streams are not viable on this single 32 GiB card once usable context and KV headroom are preserved. Follow-up experiments target **one active sequence, the existing 11 GiB headroom, and realistic long contexts**. High-concurrency synthetic capacity figures are not deployment recommendations.

## Reassessment of every opportunity

| Opportunity | What actually ran | Defensible conclusion | Gap to cover |
|---|---|---|---|
| Configuration/concurrency | Short finite synthetic request bursts, increasingly many active sequences | More batching increased throughput at a substantial latency and memory cost | Preserve context capacity and shared reserve. Optimize the real one-stream operating point. |
| DFlash pipelining | Fenced stage instrumentation only | Approximately 4.07 ms auxiliary driver time in a diagnostic run; no pipeline benefit measured | Native unfenced timeline, target-integrated context, then device-resident proposal/metadata plumbing. |
| Context trimming | Conservative removal of entire obsolete context passes | Mechanism worked: 69% fewer projected rows. This path is a small prefill cost; no substantial serving gain demonstrated | Low priority for further trimming. Distinguish eliminating work from changing execution dependencies. |
| Prefix draft cache | Disable target-prefix backoff, without restoring draft state | Large positive TTFT signal, but slower generation and unresolved output differences | Capture and restore the actual draft window at the compatible target checkpoint. |
| Adaptive verification | One global fixed prefix cap for every sequence | Fixed truncation did not improve the tested mixed-request throughput | Measure actual execution-shape costs; use acceptance history/confidence and preserve full proposal geometry. |
| Sampling fusion | Fuse only temperature and mask; top-k/filtering/pick remain separate | Small HIP component improvement, inconclusive serving result | Prove native execution, measure complete sampling chain, port the relevant mechanism. |
| MXFP4 fusion | Time an existing activation kernel on synthetic buffers | Cost opportunity only | No fused MXFP4 GEMM existed in these tests. Requires real weights, split-K/quantization-aware implementation. |
| Low-bit KV | Synthetic signed INT4 packing and reconstruction | Storage fixture only | Not FP4, real Qwen K/V, attention execution, or quality validation. |
| Time-budgeted prefill | Average per-token calibration, independent per-chunk cap | Those particular caps worsened tested throughput | Incremental whole-step cost, chunk-efficiency curves, fixed arrival replay and existing-client stalls. |
| ComfyUI coexistence | Actual remote-text/local-VAE workflow, idle and active Radiance | Real compute contention observed; idle residency nearly neutral | Small samples, no p95 claim; does not test intended remote-VAE setup or a fairness fix. |

## Useful findings recovered from raw measurements

Across eight warm prefix-hit requests, median TTFT fell **688.14 → 49.24 ms**, saving **638.90 ms (92.84%)**. Target tokens recomputed fell **2,062 → 14**. But 128-token generation rose **1.718 → 3.404 seconds**, and request latency **2.407 → 3.454 seconds**. A 2,048-token missing draft window cannot rebuild during a 128-token response. Residual drafts are prompt-lookup fallback, not evidence that DFlash is restored.

This is a strong motivation for exact draft snapshots. Combining low TTFT with the baseline generation time gives an *unmeasured optimistic arithmetic estimate* of 1.767 seconds before restoration overhead. It is not a speedup result. Eight warm output pairs differ; correctness needs explicit numerical/cache-state investigation. A roughly 48-token latency crossover for no-refill is also only an extrapolation, warranting a real short-output test.

Acceptance is heterogeneous even in the synthetic workload. At concurrency eight, full-depth verified-token acceptance was **31.35% code, 66.63% JSON, 100% prose**. A single global prefix cap cannot exploit that variation. Those workloads are repetitive raw completions, not representative chat/tool sessions; production acceptance needs a better corpus.

Only **18.4%** of the full-depth concurrency-eight scheduler wall time was classified as pure decode; **27 steps were mixed prefill/decode**. At one sequence, pure decode represented **57.4%** of the baseline time; at 32K prompts, **9.6%**. Mixed time is not all prefill, but these are clearly not isolated steady-state decode measurements.

Offline values and the reproducible script: [reanalysis.json](../experiments/deepinfer/results/audit/reanalysis.json), [audit.py](../experiments/deepinfer/audit.py).

## RDNA4-specific corrections

The serving logs identify the **AQL backend**. [Its implementation](../core/device/aql.cpp#L1) intercepts HIP launches and writes native queue packets. The component benchmark used ordinary HIP launch/event loops, without that interception. Its single-row identity kernel took approximately 16.4 microseconds, close to the entire fused measurement. Host submission or queue gaps therefore dominate those component numbers; they do not establish native serving savings.

The [MXFP4 decode kernel](../libr4d/r4d_gemm_mxfp4a8_decode.hip#L535) groups M into 16-row tiles. If selected, single-sequence verification shapes M=1/2/4/8 occupy the same tile. Fewer logical verification rows need not reduce matrix work proportionally. Recurrent GDN and attention still have varying costs; actual dispatches must be observed rather than assuming all work is padded away.

The upstream [sampling implementation](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py) covers normalization, radix filtering, sampling and rejection-related operations over two launches. It explicitly selects CUDA and uses PDL coordination. Our temperature/mask kernel did not reproduce it. Porting must adapt the synchronization, layout and sampling contract rather than merely change a target string. No DeepInfer kernel was actually ported and timed in the first suite.

TileLang [lists RDNA4 support](https://github.com/tile-ai/tilelang#platform-and-backend-support), and AMD documents [CUDA source porting through HIP](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html). This justifies practical porting work, not an assumption of binary compatibility or a guaranteed performance gain. The host has hipcc and rocprofv3 under `/opt/rocm/core-10.0/bin/`; TileLang is absent from system Python. A HIP API trace alone may miss native AQL dispatches; trace completeness must be verified.

## More faithful implementation references

DeepInfer's [DFlash context update](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/models/mtp/dflash.py#L180) runs within target forward, before acceptance. Rejected suffix positions are overwritten by the later draft pass. Radiance documents the same positional overwrite invariant but launches context as a separate post-commit pass. Moving that update inside target execution is a smaller, more direct prototype than implementing full speculative look-ahead at once. Scratch/logit liveness, KV write bounds, watermarks and cancellation still need validation.

The [DFlash graph runner](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/worker/dflash_cuda_graph_runner.py), [metadata-copy helper](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/layers/tilelang_ops/dflash_copy.py), and [GPU proposal pool](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/layers/mtp_info_pool.py) identify execution-boundary and device-state ideas. Radiance already records passes: the missing experiment is wider replay with stable device data, not simply adding graphs. Its deterministic proposals do not require transplanting a vocabulary-sized probability pool.

DeepInfer's [verification controller](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/csrc/engine/mtp_varlen.hpp#L135) combines measured shape cost with acceptance estimates. Radiance's global cap does neither. Confidence-head weights are model-specific; a compatible history-based predictor is a separate first experiment. Do not select using future acceptance outcomes and present that as a deployable controller.

## Corrected protocol

1. Keep one active sequence and 11 GiB reserve. Save admitted context/KV capacity and peak VRAM, not only throughput. ComfyUI is stopped for dedicated runs; original services are restored afterward.
2. Prove experimental path invocation using counters/recorded dispatches. Collect native per-stage costs separately from unprofiled serving measurements. Verify that any external profiler sees AQL queues.
3. Use 8K/32K contexts and at least 1K generated tokens for steady decode. Report prefill, generation and total time separately. Add representative chat/code/tool prompts and natural EOS runs beside fixed-length controls.
4. Repeat matched baseline/variant runs in alternating order. Keep same request counts/prompts; report per-workload behavior and between-run variance. Do not treat nine-request p95 or a single sub-percent difference as conclusive.
5. Restore an aligned draft snapshot, with bounded storage, model/prefix identity, ring origin, watermark and checkpoint alignment. Test misses, eviction, cancellation and fallback. An end-of-request draft window is not necessarily the state of the cached target checkpoint.
6. Prototype context-in-target execution independently from snapshots and broader look-ahead. Compare emitted tokens and teacher-forced logits; investigate differences rather than attributing them automatically to floating-point behavior.
7. Build an incremental prefill cost table over actual context and legal chunk sizes; test one established decoding request interrupted by a controlled long prefill only where that operating mode fits the agreed memory budget. A per-chunk cap is not a cross-process fairness policy.

The first suite's raw data remains unchanged. Follow-up implementation and measurement records will be kept separately so audit findings are not confused with new benchmark outcomes.

## Follow-up execution

The [corrected results](deepinfer-followup-results.md) and [per-case measurements](../experiments/deepinfer/results/followup/README.md) now cover 39 C1 serving cases: repeated and growing prefixes, checkpoint advancement, eviction, 8K/32K context integration, real chat templates, corrected sampler profiles, and a 1K-output verification-depth sweep with a true drafter-off control. Native sampler replay is recorded separately. All preserve the requested 11 GiB headroom and configured context.

These close specific implementation and measurement gaps, not every architectural opportunity. Full device-resident block look-ahead, a learned/history-based adaptive controller, fused MXFP4 GEMM, real low-bit attention/KV quality, teacher-forced cross-shape numerical analysis, and a cross-process fairness policy remain unimplemented. The verification sweep exposed output differences that require investigation before changing production verification geometry. Shared-load and external-timeline records are linked from the corrected results as they are validated.
