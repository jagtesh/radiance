# What modchip suggests for target verification

Source inspection on 2026-11-09: modchip commit
`a9635a566f8b205487d67f695bc57654507f41ab`; Radiance inspected at `124a7526`.
This is an implementation comparison, not a reproduced modchip benchmark or a
measured Radiance optimization. Source URLs and hashes are retained in
`results/ngram-first/modchip-verification/sources.json`.

User question:
> perhaps the better question then is how can we speed up target verficiation - can we learn anything from modchip?

## Source-backed findings

| Technique | What the inspected modchip code does | Relationship to Radiance | Status here |
|---|---|---|---|
| Reuse decoded weights across token columns | Adds `_1x8`, `_1x4`, `_1x3`, `_1x2` dot kernels and dispatch/tiling for quantized matrix multiplication | GPU MXFP4 narrow-row kernels already reuse weight fragments across rows. The relevant question is actual dispatch and achieved bandwidth at verification shapes, not whether batching exists | Existing mechanism; further gains unmeasured |
| Spend verification on reliable prefixes | N-gram code uses accepted/refuted history, multiple context orders and confidence checks to decide which continuations to extend | Current CPU-first policy has one acceptance EWMA/cooldown, an eight-token match and a seven-token proposal cap inherited from the neural head | More selective/per-depth routing is a candidate, not tested |
| Avoid unnecessary state restoration | DeepSeek patch makes restoration conditional on a real rollback and limits saved history planes to the current token span | Swift uses Qwen GDN recurrent state, not DeepSeek CSA/HCA or Nemotron Mamba. Its state recovery is a separate device path and must be timed/validated independently | Audit candidate; no demonstrated local redundant restore |
| CPU cache/SIMD tuning | Register/L1/L2 tiling and AVX-512 paths target RAM-resident CPU weights | AVX instructions and CPU cache dimensions do not transplant into HIP; the locality/weight-reuse principle does | Not a direct kernel port |
| Expert/channel/rank reduction | Optional expert dropping, gate-first row skipping and low-rank approximations reduce target work | These alter the target calculation; MoE expert dropping is also inapplicable to the measured dense-FFN `qwen35` model | Separate approximate-model experiments, not exact verification acceleration |

The modchip matrix-multiply implementations are in the
[pinned patch](https://github.com/synchopate/llama-modchip/blob/a9635a566f8b205487d67f695bc57654507f41ab/patches/deepseek-v4-flash-fractal-256k.patch)
(`ggml_vec_dot_iq1_s_q8_K_1x8`, dispatch in `ggml-cpu.c`). The same patch's
`llama-kv-cache-dsv4.cpp` changes contain conditional restoration/history handling.
Accepted/refuted histories are implemented in
[`rc_stockfish.h`](https://github.com/synchopate/llama-modchip/blob/a9635a566f8b205487d67f695bc57654507f41ab/speculative/cpp/rc_stockfish.h)
and used by
[`ngram-map.cpp`](https://github.com/synchopate/llama-modchip/blob/a9635a566f8b205487d67f695bc57654507f41ab/speculative/cpp/ngram-map.cpp).
These source mechanisms do not establish the README's numerical speedup claims.

## The strongest local experiment to test

Test larger **CPU n-gram verification windows** when measured acceptance is high,
independently of DFlash2's fixed block size. Candidate target batch widths are 8,
16 and 32 rows, including the anchor/bonus position as required by the verifier.
The goal is more accepted output per expensive target pass, not simply more drafts.

There is a concrete hardware reason to investigate this: in
`libr4d/r4d_gemm_mxfp4a8_gemv.hip`, K divisible by 128 selects a 16-row WMMA tile;
up to eight active rows leave part of that tile unused. The kernel supports more
rows and reuses the weight fragments, but that does **not** mean a whole-model
16-row verify costs the same as eight rows. Attention, GDN state history, scratch,
sampling, context maintenance and rejection waste can all increase.

The measured copy requests accepted every CPU draft token. Code/reasoning did
not: the route report shows much weaker CPU acceptance. Longer windows should be
earned by recent per-depth acceptance/cost evidence, with short proposals or neural
fallback on weak text. Modchip's CPU-MoE empirical cost coefficients cannot be
transferred to this GPU/dense model.

This is not a command-line-only experiment: target speculation capacity and state
history must be separated from the neural head's seven-draft declaration. Larger
CPU verification must not make the eight-token DFlash2 query run at an untrained
shape. Buffer bounds, context-page reservations, GDN rejection recovery and mixed
CPU/neural transitions need validation.

## Profiling and validation order

1. Attribute GPU time to target projections/FFN, attention, GDN, LM head/sampling,
   state handling and DFlash2 context/query passes. Record CPU lookup and waits
   separately. Host enqueue timers are not GPU execution timers, and overlapping
   stage times must not be summed as wall time.
2. Trace real kernel dispatch for the production MXFP4 layouts at each verify width.
   The existing narrow-row kernel already implements the central weight-reuse idea;
   a generic large-prefill GEMM win is not evidence of a small-verify win.
3. Compare full-round time and committed output tokens, including rejection and
   context updates: throughput = emitted tokens / full critical-path time. More
   accepted tokens at higher total cost can still lose.
4. Test fixed teacher-forced prefixes and rejection recovery first. Resolve or bound
   the existing target token-parity differences before claiming lossless behavior.
   Then rerun the 2K/5K/10K prompt, 2,000-output-token screen and quality checks.

The current host-first cascade explicitly disables issue-ahead and waits on rank
streams (`core/engine.cpp`). Removing that synchronization is another possible
end-to-end gain, but it does not make the target arithmetic cheaper and should be
measured separately from verification-kernel improvements.

No engine defaults or kernels were changed by this inspection. All proposed speedups
remain pending/not tested.
