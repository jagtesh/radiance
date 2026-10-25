# Sampler, proposal transport, native tracing and MXFP4 results

Historical Radiance 1.3 measurements and experiment controls. The 1.12 rebase
retains reviewed production features and replaces or archives other paths; see
[the feature audit](RADIANCE-REBASE.md). These results do not validate the new engine, and
old experiment environment switches are not supported 1.12 ablations.

The GPU snapshot cache is committed and deployed (`0a225f7`; service runtime paths `a463f1f`). Default sampler temperature/mask fusion and identity-temperature omission are committed and deployed (`5f4c32b`). Device proposal transport, native tracing and MXFP4 fusion are experimental and disabled by default. Both production services were restored after every dedicated GPU phase.

All serving comparisons use one hosted conversation on the RDNA4 R9700, TP1, FP8 KV, configured context 114656 and 11264 MiB reserve. M=8 means eight speculative token positions, not eight hosted conversations. These are small exploratory ABBA comparisons, not production significance/p95 estimates.

| Opportunity | Measurement | Decision |
|---|---|---|
| Default sampler temperature/mask fusion | Controlled native masked-chain improvement roughly 2–8%; full model plain 141.072→140.997 tok/s, grammar 39.273→39.308 tok/s | Enabled; small component benefit, no meaningful model TPS claim |
| Prepared top-k fusion | Initial apparent gain disappeared with measurement-order control | Research only, off by default |
| Device proposal transport | Generation+0.743% greedy 8K,+0.678% greedy 32K,+0.765% stochastic 8K; request-total+0.225%,-0.035%,+0.437% | Small measured candidate improvement; remains experimental |
| MXFP4 gate/up+SwiGLU+quant fusion | Corrected native M8 full MLP latency−1.94%; model TPS −0.277% M1, −0.170% speculative M8 | No demonstrated model gain; remains experimental |
| Wider loop replay | Separate native pass tapes remain; device proposal handoff removes one specific readback/wait | Full combined-loop replay has not been implemented |

Sampler validation: 28/28 serving requests, 14/14 matched outputs exact; returned numeric probability arrays match for both temperature-last requests (256 token entries / 1,280 alternatives). Native fixture 48 edge configurations across three controlled-order repeats passed. [Sampler report](../experiments/deepinfer/results/sampler-promotion-final/README.md).

Proposal validation: 30/30 cases, 46/46 requests; 23/23 matched outputs exact including diagnostics, natural EOS and budgets 1/2/7/8/9/16. Five actual HTTP disconnects were observed by the server; all five immediate recovery requests reproduced the saved 128-token baseline. GPU query execution at the precise disconnect moment was not proven; scheduler/native fixtures separately cover pending ownership. [Proposal report](../experiments/deepinfer/results/device-proposals/README.md), [cancellation validation](../experiments/deepinfer/results/device-proposals-cancellation/validation.json).

MXFP4 validation: 864 production-metadata layer/shape/pattern comparisons passed across three timing orders. All 36 serving requests passed, 16/16 paired unprofiled outputs exact; both operation profiles prove the fused kernel executed. Row tiles 4/2 and cached-load alternatives regressed and were rejected. [Final MXFP4 report](../experiments/deepinfer/results/mxfp4-production-abi-analysis/README.md).

## Timeline evidence and next priorities

The native completion tracer passed fresh/replay/event-lifetime and deliberate-overflow fixtures. Both inference captures have complete selected coverage: 3376/3388 dispatches, 3348 replayed each, zero lost/pending/failed timestamps. Median query-completion→next-target-start fell 0.375165→0.020560ms. This supports the proposal transport mechanism; only trace-OFF comparisons establish throughput gains. Completion signals/timestamp harvesting perturb execution, and unobserved intervals are not evidence of physical GPU idle.

MXFP4 dominates captured matrix work. Next investigate actual MXFP4 weight/operator shapes and bandwidth/tiling, followed by BF16 projections/LM head and GDN recurrent-state traffic. Removing gated activation kernels alone has limited headroom. [Kernel attribution](../experiments/deepinfer/results/device-proposals/kernel-attribution.md) contains actual durations, variants and limitations.

Combined target/sampler/query replay needs device-maintained RNG positions, acceptance/stop state, committed KV cursors and guarded shape/checkpoint boundaries. The smallest further experiment is stable-shape target→sampler→device-acceptance replay while retaining the final host readback/commit; it is not part of these validated implementations. [Transport design and boundaries](../experiments/deepinfer/device-proposals.md).

## Invalid attempts retained

The initial proposal run silently fell back because inactive default DRY separators were incorrectly excluded. Route auditing exposed this; eligibility was corrected before final measurements. Reload-per-case valid comparisons remain separate from the final grouped ABBA protocol.

The first MXFP4 serving attempt exposed a fixture blind spot: production preserves declared logical metadata for compressed reference weights, while the original fixture used stored metadata. Kernel/schema/fixture now reproduce production ABI and band-M dispatch. The old serving run also exposed a runner bug that counted native SSE error/empty-final responses as success. The runner now rejects these; eight mocked-stream regression tests pass. Both invalid attempts are retained in clearly marked `*-superseded-*` directories and excluded from final results.

Raw requests, invocation/binary/plugin hashes, logs, telemetry, trace JSON, native fixtures and failed attempts are saved under `experiments/deepinfer/results/`. Selected reports/measurements and runner sources are committed explicitly; raw binaries/model files and unrelated local changes are excluded.

## Validation and commits

Source commits: sampler `5f4c32b`; experimental transport/tracing/MXFP4 `4ca32ac`. Final checks: 41 core/server checks, eight benchmark-stream regression tests, native tracer replay/event and overflow fixtures, 864 corrected MXFP4 parity comparisons, all final serving cases, and two deployed production smoke requests passed. An optional out-of-tree rebuild accidentally included by the broad CTest range was deliberately interrupted after the selected checks completed. [Saved validation](../experiments/deepinfer/results/final-validation/checks.json).
