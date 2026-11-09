# Decode profile experiments

Status: 84-request screen complete; trained baseline and CPU16/trained-head natural-stop runs complete; neural16 and combined confirmations in progress. Defaults unchanged.

Screen: three repetitions per task, roughly 5,000 input tokens, 512 outputs, greedy seed 42/43/44. All measurements verified prefix hits; the DFlash2 window requires partial refill. Rates below are server decode-only medians, not client wall rates.

| Profile | Coding | Reasoning | JSON copy | Source copy | Geomean vs DF8 |
|---|---:|---:|---:|---:|---:|
| df8 | 139.19 | 142.78 | 249.64 | 249.69 | +0.00% |
| df16 | 137.82 | 148.62 | 378.83 | 421.81 | +27.50% |
| df8-serialized | 135.39 | 138.78 | 242.60 | 243.23 | -2.73% |
| df16-serialized | 135.45 | 146.01 | 371.90 | 415.41 | +25.32% |
| ngram8 | 129.97 | 138.69 | 262.13 | 259.91 | -0.22% |
| ngram16 | 133.43 | 138.68 | 425.14 | 397.28 | +26.03% |
| ngram16-df16 | 133.02 | 146.08 | 449.33 | 408.08 | +30.23% |

The 16-row CPU route improves copying substantially and loses a few percent on code/reasoning. The 16-row neural route is competitive and also survives. The 8-row CPU route is inferior to 16-row CPU on coding and copying, with reasoning tied within variation, so it is not repeated in the long confirmation. The serialized control exposes the overhead of the host-first pipeline and larger GDN history.

| N-gram 16 task | CPU accepted output | DFlash accepted output | Direct target output | Rounds using DFlash query |
|---|---:|---:|---:|---:|
| code-cache | 0.39% | 76.56% | 23.05% | 98.32% |
| reason-schedule | 0.00% | 78.52% | 21.48% | 100.00% |
| copy-json | 85.55% | 6.84% | 7.62% | 13.16% |
| copy-code | 83.59% | 8.20% | 8.20% | 14.63% |

Direct target output includes anchor/correction/bonus tokens. All CPU and DFlash proposals are target-verified. DFlash context maintenance still runs on CPU-selected rounds; its query-round share is not its total GPU-time share.

Exact screen token parity versus ordinary DF8:
- df16: 9/12 matched outputs. Differences are retained, not called lossless equivalence.
- df8-serialized: 12/12 matched outputs. Differences are retained, not called lossless equivalence.
- ngram8: 9/12 matched outputs. Differences are retained, not called lossless equivalence.
- ngram16: 9/12 matched outputs. Differences are retained, not called lossless equivalence.

The rejected 32-row CPU smoke generated malformed JSON and 34.26 tok/s. GDN replay factors overlap the fixed 16-token shift marker and overflow the second state slot at that width. Qwen35 now refuses that target capacity before serving. The failed fused-GDN smoke and malformed-output smoke are preserved as `smoke-01` and `smoke-02`; they are not included in valid speed medians.

Validation: config, builder, scheduler, server and architecture host suites passed; both GPU smokes, including their failures, have full source/binary/model pins. The screen summary validates all expected requests and cache hits.

Reproduce a screen using `python3 tools/dflash/launch.py --profile tools/dflash/profiles/decode-df8.json --suite tools/dflash/decode-screen.json --runner build/rebased-gpu/bin/rad-dflash-bench --out FRESH_DIRECTORY`. Substitute the cascade or DF16 profile/suite as documented under `tools/dflash/README.md`. Summarize using `tools/dflash/decode_profile_summary.py`; JSON includes repeat ranges, caches, parity and routes.

Original request, settings table, design rationale, rejection criteria and implementation limits: `docs/DECODE_PROFILE_EXPERIMENTS.md`.
