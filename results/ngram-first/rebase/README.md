# Rebase and validation, 2026-11-09

Rebased all 96 local commits onto `451b136874084650992668bed9e8662deb58de88`
(Radiance 1.17.0, ABI 37). Original tip: `backup/ngram-first-pre-rebase-20261109`.
Upstream native sampler, drafter tree, device bookkeeping and kernel implementations
supersede the older local versions; deployment files, experiment sources and raw
receipts remain in the branch. `conflict-resolutions.jsonl` records the native-file
choices made while replaying historical optimization commits.

Active CPU-first routing, critic admission, strict tools, Glimmer support and runtime
memory controls are retained. The cascade uses upstream's shared eight-candidate
coupling state and refuses native tree heads and standalone `--spec-ngram`.

Fresh host build: `build/rebased-validation`, Release, HIP off, FFmpeg off.
All 11 selected C++ suites passed: 932 cases / 1,804,246 checks. The 36 existing
Python memory-budget, critic and preview-search tests passed with the existing
context-spanning virtualenv (which supplies aiohttp). See `host-final.log`,
`host-validation.json` and `python-tests.log`.

Resolved validation failures: the plain BF16 drafter fixture no longer claims FP8
quantization; admin authority tests set upstream's `raw_peer` socket field; coupling
fixtures use upstream's eight-candidate law. Memory tests need `radtest_rows` built
alongside the targeted binaries. Historical old-interface forest scheduler tests
are archived in `experiments/megacapybara/legacy-scheduler-tests.cpp`; upstream's
native tree scheduler tests remain active.

ABI30 throughput measurements live under `../gpu/` and do not establish ABI37
performance. The separate fresh GPU build is `build/rebased-gpu` (ROCm 10 compiler,
gfx1201, Release). Its matched GPU validation is recorded here separately.

## Matched ABI37 GPU screen

Exclusive R9700, same Swift MXFP4/DFlash2 model archive, FP8 KV, 8K context,
one normal request slot and an unused critic reservation, no prefix cache.
Three greedy repeats of each workload, about 2K prompt tokens and 512 output tokens.
Every request reached its output cap. Shared engine, model and plugin SHA256s match
(`matched-artifacts.json`); native events, token IDs, configuration, process maps and
VRAM samples are retained in each run. Median rates cover full generation rounds.

| Workload | DFlash2 tok/s | Cascade tok/s | Change | Token parity |
|---|---:|---:|---:|---|
| code-cache | 178.09 | 168.83 | -5.20% | FAIL |
| copy-code | 251.21 | 263.57 | +4.92% | pass |
| copy-json | 255.25 | 266.14 | +4.27% | pass |
| reason-schedule | 159.20 | 155.65 | -2.23% | pass |

End-to-end client rates including prefill changed by -4.48% on code, -2.16% on
reasoning, +3.17% on JSON copying and +3.60% on source copying. Copy workloads
accepted every CPU proposal token: JSON 1,230/1,230 over 183 verifies; source
1,104/1,104 over 165 verifies. Code accepted 6/63 over nine verifies and reasoning
3/21 over three verifies. All figures sum the three requests for that workload.

Exact greedy parity remains unqualified: the code workload first differs at token
343 in every repeat. Its timing compares different continuations after that point,
so the -5.20% is an observed request rate, not an isolated routing overhead estimate.
No post-rebase plain-decoding control was run. The earlier ABI30 plain control
cannot establish the cause of ABI37 divergence. Copying and reasoning match all
512 token IDs in every pair. Keep the feature opt-in; no universal speedup or
lossless GPU claim is supported. These short screens do not qualify sustained
performance, concurrency, long contexts or sampled distributions.

Reproduce the matched comparison:

```sh
python3 tools/dflash/ngram_compare.py \
  results/ngram-first/rebase/baseline-abi37/measurements \
  results/ngram-first/rebase/cascade-abi37/measurements \
  --out /tmp/ngram-first-abi37-comparison.json
```

## Sampled-coupling handoff smoke check

With `--draft-coupling on` and temperature 0.7, one code and one JSON-copy request
both reached 512 tokens. JSON copying exercised 61 CPU proposals and five neural
fallback rows, accepting all 410 CPU draft tokens. Code used 120 neural rows and
selected no CPU proposals. The server reported `spechub_mtp_couple_verify` on
`domain device`; see `coupled-smoke.json` and the raw `coupled-smoke-abi37/` receipts.
This is functional handoff evidence only, not a sampled-distribution or throughput
qualification. All isolated benchmark servers drained and exited after their runs.
