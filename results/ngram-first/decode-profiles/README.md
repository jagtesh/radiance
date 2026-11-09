# Decode profile experiments

After these benchmarks, the user selected neural DF16 as the saved Swift default.
See [mode switching](../../../docs/SWIFT_DECODE_MODES.md). Statements below about
unchanged defaults describe the benchmark phase.

Complete: 84 short-screen requests and 16 longer-context confirmations. Every measured request had a verified prefix-cache hit. All eight successful isolated server processes exited normally. Production defaults are unchanged. The rejected 32-row smoke is preserved separately.

## Short screen: approximately 5K input, 512 output

Decode-only median tok/s across three greedy repetitions per task. Full repeat ranges, cache counts and parity are in `screen-summary.json`. The profile order rotates within resident cascade groups; distinct neural graphs warm their own caches. This is a four-task fixture, half copying, not a representative estimate for arbitrary workloads.

| Profile | Coding | Reasoning | JSON copy | Source copy |
|---|---:|---:|---:|---:|
| Trained DF8 | 139.19 | 142.78 | 249.64 | 249.69 |
| Neural DF16 (experimental) | 137.82 | 148.62 | 378.83 | 421.81 |
| DF8 serialized control | 135.39 | 138.78 | 242.60 | 243.23 |
| DF16 serialized control | 135.45 | 146.01 | 371.90 | 415.41 |
| CPU8 + trained DF8 | 129.97 | 138.69 | 262.13 | 259.91 |
| CPU16 + trained DF8 | 133.43 | 138.68 | 425.14 | 397.28 |
| CPU16 + neural DF16 | 133.02 | 146.08 | 449.33 | 408.08 |

The combined profile led this screen (30.23% geometric mean over DF8), followed by neural DF16 (27.50%) and CPU16/trained DF8 (26.03%). CPU8 is inferior to CPU16 on coding and copying, with reasoning tied within variation, and was not repeated in confirmation. Serialized controls expose pipeline/history overhead; they are not additional proposed defaults.

## Confirmation: approximately 10K input, no user output cap

One continuation per mode/task, `n_predict=-1`, EOS enabled, server context 32,768. Rates below average the entire decode phase, excluding prefill. This is sustained-duration evidence, not another three-repeat estimate. Code/reason outputs differ across modes, so those rates do not compare identical continuations. Both copy token sequences match the trained baseline exactly in every tested mode.

| Profile | Coding | Reasoning | JSON copy | Source copy |
|---|---:|---:|---:|---:|
| Trained DF8 | 164.66 | 151.84 | 243.76 | 244.70 |
| Neural DF16 (experimental) | 163.79 | 170.07 | 320.51 | 381.28 |
| CPU16 + trained DF8 | 160.54 | 147.89 | 432.32 | 383.99 |
| CPU16 + neural DF16 | 147.63 | 143.79 | 433.55 | 384.52 |

Coding/reasoning output lengths (all natural EOS):

- Trained DF8: 8,870 / 4,850 tokens.
- Neural DF16 (experimental): 9,013 / 6,488 tokens.
- CPU16 + trained DF8: 6,611 / 4,325 tokens.
- CPU16 + neural DF16: 7,793 / 3,542 tokens.

JSON/source copying reached the context limit at 22,781 / 22,879 output tokens in every mode. The literal reference prefixes match, but the model continued beyond the requested two copies. These are valid sustained-speed comparisons of identical token streams; they are not completed-copy quality successes. `quality-copy-check.json` records excess output.

CPU16/trained DF8 retains roughly 77% higher JSON-copy speed and 57% higher source-copy speed than baseline, with coding/reasoning roughly 2.5% slower. The combined profile brings virtually no additional long-copy gain and is slower on code/reasoning. Neural DF16 improves reasoning speed here, but its answers are different and the quality reviewer preferred the baseline reasoning answer. No universal speed/quality winner is established.

## Sustained intervals

Minimum completed nominal 512-token decode interval, client burst-arrival tok/s. The first interval (prefill) and partial tails are excluded. These are not isolated GPU timings; actual burst-aligned spans vary slightly. Full interval distributions and last intervals remain in `confirm-summary.json` and the raw receipts.

| Profile | Coding | Reasoning | JSON copy | Source copy |
|---|---:|---:|---:|---:|
| Trained DF8 | 110.92 | 124.16 | 222.64 | 233.52 |
| Neural DF16 (experimental) | 106.72 | 125.29 | 266.12 | 310.55 |
| CPU16 + trained DF8 | 146.06 | 115.70 | 414.05 | 364.72 |
| CPU16 + neural DF16 | 98.84 | 115.10 | 415.26 | 366.23 |

## Long-run routing shares

| Profile / task | CPU accepted output | DFlash accepted output | Direct target output | Rounds using DFlash query |
|---|---:|---:|---:|---:|
| CPU16 + trained DF8 / code-cache | 6.07% | 74.92% | 19.01% | 94.19% |
| CPU16 + trained DF8 / reason-schedule | 2.22% | 77.11% | 20.67% | 97.42% |
| CPU16 + trained DF8 / copy-json | 92.39% | 1.01% | 6.60% | 2.20% |
| CPU16 + trained DF8 / copy-code | 90.68% | 1.62% | 7.70% | 3.01% |
| CPU16 + neural DF16 / code-cache | 4.40% | 77.11% | 18.49% | 96.04% |
| CPU16 + neural DF16 / reason-schedule | 1.07% | 79.73% | 19.20% | 97.94% |
| CPU16 + neural DF16 / copy-json | 93.27% | 0.14% | 6.58% | 0.20% |
| CPU16 + neural DF16 / copy-code | 90.56% | 1.74% | 7.70% | 1.53% |

Direct target output includes anchor/correction/bonus tokens. Every proposal is target-verified. DFlash2 context maintenance still runs on CPU-selected rounds; the query-round share is not DFlash2's GPU-time share. Prefix hits are partial: its unsnapshotted context window requires a 2,048-token refill. Long-run cache hits were 6,144 or 7,168 tokens; their prefill time is recorded separately.

## Independent quality review

Frozen blind report: `quality-review-blind.md`, SHA256 `9390cd83e2f4f05d99c2c0bb8eeb57f809b1e06c924ca4efa51eb782fcdab07a`. The reviewer did not inspect modes, performance or receipts. Mapping and pair-local results are in `quality-mode-map.json` and `quality-summary.json`.

| Comparison against trained DF8 | Coding preference | Reasoning preference |
|---|---|---|
| CPU16 + trained DF8 | CPU16, limited | Baseline, limited |
| Neural DF16 | Baseline, limited | Baseline, limited |
| CPU16 + neural DF16 | CPU16/neural16, limited | Baseline, limited |

All six differences are material, with opposing defects. Every generated cache implementation and scheduling derivation retains correctness defects. Shared executable checks demonstrate cancellation/admission failures, deadlock, replacement corruption, retention/cleanup defects or invalid schedules depending on the variant. The coordinator independently reran all eight shared-check scripts successfully; success here means reproducing the documented defects, not passing the generated code. Generated self-test counts are preserved but differ in coverage and contain faulty tests, so they are not a common quality score.

## Implementation, limits and validation

- `--draft-ngram-first on --draft-ngram-max 15 --num-speculative-tokens 7` preserves the trained eight-row neural query while allocating sixteen target rows. Completions/chat request `draft_ngram_tokens` selects inherited, neural-only (0), or a CPU limit within startup capacity. Invalid limits are rejected.
- Block-head depth can be below target capacity; serial depth still must match. No ABI layout/version change. Wider-history Qwen profiles use separate GDN convolution/recurrent paths because the fused preload only stores eight history tokens.
- Thirty-two-row CPU verification produced malformed JSON in `smoke-02`. Native GDN replay factors overlap their sixteen-token marker and overflow the second state slot at that width. Qwen35 now refuses capacity above fifteen drafts before serving. `smoke-01` preserves the earlier fused-GDN rejection; neither failed candidate enters the valid medians.
- Config, builder, scheduler, server and architecture host suites passed. The screen/confirmation summarizer validates all expected requests, token counts and cache hits. GPU measurements use the real serving pipeline and retain model, executable, plugin, runner and source pins in each `launch.json`.
- Fixed-seed greedy token parity fails on code/reasoning across experimental modes. Different target row shapes and execution paths can change numerical results; no lossless-quality claim is made. All performance profiles remain opt-in.
- No production service was restarted. Only isolated benchmark children were launched; cleanup and remote/rebase receipts are retained separately.

Reproduction manifests: `tools/dflash/decode-screen*.json`, `decode-confirm*.json` and `profiles/decode-*.json`; launch with `tools/dflash/launch.py` and `build/rebased-gpu/bin/rad-dflash-bench`. The source/request hashes and full outputs are in each run. Use `decode_profile_summary.py --run LABEL=MEASUREMENTS ... --out REPORT.json` to regenerate tables, `quality-copy-check.py` for task-length checks and `quality-shared-checks/README.md` for shared counterexamples. Original request, settings and design rationale: `docs/DECODE_PROFILE_EXPERIMENTS.md`.

Post-benchmark `git fetch origin` and `git rebase origin/main` verified that main already contains the latest remote commit `451b136874084650992668bed9e8662deb58de88`; rebase was a no-op. The GPU returned to 59,912,192 bytes used, with no Radiance processes, benchmark listeners or held experiment lease. Receipts: `validation/rebase.json` and `validation/cleanup.json`.
