# Pre-rebase exclusive-R9700 benchmark, 2026-11-09

The current engine (`e8329132` source lineage, ABI 30) was measured before rebasing.
All runs use the same executable and SHA-pinned native-main ABI-30 kernel and
architecture plugins, Swift MXFP4/DFlash2 archive, 8K context, FP8 KV, one normal
request slot plus an unused critic reservation, and no prefix caching. Token
embeddings retain the engine's default RAM placement. The GPU was exclusively
available after stopping the idle context-spanning speech test (no connected
clients). Only isolated benchmark servers were launched and stopped.

Four workloads, three greedy repeats each, 512 output tokens per request, roughly
2K prompt tokens, thinking disabled, and a 128-token warmup. Every measured request
reached its cap. These are short single-stream screens, not a sustained throughput,
sampled-distribution, completed-answer, long-context or concurrency qualification.

| Workload | DFlash2 tok/s | CPU-first + DFlash2 tok/s | Change | Exact token IDs |
|---|---:|---:|---:|---|
| Code cache | 158.41 | 155.09 | -2.09% | differs at token 124, all repeats |
| Scheduling reasoning | 141.67 | 138.59 | -2.17% | matches, all repeats |
| JSON copying | 251.99 | 261.79 | +3.89% | matches, all repeats |
| Source copying | 247.91 | 259.06 | +4.50% | matches, all repeats |

Values are medians of reported full generation rates, including the full speculative
rounds. Client end-to-end rates, including prefill, changed by -1.03%, -1.15%, +4.10%
and +4.55% respectively. Raw events, committed token IDs, timings, route counters,
process maps, configuration, hashes and VRAM telemetry are retained in each run.

CPU routing was exercised: across three JSON requests, 183 lookup proposals had
1,230/1,230 draft tokens accepted; source copying had 165 proposals and 1,104/1,104
accepted tokens. Code had six proposals and 12/42 accepted tokens. Reasoning had
no CPU proposals. Thus the copy gains reflect skipped neural queries, while the
ordinary workloads pay the serialized host path without enough useful lookup.
Metrics are whole-request snapshots; they are not isolated device-stage timings.

Exact greedy parity is **not qualified**. The plain no-speculation control generated
37.94 tok/s on the code task. DFlash2-only first differs from that control at token
124; the cascade first differs at token 256. This bounds the observation: divergence
already occurs between the existing speculative path and plain decoding. Different
FP8 batch shapes are a plausible explanation, but the root cause is not established
by this control, and it does not prove the cascade distribution-preserving on GPU.

Keep the cascade opt-in. The screen supports a modest copy-workload benefit, not a
general speedup. Performance must be remeasured for any materially changed rebased
engine; these receipts pin the pre-rebase artifacts.

`baseline-smoke` is excluded: the old harness tried 128 reference copies while sizing
a prompt and exceeded the 8K context. The runner now doubles from a small prompt and
supports `enable_thinking` in the suite. It remains true by default for older suites.
The plain control is also excluded from the matched baseline/cascade medians.

Reproduce the comparison from saved receipts:

```sh
python3 tools/dflash/ngram_compare.py \
  results/ngram-first/gpu/baseline-01/measurements \
  results/ngram-first/gpu/cascade-01/measurements \
  --out /tmp/ngram-first-comparison.json
```
