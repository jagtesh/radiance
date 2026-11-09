# Prompt-length sweep with 2,000 generated tokens

User request:
> Try a 2000 to 10000 token prompt

Output-length correction:
> no, do not restrict the generations to just 512 tokens, thats too little. perhaps 2000 tokens.

This extends the ABI37 R9700 comparison to nominal 2K, 5K and 10K input lengths.
Each of the four earlier workloads (code, reasoning, JSON copying, source copying)
is tested three times at each input length, with 2,000 generated tokens per measured
request. `ignore_eos: true` holds the full output length for throughput measurement;
this is not a completed-answer quality test. A separate 128-token warmup is excluded.
The initial interrupted 512-token attempt is retained under `excluded-512-aborted/`
and excluded from all comparisons.

Both modes use the same rebased engine, Swift MXFP4/DFlash2 model archive, plugins,
FP8 KV, 32K context bound, 2,048-token prefill chunks, one normal request slot and
one unused critic slot, default RAM token embeddings, and no prefix caching. The
GPU is exclusive. The reference material is repeated to grow prompts, so this is a
controlled synthetic length sweep, not a collection of unrelated natural documents.
The tasks/instructions and actual rendered prompt text are retained verbatim in
suite files and each run's `measurements/prompts.json`.

The CPU-first policy still scans at most 4,096 earlier starting positions per lookup;
a 10K prompt does not make it search the entire prompt. Generation throughput counts
all committed output tokens over full speculative rounds. Client throughput also
includes prefill. Client TTFT and server prompt timing are reported separately.

Both matched runs completed: 72 measured requests, 144,000 generated tokens, every
request exactly 2,000 tokens. Shared engine/model/plugin/runner hashes match; both
servers drained and exited normally. The GPU returned to about 57 MiB used. See
`matched-artifacts.json` and `output-validation.json`.

No output contains token 248046 (the served archive's EOS/EOT) or source-config end
token 248044. Thus forcing the cap did not actually extend any output past these
end tokens. Every mode/workload/length generated identical token IDs across all
three greedy repeats; repeats measure timing stability, not independent quality
samples.

## Median results

TTFT is client time to first token. Generation rates cover full speculative rounds;
end-to-end change includes prefill. Rates comparing different outputs are marked
FAIL and do not isolate routing overhead or establish a quality-preserving speedup.

| Workload | Prompt tokens | DFlash2 tok/s | Cascade tok/s | Generation change | End-to-end change | TTFT ms, base / cascade | Exact parity |
|---|---:|---:|---:|---:|---:|---:|---|

| code-cache | 1950 | 147.59 | 147.78 | +0.13% | +0.08% | 561 / 566 | FAIL |
| reason-schedule | 1915 | 131.49 | 125.40 | -4.64% | -4.49% | 558 / 562 | FAIL |
| copy-json | 1927 | 254.50 | 265.56 | +4.35% | +3.99% | 559 / 563 | pass |
| copy-code | 1933 | 253.44 | 265.56 | +4.78% | +4.40% | 561 / 564 | pass |
| code-cache | 4920 | 159.31 | 149.57 | -6.12% | -5.56% | 1445 / 1451 | FAIL |
| reason-schedule | 4905 | 140.29 | 136.00 | -3.06% | -2.82% | 1442 / 1448 | FAIL |
| copy-json | 4903 | 253.07 | 263.95 | +4.30% | +3.55% | 1441 / 1448 | pass |
| copy-code | 4897 | 252.10 | 263.84 | +4.65% | +3.85% | 1441 / 1447 | pass |
| code-cache | 9980 | 161.31 | 152.94 | -5.19% | -4.26% | 2989 / 2997 | FAIL |
| reason-schedule | 9965 | 131.93 | 141.60 | +7.33% | +6.01% | 2984 / 2995 | FAIL |
| copy-json | 9987 | 249.69 | 261.93 | +4.90% | +3.44% | 2981 / 2991 | pass |
| copy-code | 9889 | 249.78 | 261.52 | +4.70% | +3.30% | 2978 / 2987 | pass |

Both copy workloads match all 2,000 output token IDs at every length and repeat.
Their generation gains range from 4.30% to 4.90%, and their end-to-end gains range
from 3.30% to 4.40%. Prefill grows from about 0.56 s at 2K to 1.44 s at 5K and
2.98–3.00 s at 10K. The cascade adds only a few milliseconds to these TTFT medians.
Code and reasoning fail exact parity at all three input lengths; their timing
changes compare different continuations. No universal speedup or lossless claim
is established. This is a short single-stream greedy screen; concurrency, diverse
natural prompts, sampled distributions and completed-answer quality remain separate.

| Divergent workload | First differing output token, zero-based |
|---|---:|
| code-cache, ~2000 prompt tokens | 343 |
| code-cache, ~5000 prompt tokens | 187 |
| code-cache, ~10000 prompt tokens | 682 |
| reason-schedule, ~2000 prompt tokens | 1361 |
| reason-schedule, ~5000 prompt tokens | 447 |
| reason-schedule, ~10000 prompt tokens | 442 |

## Reproduction

```sh
python3 tools/dflash/ngram_compare.py \
  results/ngram-first/prompt-sweep/baseline/measurements \
  results/ngram-first/prompt-sweep/cascade/measurements \
  --out /tmp/ngram-first-prompt-sweep.json
```

The isolated launch profiles and suites are in this directory. They use the native
`build/rebased-gpu/bin/rad-dflash-bench` runner; the runner supports per-workload
`prompt_tokens` and optional `ignore_eos` (default false for earlier suites).

## Independent quality review

A separate subagent reviews the six distinct divergent code/reasoning pairs with
random A/B mode labels. Mode mapping is withheld until the blind report is frozen.
All six use the first greedy repeat, which has the same token IDs as later repeats.
The exact task, instruction, repeated reference block and full 2,000-token outputs
are retained in `quality-input/`. Copying needs no A/B quality preference because
its outputs are identical. The blind report was frozen before unblinding; its SHA256 is recorded in `quality-summary.json`.


The independent [blind review](quality-review-blind.md) found material correctness
changes, with mixed direction:

| Pair | Preferred mode | Assessment |
|---|---|---|
| Code, ~2K prompt | Cascade | Material: baseline abandons implementation for placeholders and repeated promises. Cascade makes progress but its visible loader deadlocks. |
| Code, ~5K prompt | Cascade | Material: baseline calls unsupported `Task.set_result/set_exception`, never resolves its shared future, and fails cancellation isolation. Cascade's waiter design is better, but incomplete. |
| Code, ~10K prompt | Inconclusive | Both release the semaphore while the owned loader is still running after waiter cancellation; each has additional admission/recheck defects. |
| Reasoning, ~2K prompt | Baseline, limited | Better resource/machine bounds and no visible unsound job-symmetry rule; neither visible solver is correct. |
| Reasoning, ~5K prompt | Cascade, limited | Explicitly allows deliberate idling, but state/event arithmetic and pruning remain unsafe. |
| Reasoning, ~10K prompt | Inconclusive | Cascade gives inadmissible bounds; baseline gives a broken event loop and excludes needed deliberate idling. |

The tally is three cascade preferences, one baseline preference and two inconclusive
pairs, across only **two task families** at three input lengths. This does not
establish a statistical quality advantage or equivalent quality. Neither mode
produced an acceptable complete cache implementation or a proven exact scheduling
solver in the visible prefixes. Missing endings/examples/tests are treated as
truncation limitations; existing concrete bugs and degeneration are assessable.
The copy workloads are exactly identical between modes.

The reviewer executed only a small standard-library counterexample/API check,
not the generated cache implementations. The coordinator re-ran that unchanged
[check script](quality-check.py); results are in `quality-check-output.txt`.
For example, a→c→d with durations 1,1,10, plus independent b of duration10 and
exclusive b/c resource, admits makespan12 by initially idling the second machine.
A non-delay restriction forces21. This disproves the relevant mandatory-only
idling rule. The report carefully distinguishes variants whose idle branching
is ambiguous or explicitly permits gaps.

The [unblinding map](quality-mode-map.json), frozen blind report, original A/B
inputs, and [structured verdicts](quality-summary.json) are retained. Quality
screening does not repair the unresolved token-parity differences, so CPU-first
routing remains experimental and off by default.

## CPU-first routing and token provenance

The policy tries bounded CPU lookup first. It runs the DFlash2 query when lookup
is declined (no usable match, insufficient expected yield, cooldown or budget).
A selected CPU proposal is target-verified. Rejection emits the target correction;
it does not rerun DFlash2 for the same round. Later rounds may use neural fallback.
The target still runs on GPU for every proposal, and the DFlash2 context pass is
retained even when its neural query is skipped.

These are measured cascade counters, summed over three requests (6,000 output
tokens per row). Accepted DFlash2 tokens = total accepted drafts minus accepted
CPU drafts. Direct target tokens = all output minus both accepted-draft counts;
these include the initial token, corrections and bonus tokens. DFlash2 query share
is neural query selections / (neural + CPU selections), not a token percentage or
a GPU-time percentage. All counters exclude warmup via per-request metric deltas.

| Prompt target | Workload | N-gram output | DFlash2 output | Direct target output | DFlash2 query share |
|---|---|---:|---:|---:|---:|
| ~2000 | code-cache | 0.85% | 78.05% | 21.10% | 97.64% |
| ~2000 | reason-schedule | 0.30% | 74.80% | 24.90% | 99.60% |
| ~2000 | copy-json | 81.10% | 5.95% | 12.95% | 6.59% |
| ~2000 | copy-code | 73.15% | 14.00% | 12.85% | 15.62% |
| ~5000 | code-cache | 1.20% | 78.10% | 20.70% | 97.12% |
| ~5000 | reason-schedule | 0.15% | 76.95% | 22.90% | 99.34% |
| ~5000 | copy-json | 81.10% | 5.95% | 12.95% | 6.59% |
| ~5000 | copy-code | 73.15% | 14.00% | 12.85% | 15.62% |
| ~10000 | code-cache | 2.30% | 77.60% | 20.10% | 97.27% |
| ~10000 | reason-schedule | 0.90% | 77.35% | 21.75% | 97.47% |
| ~10000 | copy-json | 81.10% | 5.95% | 12.95% | 6.59% |
| ~10000 | copy-code | 73.15% | 14.00% | 12.85% | 15.62% |

Copy route shares are identical across lengths: JSON accepts 1,622 CPU, 119 neural
and 259 direct-target tokens per request; source accepts 1,463 CPU, 280 neural and 257
direct-target tokens. Every CPU draft token in these copy cases was accepted.
See `route-shares.json` for counts and unrounded percentages.
