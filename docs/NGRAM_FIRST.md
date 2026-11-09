# CPU prompt lookup before the block drafter

`--draft-ngram-first on` enables an experimental sequential cascade for a linear block
head such as DFlash2. It is off by default. It requires at least three speculative
tokens in both the configured window and the declared head. Serial MTP heads and
tree heads and standalone `--spec-ngram` are refused rather than silently serving another policy.

The target stays on its configured device. After its output has been read back and
committed, the scheduler searches the committed prompt and output on CPU. A selected
lookup supplies the next target verification's tokens and skips that sequence's
neural query. Other sequences in the batch use the ordinary block query. Every row
still runs the block head's context projection, including CPU-selected rows, so
falling back later does not encounter a hole in DFlash2's context cache.

## Routing policy

The lookup uses an exact eight-token suffix and scans at most 4,096 earlier starting
positions in the same request, most recent first. It needs at least three proposed
tokens. Conflicting matches shorten the proposal to their common continuation; fewer
than three tokens falls back to the head. Work is bounded and lookup allocates no
storage or neural weights. There is no external corpus, cross-request history,
Stockfish search, learned selector, or claim of parity with llama-modchip's drafter.

A per-request acceptance estimate starts at 0.8 and moves one quarter of the way toward
accepted/drafted after each CPU proposal is verified. Selection requires length times
that estimate to reach two. An acceptance below three tokens, or an estimate below
0.6, backs off for eight eligible lookup opportunities; afterward the prior resets
so a new matching continuation can be probed. These are conservative routing
heuristics, not a calibrated probability model or a measured optimal cost policy.

Lookup proposals retain their provenance through planning and commit. Their outcomes
feed the CPU policy, not the adaptive neural-depth estimates. The permissive legacy
prompt-lookup fallback is disabled in this mode so it cannot bypass the CPU gate.
Lookup and neural tokens both pass the existing target verifier. Old DFlash2 coupling
receipts are cleared before the next proposal is bound: CPU tokens have no neural Q,
while fallback rows receive freshly bound neural receipts. Normal request eligibility,
context limits and output limits still apply.

## Pipeline cost and validation boundary

The existing block path enqueues drafting and potentially the next target step before
the current step commits. CPU-first routing deliberately disables issue-ahead and
waits for the committed suffix before drafting. It also waits for the drafter before
publishing proposals. A lookup miss therefore pays the host gap as well as normal
neural drafting. This initial implementation favors a clear correctness boundary;
fewer neural queries alone do not demonstrate a throughput improvement.

The option is exposed in `/server_info` as `draft_ngram_first`. Prometheus counters:

- `radiance:ngram_first_lookups_total`: eligible CPU lookup attempts, including cooldown.
- `radiance:ngram_first_selected_total`: CPU proposals selected, not completed verifies.
- `radiance:ngram_first_gpu_rows_total`: fallback neural query rows selected (host tests
  also count these logically selected rows).
- `radiance:ngram_first_verifies_total`: target verifies of CPU proposals that committed.
- `radiance:ngram_first_drafted_total` and `radiance:ngram_first_accepted_total`: proposed
  and accepted CPU tokens from those verifies.

For a staged launch, add `--draft-ngram-first on` to an otherwise identical linear
DFlash2 launch. Keep the default `off` launch as the baseline. Do not change an active
service to run this experiment. Compare identical model/quantization, context, token
budget, sampling and concurrency on repetitive code/JSON, copying, novel prose, and
mixed requests. Measure emitted tokens over full wall time, plus decode time, route
counts and CPU proposal acceptance. At greedy temperature compare output token IDs;
for sampling compare distributions rather than requiring identical seeded text across
coupled and uncoupled proposal laws. GPU numerical differences between batch shapes
must be investigated separately from routing correctness.

Host policy, scheduling, coupling-transition and configuration tests are included.
An exclusive R9700 screen is recorded in [the GPU receipts](../results/ngram-first/gpu/README.md):
copy tasks improved about 4%, while code/reasoning slowed about 2%. Exact greedy
parity failed on the code task, including between the existing baseline and plain
decoding, so GPU parity remains unqualified. These are pre-rebase, short single-stream
results; sampled behavior, sustained performance and co-residency remain pending.
The feature stays off by default. No Radiance production service was restarted;
the idle speech-test GPU holder was stopped with authorization for exclusive use.

## Upstream rebase

The pre-rebase GPU measurements use ABI 30. The branch was subsequently rebased onto
`451b136874084650992668bed9e8662deb58de88` (Radiance 1.17.0, ABI 37).
The original tip is retained at `backup/ngram-first-pre-rebase-20261109`.
The CPU cascade uses upstream's unified `set_mtp_couple` state; clearing and rebinding
follows the same CPU/neural provenance rule. Upstream's indexed standalone lookup and
native tree implementation are retained. The cascade currently accepts linear block
heads only. Historical forest scheduler tests are archived under experiments because
their old interface was replaced by upstream's native tree tests.

The original throughput figures do not establish performance of the rebased binary.
Post-rebase validation is recorded separately under `results/ngram-first/rebase/`.

The fresh ABI37 GPU rerun is recorded in
[the rebase validation receipts](../results/ngram-first/rebase/README.md).
JSON/source copying gained 4.27%/4.92% in generation rate, reasoning slowed 2.23%,
and code slowed 5.20% with different continuations after token 343. Copying and
reasoning matched all token IDs; code parity remains unresolved. A separate
sampled-coupling smoke check exercised CPU/neural handoff with the device verifier.
The rebased host suites passed 932 cases / 1,804,246 checks plus 36 Python tests.

A follow-up [2K–10K prompt / 2,000-output-token sweep](../results/ngram-first/prompt-sweep/README.md)
completed 72 requests (144,000 generated tokens), three repeats per workload/length.
Copy tasks retained exact parity and gained 4.30–4.90% in generation throughput.
Code and reasoning differed at every length; longer output exposed reasoning
mismatches beyond the earlier 512-token screen. An independent blinded review of
the six distinct divergent pairs found material, mixed quality changes: three
cascade preferences, one baseline preference and two inconclusive comparisons,
with serious correctness defects or incomplete evidence in both modes. These
small, truncated samples do not establish quality equivalence or a general winner.
