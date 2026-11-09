# Decode verification experiments

## Request and decision record

User request, verbatim:

> Fantastic, run experiments on possible configurations. To speed things up, let's attempt 512 tokens output with only 5000 token context. Run the tests such that KV cache can be used to speed up prefills across all tests, we only testing decode speeds right now. We an reject the cases with the worst outcome by significant marging, then rerun the test for the remaining ones with no output limit and even higher context possibly to confirm?
>
> I think you'll have to implement everything in the engine to test this, and add api options to switch between the different test profiles (that is just one way to do it, you can follow a better path).

Additional instruction, verbatim:

> Also remember this strategy for when we optimizing decode speeds, or doing so is sufficient by itself.

Original thinking: the existing MXFP4 narrow-row kernel reuses weights across a
16-row tile, so more useful verification rows might amortize weight traffic. That
is a hypothesis about full speculative-round throughput, not a claim that doubling
rows has no cost. Attention, recurrent state, rejected work and DFlash2 context
maintenance remain on the critical path. CPU n-gram proposals and neural block
length must be independently controlled. Inspection also found that DFlash2 already
permits alternative power-of-two query lengths, with a warning about acceptance
away from the checkpoint's trained eight rows.

## Settings and controls

| Profile | Target capacity, drafts | CPU lookup limit, drafts | DFlash2 query rows | Pipeline |
|---|---:|---:|---:|---|
| df8 | 7 | disabled | 8, trained | ordinary |
| df16 | 15 | disabled | 16, experimental | ordinary |
| df32 | 31 | disabled | 32 | rejected: unsafe GDN factor capacity |
| df8-serialized | 15 | disabled per request | 8, trained | host-first serialized |
| ngram8 | 15 | 7 | 8, trained | host-first serialized |
| ngram16 | 15 | 15 | 8, trained | host-first serialized |
| df16-serialized | 15 | disabled per request | 16, experimental | host-first serialized |
| ngram16-df16 | 15 | 15 | 16, experimental | host-first serialized |
| ngram32 | 31 | 31 | 8, trained | rejected: corrupted smoke output |

The three viable host-first profiles share one process and prefix cache. The ordinary controls need
separate processes because they declare different neural graphs; each warms and
verifies reuse of its own cache before measurements. KV cannot be transferred
between those processes. Compare the ordinary and serialized controls to expose
serialization/history overhead rather than attributing it to CPU lookup.

All profiles retain the same Swift MXFP4 target, FP8 KV, 6,272 MiB GPU headroom,
one normal request and one reserved critic slot. Context capacity is 32,768.
Screen inputs target 5,000 tokens within the runner's 256-token size band;
outputs are 512 tokens with EOS ignored for a fixed length. There are three
repetitions of coding, reasoning, JSON copy and source copy. Each exact prompt is
warmed immediately before its profile group. Profile order rotates across repeats.
The runner fails the run if a measured request reports `cache_n == 0`.
`generation_tps` is the server's committed decode rate; prompt time, cache hits,
wall time, routes and outputs are separate raw fields.

Configuration/API:

- `--draft-ngram-first on --draft-ngram-max 15 --num-speculative-tokens 7`
  allocates target history for 15 drafts while preserving a seven-draft neural head.
  The experimental extra CPU capacity requires the fixed draft-window policy.
- Completions/chat request `draft_ngram_tokens`: -1 inherits deployment, 0 selects neural only,
  3 through startup capacity bounds the CPU proposal. Out-of-capacity values fail
  validation. This changes routing, not cached target weights or committed KV.
- Runner `decode_profiles` is a list of `{name, draft_ngram_tokens}`.
  `cache_prompt` and `require_cache_hit` enable and check prefix reuse.
- Runner `output_tokens: -1` requests natural stopping without a user output cap.
  The server context limit and transport watchdog still apply; report those stops
  distinctly from EOS. An uncapped request is not proof of a completed answer.

## Screening and confirmation rules

Check failures, missing cache hits, invalid counts and state errors first. Preserve
all receipts, including failed experiments. Do not call exact output equivalence
when tokens differ: the earlier FP8 speculative path already produced differences.
Report parity and perform completed-answer quality checks independently of speed.

Reject a profile provisionally when its geometric mean across the four workload
medians is at least 10% below control, or a workload is at least 20% slower, with
repeat ranges supporting the regression. A mixed result may justify a workload
specific survivor rather than a universal default. Borderline changes within
variation remain inconclusive. Never promote on a 512-token screen alone.

Confirm promising configurations against controls using higher prompt contexts
and natural stopping with no user output cap. Report actual output length,
stop reason, sustained decode intervals and quality. Keep defaults unchanged until
these measurements justify a choice.

## Status

Complete: 84 cached short-screen requests and 16 uncapped 10K-context confirmations. Detailed measured tables, routing, interval behavior and independent quality findings are in `results/ngram-first/decode-profiles/README.md`. Gains are workload dependent; code/reasoning token parity and generated-answer correctness do not qualify a universal default.

### First GPU finding

`smoke-01` failed in the fused GDN convolution/recurrent kernel: its register
preload accepts a deployment history of at most eight tokens, even for a shorter
step. The architecture now uses the existing separate convolution and recurrent
paths whenever target history exceeds seven drafts. This changes the wide-profile
cost and is included in the comparison; it is not an assumed free capacity gain.
The failed receipt is retained.

### Thirty-two-row correctness rejection

`smoke-02` completed all requests and verified cache reuse, but the 32-row CPU
profile generated malformed JSON and collapsed to 34.26 tok/s. Inspection found
that the GDN anchor kernel places its shift marker after sixteen tokens of replay
factors, and its second state slot has only one 128x128 matrix per head. Thirty-two
tokens overlap the marker and exceed that slot. The Qwen35 architecture now refuses
target capacity above fifteen drafts at declare, before serving. The safe repeated
screen uses target capacity fifteen, not thirty-one. Wider generic scheduler arrays
are not evidence that this native state representation supports wider target rows.

Prefix reuse is partial by design: this checkpoint's DFlash2 window is not in the
state snapshot, so the scheduler recomputes the last 2,048 prompt tokens. Cache hits
are recorded, not described as zero-prefill runs. Decode timing excludes that refill.

### Implementation checkpoint

`d30fe8c3` adds independent CPU verification capacity, request profiles and the
cached-prefix/natural-stop runner. Four core host suites passed (config, builder,
scheduler and server); the architecture suite also passed with the wider-history
kernel dispatch and unsafe-capacity refusal checks. Validation receipts are under
`results/ngram-first/decode-profiles/validation/`.

The ordinary eight-row control completed three repeats for all four workloads.
Its cache hits were 2,048 tokens; the remaining prompt includes DFlash2 refill.
At this checkpoint the viable cascade and sixteen-row neural screens were in progress. Confirmation
manifests retain the same four tasks at approximately 10,000 prompt tokens,
`n_predict=-1`, EOS enabled, one repetition, and a 32,768-token server context.
These runs will distinguish natural stopping from context exhaustion and retain
full generated text for review.

### First confirmation

The trained control and trained-head/16-row CPU cascade completed all four 10K
requests with no user output cap. Coding and reasoning ended at EOS; both copy
tasks exhausted the 32K context. The CPU route retained exact token parity on
those long copies, but both modes continued past the requested two copies. These
are sustained decode measurements, not completed-copy quality successes. Code and
reasoning changed materially and are under independent blinded review.

The 16-row neural head is also a survivor: the screen gives a 27.50% workload
geomean increase over trained DF8 (versus 26.03% for CPU16/trained-head). A combined
CPU16/neural16 configuration was then screened and both neural survivors completed
the same natural-stop confirmation. None is promoted to a default.
