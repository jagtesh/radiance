# Study of the successful 150+ tok/s runs

The 150+ results were real long generations, not just short smoke tests. Each
of the deployed and BF16 block bundles produced five 4,096-token greedy runs
above 150 tok/s, all on the quorum prompt. Their maxima were 160.846 and
160.880 tok/s. Neither cleared the category-median acceptance target.

The reproducible aggregation is
`experiments/megacapybara/sustained/successful_runs.py`; its pinned input samples
and complete greedy/sampled tables are in
`experiments/megacapybara/results/20261031-successful-serving-study-v1/receipt.json`.

For the BF16 block build, five-repeat greedy medians were:

| Prompt | Decode tok/s | Charged round ms | Committed tokens/round |
| --- | ---: | ---: | ---: |
| Cache | 140.306 | 31.924 | 4.477 |
| File log | 139.656 | 31.933 | 4.457 |
| DAG | 133.977 | 31.930 | 4.276 |
| Quorum | 160.823 | 31.940 | 5.133 |
| Scheduling | 143.741 | 31.930 | 4.587 |
| Causal inference | 132.259 | 31.944 | 4.223 |

The decisive measured distinction is accepted yield. Round durations are nearly
constant across these prompts. At 31.94 ms, the 150 tok/s threshold requires
about 4.79 committed tokens per round. Improving a slow prompt's yield without
increasing round cost is therefore the first investigation. This does not prove
that the drafter can achieve that yield on every prompt.

Within-request arrival rates vary substantially: quorum's middle 512-token
windows reach roughly 220 tok/s while its earlier windows are much slower.
These are client-arrival windows, not separately profiled GPU rates; the first
window includes prefill. The whole 4K median is the appropriate comparison.
No credit is assigned to shortened outputs or different prompts.

Fresh first-rejection diagnostics on the proven BF16 linear path found 1,310
reached disagreements across the six 1K screens. In 1,140 (87.0%), the target
choice was still among the retained 16 candidates. Capture coverage was 100%.
The two full 4K diagnostics reproduced the prior DAG and quorum outputs exactly:
DAG had 651 selector misses among 748 reached disagreements; quorum had 436
among 482. These receipts are under `20261031-proven-linear-acceptance-study-v1`
and `20261031-proven-linear-acceptance-study-long-v1`. Diagnostic timings are
excluded: readback and disabled issue-ahead change round costs.

Membership is an opportunity bound, not an expected gain. It does not tell us the
correct token's rank, how often restricting candidates would discard a currently
accepted token, or what happens after a different proposed prefix. Rank tracing
is the next measurement, before selecting a calibration or branching change.
Historical E4 selector-scale/width claims remain excluded; they are not treated
as evidence for a setting on this current proven path.

Forest expansion is paused as a performance direction. Its implementation and
bounded identity-copy improvement remain experimental and isolated. The faster
original bundles, model, production profile, headroom, and critic reservation
are preserved.

The added diagnostic rank trace now passes the same two 4K token comparisons.
All 748 DAG and 482 quorum first rejections have validated rank records, under
`20261031-proven-linear-rank-study-v1/{attribution.json,rank-summary.json}`.
The ABI-29 study uses the proven BF16 selector projection convention and linear
verification; the traced outputs match the previous ABI-28 BF16 block outputs.
`build-linear-rank-study.py` creates the isolated matching architecture home.

These ranks describe coarse-head and target-head rerank order **before** the
conditional edge selector. They are not conditional proposal ranks. The correct
token's zero-based head ranks 0/1/2 accounted for 66/263/100 DAG failures and
40/209/77 quorum failures. The wrong selected token had head rank at least eight
in only 18 DAG and 11 quorum failures: narrowing to eight candidates can change
only those 29 of 1,230 observed local first-failure choices. This is not an
end-to-end recovery bound; different prefixes change future proposals, and
currently accepted positions could be harmed. It does rule out treating a
blind width reduction as an obvious broadly effective fix.

Conditional score ranks, margins, and accepted-position survival are still
missing. The next study should obtain them on the proven path and evaluate a
frozen policy on held-out prefixes before any throughput promotion. The forest
retrospective is in [radiance-forest-retrospective.md](radiance-forest-retrospective.md).
