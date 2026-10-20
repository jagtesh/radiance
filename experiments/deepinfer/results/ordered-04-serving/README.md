# Ordered serving experiment

Complete: 3/3 matrix cases validated; pending=0, missing=0, failed=0. See [analysis.json](analysis.json) for artifact paths/hashes, individual request checks and exclusions.

Comparison group: `ordered-04`.

| Variant | Valid cases / excluded | Requests | Generation TPS | Total request TPS | Median TTFT ms | Generation / total change |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 1 / 0 | 2 | 152.619 | 140.026 | 609.483 | +0.00% / +0.00% |
| cached-store | 1 / 0 | 2 | 151.395 | 138.963 | 611.515 | -0.80% / -0.76% |
| nt-store | 1 / 0 | 2 | 152.399 | 139.740 | 615.181 | -0.14% / -0.20% |

`ordered-04-baseline` → `ordered-04-cached-store`: exact prompt/token pairs 2/2; matching proposed/accepted draft-count pairs 2/2.
`ordered-04-baseline` → `ordered-04-nt-store`: exact prompt/token pairs 2/2; matching proposed/accepted draft-count pairs 2/2.

Metrics pool valid complete cases; failed cases are excluded whole and listed explicitly. Generation TPS excludes the first token under the server timing convention. Total TPS uses returned token IDs and client request elapsed time; it does not include model startup. Per-kind metrics and stop types are in JSON. No native component timing, repeat-order assumption, statistical significance or unmeasured workload gain is inferred.

Reproduce: `python3 experiments/deepinfer/ordered_report.py --root <result-directory> --matrix <exact-matrix.json>`. The supplied matrix, report script, raw request JSONL, per-case metadata and binary hashes are retained in analysis. Full arrays remain solely in the hashed raw request files.
