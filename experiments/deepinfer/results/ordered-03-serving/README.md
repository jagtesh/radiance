# Ordered serving experiment

Complete: 2/2 matrix cases validated; pending=0, missing=0, failed=0. See [analysis.json](analysis.json) for artifact paths/hashes, individual request checks and exclusions.

Comparison group: `ordered-03`.

| Variant | Valid cases / excluded | Requests | Generation TPS | Total request TPS | Median TTFT ms | Generation / total change |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 1 / 0 | 2 | 152.678 | 140.076 | 609.753 | +0.00% / +0.00% |
| specialized | 1 / 0 | 2 | 152.322 | 139.710 | 613.305 | -0.23% / -0.26% |

`ordered-03-baseline` → `ordered-03-specialized`: exact prompt/token pairs 2/2; matching proposed/accepted draft-count pairs 2/2.

Metrics pool valid complete cases; failed cases are excluded whole and listed explicitly. Generation TPS excludes the first token under the server timing convention. Total TPS uses returned token IDs and client request elapsed time; it does not include model startup. Per-kind metrics and stop types are in JSON. No native component timing, repeat-order assumption, statistical significance or unmeasured workload gain is inferred.

Reproduce: `python3 experiments/deepinfer/ordered_report.py --root <result-directory> --matrix <exact-matrix.json>`. The supplied matrix, report script, raw request JSONL, per-case metadata and binary hashes are retained in analysis. Full arrays remain solely in the hashed raw request files.
