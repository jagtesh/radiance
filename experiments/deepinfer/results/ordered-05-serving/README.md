# Ordered serving experiment

Complete: 2/2 matrix cases validated; pending=0, missing=0, failed=0. See [analysis.json](analysis.json) for artifact paths/hashes, individual request checks and exclusions.

**EXCLUDED as optimized serving evidence: optimized route did not execute.** Raw request metrics and parity below are preserved only as an audit; they do not measure the intended optimization.

mtp_num_hidden_layers=1 metadata incorrectly disabled the route while DFlash suppressed actual MTP declaration. Native component parity remains valid.

Replacement: ../ordered-05-routed-serving

Comparison group: `ordered-05`.

| Variant | Valid cases / excluded | Requests | Generation TPS | Total request TPS | Median TTFT ms | Generation / total change |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 1 / 0 | 2 | 109.669 | 71.927 | 2457.781 | excluded: inactive route |
| fused | 1 / 0 | 2 | 109.673 | 71.775 | 2473.213 | excluded: inactive route |

`ordered-05-baseline` → `ordered-05-fused`: exact prompt/token pairs 2/2; matching proposed/accepted draft-count pairs 2/2.

Metrics pool valid complete cases; failed cases are excluded whole and listed explicitly. Generation TPS excludes the first token under the server timing convention. Total TPS uses returned token IDs and client request elapsed time; it does not include model startup. Per-kind metrics and stop types are in JSON. No native component timing, repeat-order assumption, statistical significance or unmeasured workload gain is inferred.

Reproduce: `python3 experiments/deepinfer/ordered_report.py --root <result-directory> --matrix <exact-matrix.json>`. The supplied matrix, report script, raw request JSONL, per-case metadata and binary hashes are retained in analysis. Full arrays remain solely in the hashed raw request files.
