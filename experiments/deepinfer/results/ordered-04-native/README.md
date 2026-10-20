# Ordered native component #04

Status: **valid**. Correctness groups: 768/768; records: 1/1. See [analysis.json](analysis.json) for raw-file/source/invocation hashes and complete coverage checks.

Scope: synthetic_actual_shape_C1_anchor_conv_norm_quant.

| M / source rows | Candidate | Timing unit | Baseline µs | Candidate µs | Latency change |
|---:|---|---|---:|---:|---:|
| 8 | store_nt_1 | us_per_layer | 54.829 | 55.809 | +1.79% |
| 8 | store_nt_2 | us_per_layer | 54.829 | 54.548 | -0.51% |

Negative latency change means faster. These disjoint component results are not whole-model gains and must not be summed. Correctness groups are not individual bytes or end-to-end model evaluations.

Synthetic state at actual C1 shape; M=8 is query tokens, not eight hosted sessions. Following GEMM/cache and page-moving callers are outside fixture.


Reproduce with `python3 experiments/deepinfer/ordered_native_report.py --root <ordered-XX-native>`. Native fixtures must be executed separately by the GPU coordinator; this script only reads saved results.
