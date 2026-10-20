# Ordered native component #03

Status: **valid**. Correctness groups: 1440/1440; records: 10/10. See [analysis.json](analysis.json) for raw-file/source/invocation hashes and complete coverage checks.

Scope: actual_side_weights_synthetic_bf16_activations.

| M / source rows | Candidate | Timing unit | Baseline µs | Candidate µs | Latency change |
|---:|---|---|---:|---:|---:|
| 1 | specialized | us_per_layer | 6.537 | 5.425 | -17.02% |
| 2 | specialized | us_per_layer | 5.712 | 5.153 | -9.79% |
| 3 | specialized | us_per_layer | 5.703 | 5.115 | -10.30% |
| 4 | specialized | us_per_layer | 5.701 | 5.150 | -9.67% |
| 5 | specialized | us_per_layer | 5.763 | 5.228 | -9.29% |
| 6 | specialized | us_per_layer | 5.805 | 5.265 | -9.30% |
| 7 | specialized | us_per_layer | 5.859 | 5.310 | -9.37% |
| 8 | specialized | us_per_layer | 5.933 | 5.385 | -9.24% |

Negative latency change means faster. These disjoint component results are not whole-model gains and must not be summed. Correctness groups are not individual bytes or end-to-end model evaluations.

M9 and16 check unchanged fallback correctness only; specialization timings cover M1..8. Reported selected layers do not prove all-layer coverage.


Reproduce with `python3 experiments/deepinfer/ordered_native_report.py --root <ordered-XX-native>`. Native fixtures must be executed separately by the GPU coordinator; this script only reads saved results.
