# Ordered native component #01

Status: **valid**. Correctness groups: 224/224; records: 56/56. See [analysis.json](analysis.json) for raw-file/source/invocation hashes and complete coverage checks.

Scope: remaining_projections_without_gate_up.

| M / source rows | Candidate | Timing unit | Baseline µs | Candidate µs | Latency change |
|---:|---|---|---:|---:|---:|
| 1 | lds | us_per_projection | 45.399 | 44.245 | -2.54% |
| 2 | lds | us_per_projection | 45.424 | 45.010 | -0.91% |
| 3 | lds | us_per_projection | 45.725 | 45.332 | -0.86% |
| 4 | lds | us_per_projection | 46.094 | 45.741 | -0.77% |
| 5 | lds | us_per_projection | 46.447 | 46.032 | -0.90% |
| 6 | lds | us_per_projection | 46.736 | 46.613 | -0.26% |
| 7 | lds | us_per_projection | 47.139 | 46.915 | -0.48% |
| 8 | lds | us_per_projection | 47.438 | 47.169 | -0.57% |

Negative latency change means faster. These disjoint component results are not whole-model gains and must not be summed. Correctness groups are not individual bytes or end-to-end model evaluations.

all_weights=false means a bounded distinct-shape sample (requested limit can be8; actual selected count is metadata.weights), not all model projections. Gate/up is excluded.

Selected real weights: 7; all_weights=False; resident selected weight bytes=167165952.

Reproduce with `python3 experiments/deepinfer/ordered_native_report.py --root <ordered-XX-native>`. Native fixtures must be executed separately by the GPU coordinator; this script only reads saved results.
