# Ordered native component #05

Status: **valid**. Correctness groups: 80/80; records: 1/1. See [analysis.json](analysis.json) for raw-file/source/invocation hashes and complete coverage checks.

Scope: Synthetic RMSNorm+gather versus selected-row fused RMSNorm, output_M=1; source_M is not session concurrency..

| M / source rows | Candidate | Timing unit | Baseline µs | Candidate µs | Latency change |
|---:|---|---|---:|---:|---:|
| 1 | fused | us | 17.894 | 8.791 | -50.87% |
| 2048 | fused | us | 114.802 | 12.819 | -88.83% |
| 256 | fused | us | 22.420 | 12.880 | -42.55% |
| 64 | fused | us | 20.389 | 10.487 | -48.57% |
| 8 | fused | us | 18.084 | 8.784 | -51.43% |

Negative latency change means faster. These disjoint component results are not whole-model gains and must not be summed. Correctness groups are not individual bytes or end-to-end model evaluations.

Norm/gather source rows differ from selected output rows; representative timings select one valid row at width5120. Correctness includes invalid indices, padding and both gain dtypes.


Reproduce with `python3 experiments/deepinfer/ordered_native_report.py --root <ordered-XX-native>`. Native fixtures must be executed separately by the GPU coordinator; this script only reads saved results.
