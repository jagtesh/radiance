# Ordered native component #02

Timing layout: `padded activation/output rows; not production contiguous`; correctness layout: `padded activation/output rows with guards`.

**TIMING SCOPE AUDIT:** Original timings used padded activation/output strides rather than production contiguous A[K]/C[N]. The apparent 12–14% M8 alignment gain is not a production timing proxy and is withdrawn; padded-layout parity/guard correctness remains valid. Correctness coverage remains valid. See [scope-audit.json](scope-audit.json).

Status: **valid**. Correctness groups: 216/216; records: 8/8. See [analysis.json](analysis.json) for raw-file/source/invocation hashes and complete coverage checks.

Scope: Actual stored FP8 target output-head weights and BF16 scales, synthetic activations; F32 output/row-tail/guard parity..

| M / source rows | Candidate | Timing unit | Baseline µs | Candidate µs | Latency change |
|---:|---|---|---:|---:|---:|
| 1 | aligned | us_per_head | 2041.491 | 2056.199 | +0.72% |
| 1 | aligned_scale_lds | us_per_head | 2041.491 | 2057.049 | +0.76% |
| 1 | scale_lds | us_per_head | 2041.491 | 2042.662 | +0.06% |
| 2 | aligned | us_per_head | 2082.161 | 2084.481 | +0.11% |
| 2 | aligned_scale_lds | us_per_head | 2082.161 | 2082.323 | +0.01% |
| 2 | scale_lds | us_per_head | 2082.161 | 2084.825 | +0.13% |
| 3 | aligned | us_per_head | 2184.551 | 2277.785 | +4.27% |
| 3 | aligned_scale_lds | us_per_head | 2184.551 | 2671.991 | +22.31% |
| 3 | scale_lds | us_per_head | 2184.551 | 2621.963 | +20.02% |
| 4 | aligned | us_per_head | 2436.977 | 2484.451 | +1.95% |
| 4 | aligned_scale_lds | us_per_head | 2436.977 | 2849.456 | +16.93% |
| 4 | scale_lds | us_per_head | 2436.977 | 2901.108 | +19.05% |
| 5 | aligned | us_per_head | 2485.333 | 2478.351 | -0.28% |
| 5 | aligned_scale_lds | us_per_head | 2485.333 | 2863.164 | +15.20% |
| 5 | scale_lds | us_per_head | 2485.333 | 2963.497 | +19.24% |
| 6 | aligned | us_per_head | 3419.876 | 3077.678 | -10.01% |
| 6 | aligned_scale_lds | us_per_head | 3419.876 | 3057.162 | -10.61% |
| 6 | scale_lds | us_per_head | 3419.876 | 3201.875 | -6.37% |
| 7 | aligned | us_per_head | 3470.172 | 3101.210 | -10.63% |
| 7 | aligned_scale_lds | us_per_head | 3470.172 | 3074.250 | -11.41% |
| 7 | scale_lds | us_per_head | 3470.172 | 3232.923 | -6.84% |
| 8 | aligned | us_per_head | 3705.554 | 3255.219 | -12.15% |
| 8 | aligned_scale_lds | us_per_head | 3705.554 | 3195.286 | -13.77% |
| 8 | scale_lds | us_per_head | 3705.554 | 3400.732 | -8.23% |

Negative latency change means faster. These disjoint component results are not whole-model gains and must not be summed. Correctness groups are not individual bytes or end-to-end model evaluations.

Correctness padded rows and timing layout are distinct. Compare serving only against production-contiguous timings; M is speculative tokens, not hosted sessions.


Reproduce with `python3 experiments/deepinfer/ordered_native_report.py --root <ordered-XX-native>`. Native fixtures must be executed separately by the GPU coordinator; this script only reads saved results.
