# Ordered native component #02

Timing layout: `production_contiguous_A_K_C_N`; correctness layout: `padded_A_Kplus8_C_Nplus16_with_guards`.

Status: **valid**. Correctness groups: 216/216; records: 8/8. See [analysis.json](analysis.json) for raw-file/source/invocation hashes and complete coverage checks.

Scope: Actual stored FP8 target output-head weights and BF16 scales, synthetic activations; F32 output/row-tail/guard parity..

| M / source rows | Candidate | Timing unit | Baseline µs | Candidate µs | Latency change |
|---:|---|---|---:|---:|---:|
| 1 | aligned | us_per_head | 2040.731 | 2057.835 | +0.84% |
| 1 | aligned_scale_lds | us_per_head | 2040.731 | 2057.834 | +0.84% |
| 1 | scale_lds | us_per_head | 2040.731 | 2041.971 | +0.06% |
| 2 | aligned | us_per_head | 2079.867 | 2084.015 | +0.20% |
| 2 | aligned_scale_lds | us_per_head | 2079.867 | 2084.687 | +0.23% |
| 2 | scale_lds | us_per_head | 2079.867 | 2080.423 | +0.03% |
| 3 | aligned | us_per_head | 2121.379 | 2128.007 | +0.31% |
| 3 | aligned_scale_lds | us_per_head | 2121.379 | 2130.308 | +0.42% |
| 3 | scale_lds | us_per_head | 2121.379 | 2138.144 | +0.79% |
| 4 | aligned | us_per_head | 2133.567 | 2132.280 | -0.06% |
| 4 | aligned_scale_lds | us_per_head | 2133.567 | 2133.645 | +0.00% |
| 4 | scale_lds | us_per_head | 2133.567 | 2151.564 | +0.84% |
| 5 | aligned | us_per_head | 2142.760 | 2143.956 | +0.06% |
| 5 | aligned_scale_lds | us_per_head | 2142.760 | 2144.036 | +0.06% |
| 5 | scale_lds | us_per_head | 2142.760 | 2158.968 | +0.76% |
| 6 | aligned | us_per_head | 2150.448 | 2148.236 | -0.10% |
| 6 | aligned_scale_lds | us_per_head | 2150.448 | 2149.300 | -0.05% |
| 6 | scale_lds | us_per_head | 2150.448 | 2164.748 | +0.66% |
| 7 | aligned | us_per_head | 2152.580 | 2160.240 | +0.36% |
| 7 | aligned_scale_lds | us_per_head | 2152.580 | 2153.227 | +0.03% |
| 7 | scale_lds | us_per_head | 2152.580 | 2166.528 | +0.65% |
| 8 | aligned | us_per_head | 2159.524 | 2170.524 | +0.51% |
| 8 | aligned_scale_lds | us_per_head | 2159.524 | 2156.204 | -0.15% |
| 8 | scale_lds | us_per_head | 2159.524 | 2174.292 | +0.68% |

Negative latency change means faster. These disjoint component results are not whole-model gains and must not be summed. Correctness groups are not individual bytes or end-to-end model evaluations.

Correctness padded rows and timing layout are distinct. Compare serving only against production-contiguous timings; M is speculative tokens, not hosted sessions.


Reproduce with `python3 experiments/deepinfer/ordered_native_report.py --root <ordered-XX-native>`. Native fixtures must be executed separately by the GPU coordinator; this script only reads saved results.
