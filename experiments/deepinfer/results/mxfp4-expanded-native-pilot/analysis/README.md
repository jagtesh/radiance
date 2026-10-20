# Expanded native MXFP4 measurements

Complete and valid: **True**. Validated parity comparisons: 432 / 432.

| M | Scope | Baseline us | Old fused us | Dual fused us | Old paired change | Dual paired change |
|---:|---|---:|---:|---:|---:|---:|
| 1 | gate_up_through_quant | 166.324 | 166.669 | 164.180 | 0.207% | -1.289% |
| 1 | gate_up_through_down | 255.678 | 257.093 | 252.827 | 0.554% | -1.115% |
| 2 | gate_up_through_quant | 166.398 | 166.625 | 163.838 | 0.136% | -1.538% |
| 2 | gate_up_through_down | 256.656 | 258.602 | 253.918 | 0.758% | -1.067% |
| 3 | gate_up_through_quant | 167.393 | 166.931 | 163.789 | -0.276% | -2.153% |
| 3 | gate_up_through_down | 259.056 | 259.167 | 255.167 | 0.043% | -1.501% |
| 4 | gate_up_through_quant | 167.702 | 167.440 | 164.291 | -0.156% | -2.034% |
| 4 | gate_up_through_down | 259.916 | 260.642 | 257.276 | 0.280% | -1.016% |
| 5 | gate_up_through_quant | 167.307 | 167.620 | 164.365 | 0.187% | -1.759% |
| 5 | gate_up_through_down | 261.211 | 263.265 | 258.540 | 0.786% | -1.023% |
| 6 | gate_up_through_quant | 168.807 | 168.049 | 165.227 | -0.449% | -2.121% |
| 6 | gate_up_through_down | 264.451 | 264.669 | 259.747 | 0.082% | -1.779% |
| 7 | gate_up_through_quant | 169.785 | 168.453 | 164.693 | -0.784% | -2.999% |
| 7 | gate_up_through_down | 266.709 | 265.102 | 261.222 | -0.602% | -2.057% |
| 8 | gate_up_through_quant | 169.322 | 167.847 | 164.267 | -0.871% | -2.986% |
| 8 | gate_up_through_down | 266.851 | 267.658 | 262.694 | 0.302% | -1.558% |

Negative paired latency change means faster. Each percentage is the median of matched within-repeat candidate/baseline ratios, not a ratio of unrelated best runs.

Repeat 0: valid=True; weight bytes=1278802944; order=['baseline', 'fused', 'fused_dual'].

Limitations:

- Parity count denotes layer/row-count/pattern/variant comparisons, each checking FP8 codes, F32 scales and final BF16 down outputs; it is not a count of individual bytes.
- Timings use real weights and synthetic activations; input normalization/quantization, residual folding and full model scheduling are outside timed regions.
- The expanded69-layer footprint includes64 target and5 draft weights; prior4-layer results have a different cache/weight-order/workload context. Differences do not isolate the cause of a speedup.
- Results are component timing, not hosting TPS or significance evidence. Missing or failed data is invalid, never a successful optimization.
