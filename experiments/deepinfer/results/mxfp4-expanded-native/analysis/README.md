# Expanded native MXFP4 measurements

Complete and valid: **True**. Validated parity comparisons: 9936 / 9936.

| M | Scope | Baseline us | Old fused us | Dual fused us | Old paired change | Dual paired change |
|---:|---|---:|---:|---:|---:|---:|
| 1 | gate_up_through_quant | 166.326 | 175.705 | 171.866 | 5.631% | 3.331% |
| 1 | gate_up_through_down | 246.005 | 245.407 | 244.515 | -0.232% | -0.564% |
| 2 | gate_up_through_quant | 163.114 | 163.068 | 162.501 | 0.022% | -0.363% |
| 2 | gate_up_through_down | 248.803 | 246.757 | 246.266 | -0.769% | -0.995% |
| 3 | gate_up_through_quant | 163.927 | 163.326 | 162.616 | -0.322% | -0.711% |
| 3 | gate_up_through_down | 250.999 | 248.312 | 247.894 | -1.047% | -1.209% |
| 4 | gate_up_through_quant | 164.840 | 163.308 | 162.551 | -0.829% | -1.320% |
| 4 | gate_up_through_down | 252.582 | 249.526 | 249.108 | -1.243% | -1.392% |
| 5 | gate_up_through_quant | 165.580 | 163.712 | 162.806 | -1.004% | -1.642% |
| 5 | gate_up_through_down | 253.983 | 250.988 | 250.611 | -1.207% | -1.369% |
| 6 | gate_up_through_quant | 166.335 | 163.828 | 162.956 | -1.399% | -1.939% |
| 6 | gate_up_through_down | 255.543 | 252.105 | 251.744 | -1.331% | -1.473% |
| 7 | gate_up_through_quant | 166.968 | 164.093 | 162.938 | -1.662% | -2.331% |
| 7 | gate_up_through_down | 256.864 | 253.328 | 253.249 | -1.394% | -1.425% |
| 8 | gate_up_through_quant | 167.529 | 164.151 | 163.164 | -1.915% | -2.630% |
| 8 | gate_up_through_down | 258.514 | 254.797 | 254.655 | -1.438% | -1.493% |

Negative paired latency change means faster. Each percentage is the median of matched within-repeat candidate/baseline ratios, not a ratio of unrelated best runs.

Repeat 0: valid=True; weight bytes=9804155904; order=['baseline', 'fused', 'fused_dual'].

Repeat 1: valid=True; weight bytes=9804155904; order=['fused_dual', 'fused', 'baseline'].

Repeat 2: valid=True; weight bytes=9804155904; order=['fused', 'fused_dual', 'baseline'].

Prior four-layer context (different weight footprint and modes/order):

| M | Scope | Prior baseline / old fused us | Expanded baseline / old fused us |
|---:|---|---:|---:|
| 1 | gate_up_through_quant | 165.784 / 166.940 | 166.326 / 175.705 |
| 1 | gate_up_through_down | 248.177 / 248.053 | 246.005 / 245.407 |
| 2 | gate_up_through_quant | 166.216 / 166.956 | 163.114 / 163.068 |
| 2 | gate_up_through_down | 250.024 / 249.169 | 248.803 / 246.757 |
| 4 | gate_up_through_quant | 167.696 / 167.220 | 164.840 / 163.308 |
| 4 | gate_up_through_down | 245.531 / 243.509 | 252.582 / 249.526 |
| 8 | gate_up_through_quant | 159.977 / 157.813 | 167.529 / 164.151 |
| 8 | gate_up_through_down | 244.735 / 239.984 | 258.514 / 254.797 |

Prior source: `/opt/radiance/experiments/deepinfer/results/mxfp4-production-abi-analysis/measurements.json`. This comparison does not isolate weight-cache effects or prove that the larger footprint caused the change.

Limitations:

- Parity count denotes layer/row-count/pattern/variant comparisons, each checking FP8 codes, F32 scales and final BF16 down outputs; it is not a count of individual bytes.
- Timings use real weights and synthetic activations; input normalization/quantization, residual folding and full model scheduling are outside timed regions.
- The expanded69-layer footprint includes64 target and5 draft weights; prior4-layer results have a different cache/weight-order/workload context. Differences do not isolate the cause of a speedup.
- Results are component timing, not hosting TPS or significance evidence. Missing or failed data is invalid, never a successful optimization.
