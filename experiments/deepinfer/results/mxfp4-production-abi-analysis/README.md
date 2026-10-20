# MXFP4 fusion measurements

Native complete: True. Expected parity combinations: 864; all passed: True. Serving ABBA complete: True.

| M | Native scope | Mode | Baseline median μs/layer | Fused median μs/layer | Latency change % |
|---:|---|---|---:|---:|---:|
| 1 | gate_up_through_quant | fused | 165.784 | 166.940 | 0.697 |
| 1 | gate_up_through_quant | fused_r2_nt0 | 165.784 | 180.888 | 9.110 |
| 1 | gate_up_through_quant | fused_r2_nt1 | 165.784 | 171.369 | 3.369 |
| 1 | gate_up_through_quant | fused_r4_nt0 | 165.784 | 180.773 | 9.041 |
| 1 | gate_up_through_quant | fused_r4_nt1 | 165.784 | 171.027 | 3.163 |
| 1 | gate_up_through_quant | fused_r8_nt0 | 165.784 | 176.396 | 6.401 |
| 1 | gate_up_through_down | fused | 248.177 | 248.053 | -0.050 |
| 1 | gate_up_through_down | fused_r2_nt0 | 248.177 | 266.829 | 7.516 |
| 1 | gate_up_through_down | fused_r2_nt1 | 248.177 | 252.863 | 1.888 |
| 1 | gate_up_through_down | fused_r4_nt0 | 248.177 | 266.846 | 7.523 |
| 1 | gate_up_through_down | fused_r4_nt1 | 248.177 | 252.515 | 1.748 |
| 1 | gate_up_through_down | fused_r8_nt0 | 248.177 | 262.150 | 5.631 |
| 2 | gate_up_through_quant | fused | 166.216 | 166.956 | 0.445 |
| 2 | gate_up_through_quant | fused_r2_nt0 | 166.216 | 181.001 | 8.895 |
| 2 | gate_up_through_quant | fused_r2_nt1 | 166.216 | 171.155 | 2.971 |
| 2 | gate_up_through_quant | fused_r4_nt0 | 166.216 | 181.202 | 9.016 |
| 2 | gate_up_through_quant | fused_r4_nt1 | 166.216 | 171.017 | 2.888 |
| 2 | gate_up_through_quant | fused_r8_nt0 | 166.216 | 175.861 | 5.802 |
| 2 | gate_up_through_down | fused | 250.024 | 249.169 | -0.342 |
| 2 | gate_up_through_down | fused_r2_nt0 | 250.024 | 267.803 | 7.111 |
| 2 | gate_up_through_down | fused_r2_nt1 | 250.024 | 253.723 | 1.479 |
| 2 | gate_up_through_down | fused_r4_nt0 | 250.024 | 267.686 | 7.064 |
| 2 | gate_up_through_down | fused_r4_nt1 | 250.024 | 253.625 | 1.440 |
| 2 | gate_up_through_down | fused_r8_nt0 | 250.024 | 262.964 | 5.176 |
| 4 | gate_up_through_quant | fused | 167.696 | 167.220 | -0.284 |
| 4 | gate_up_through_quant | fused_r2_nt0 | 167.696 | 253.801 | 51.345 |
| 4 | gate_up_through_quant | fused_r2_nt1 | 167.696 | 248.186 | 47.997 |
| 4 | gate_up_through_quant | fused_r4_nt0 | 167.696 | 181.487 | 8.224 |
| 4 | gate_up_through_quant | fused_r4_nt1 | 167.696 | 171.824 | 2.461 |
| 4 | gate_up_through_quant | fused_r8_nt0 | 167.696 | 176.464 | 5.229 |
| 4 | gate_up_through_down | fused | 245.531 | 243.509 | -0.823 |
| 4 | gate_up_through_down | fused_r2_nt0 | 245.531 | 309.061 | 25.875 |
| 4 | gate_up_through_down | fused_r2_nt1 | 245.531 | 299.157 | 21.841 |
| 4 | gate_up_through_down | fused_r4_nt0 | 245.531 | 264.045 | 7.540 |
| 4 | gate_up_through_down | fused_r4_nt1 | 245.531 | 250.071 | 1.849 |
| 4 | gate_up_through_down | fused_r8_nt0 | 245.531 | 256.264 | 4.372 |
| 8 | gate_up_through_quant | fused | 159.977 | 157.813 | -1.353 |
| 8 | gate_up_through_quant | fused_r2_nt0 | 159.977 | 342.634 | 114.176 |
| 8 | gate_up_through_quant | fused_r2_nt1 | 159.977 | 335.926 | 109.984 |
| 8 | gate_up_through_quant | fused_r4_nt0 | 159.977 | 209.514 | 30.965 |
| 8 | gate_up_through_quant | fused_r4_nt1 | 159.977 | 205.491 | 28.450 |
| 8 | gate_up_through_quant | fused_r8_nt0 | 159.977 | 167.180 | 4.502 |
| 8 | gate_up_through_down | fused | 244.735 | 239.984 | -1.941 |
| 8 | gate_up_through_down | fused_r2_nt0 | 244.735 | 408.631 | 66.969 |
| 8 | gate_up_through_down | fused_r2_nt1 | 244.735 | 399.260 | 63.140 |
| 8 | gate_up_through_down | fused_r4_nt0 | 244.735 | 275.955 | 12.757 |
| 8 | gate_up_through_down | fused_r4_nt1 | 244.735 | 273.445 | 11.731 |
| 8 | gate_up_through_down | fused_r8_nt0 | 244.735 | 252.015 | 2.975 |

Negative native latency change means faster; positive means slower. Input quantization is shared and outside timed regions.

| Serving group | Baseline weighted tok/s | Fused weighted tok/s | Model TPS change % | Exact matched tokens/prompts |
|---|---:|---:|---:|---|
| mxfp4-m1 | 34.483 | 34.387 | -0.277 | True |
| mxfp4-m8 | 89.649 | 89.496 | -0.170 | True |

Missing data stays pending. Failed or incomplete parity/ABBA results must not be presented as a successful optimization.

## Limits

- Prototype remains opt-in; parity/performance are reported independently.
- A faster or slower stage can be diluted or reversed in the full MLP and model.
- Three component repeats and four-request ABBA cases are exploratory, not p95 or significance evidence.
- Native tests use real weights with synthetic activations; full-model exact token comparison is separate.
- Profiled serving diagnostics are excluded from weighted model TPS.
