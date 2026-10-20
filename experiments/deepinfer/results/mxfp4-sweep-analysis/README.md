# MXFP4 fusion measurements

Native complete: True. Expected parity combinations: 864; all passed: True. Serving ABBA complete: False.

| M | Native scope | Mode | Baseline median μs/layer | Fused median μs/layer | Latency change % |
|---:|---|---|---:|---:|---:|
| 1 | gate_up_through_quant | fused | 165.904 | 166.441 | 0.324 |
| 1 | gate_up_through_quant | fused_r2_nt0 | 165.904 | 180.660 | 8.894 |
| 1 | gate_up_through_quant | fused_r2_nt1 | 165.904 | 170.948 | 3.040 |
| 1 | gate_up_through_quant | fused_r4_nt0 | 165.904 | 180.788 | 8.972 |
| 1 | gate_up_through_quant | fused_r4_nt1 | 165.904 | 170.858 | 2.986 |
| 1 | gate_up_through_quant | fused_r8_nt0 | 165.904 | 176.296 | 6.263 |
| 1 | gate_up_through_down | fused | 248.203 | 248.192 | -0.004 |
| 1 | gate_up_through_down | fused_r2_nt0 | 248.203 | 266.719 | 7.460 |
| 1 | gate_up_through_down | fused_r2_nt1 | 248.203 | 252.524 | 1.741 |
| 1 | gate_up_through_down | fused_r4_nt0 | 248.203 | 266.480 | 7.364 |
| 1 | gate_up_through_down | fused_r4_nt1 | 248.203 | 252.360 | 1.675 |
| 1 | gate_up_through_down | fused_r8_nt0 | 248.203 | 261.498 | 5.357 |
| 2 | gate_up_through_quant | fused | 166.647 | 166.469 | -0.107 |
| 2 | gate_up_through_quant | fused_r2_nt0 | 166.647 | 180.914 | 8.561 |
| 2 | gate_up_through_quant | fused_r2_nt1 | 166.647 | 171.302 | 2.793 |
| 2 | gate_up_through_quant | fused_r4_nt0 | 166.647 | 181.045 | 8.640 |
| 2 | gate_up_through_quant | fused_r4_nt1 | 166.647 | 171.546 | 2.939 |
| 2 | gate_up_through_quant | fused_r8_nt0 | 166.647 | 176.017 | 5.622 |
| 2 | gate_up_through_down | fused | 250.111 | 248.622 | -0.596 |
| 2 | gate_up_through_down | fused_r2_nt0 | 250.111 | 267.999 | 7.152 |
| 2 | gate_up_through_down | fused_r2_nt1 | 250.111 | 253.617 | 1.402 |
| 2 | gate_up_through_down | fused_r4_nt0 | 250.111 | 267.746 | 7.051 |
| 2 | gate_up_through_down | fused_r4_nt1 | 250.111 | 253.489 | 1.351 |
| 2 | gate_up_through_down | fused_r8_nt0 | 250.111 | 262.336 | 4.888 |
| 4 | gate_up_through_quant | fused | 167.454 | 166.856 | -0.357 |
| 4 | gate_up_through_quant | fused_r2_nt0 | 167.454 | 253.836 | 51.586 |
| 4 | gate_up_through_quant | fused_r2_nt1 | 167.454 | 249.434 | 48.957 |
| 4 | gate_up_through_quant | fused_r4_nt0 | 167.454 | 181.299 | 8.268 |
| 4 | gate_up_through_quant | fused_r4_nt1 | 167.454 | 171.662 | 2.513 |
| 4 | gate_up_through_quant | fused_r8_nt0 | 167.454 | 176.719 | 5.533 |
| 4 | gate_up_through_down | fused | 246.288 | 243.715 | -1.045 |
| 4 | gate_up_through_down | fused_r2_nt0 | 246.288 | 317.035 | 28.725 |
| 4 | gate_up_through_down | fused_r2_nt1 | 246.288 | 304.133 | 23.486 |
| 4 | gate_up_through_down | fused_r4_nt0 | 246.288 | 263.577 | 7.020 |
| 4 | gate_up_through_down | fused_r4_nt1 | 246.288 | 249.270 | 1.211 |
| 4 | gate_up_through_down | fused_r8_nt0 | 246.288 | 256.422 | 4.115 |
| 8 | gate_up_through_quant | fused | 160.036 | 157.972 | -1.290 |
| 8 | gate_up_through_quant | fused_r2_nt0 | 160.036 | 349.549 | 118.419 |
| 8 | gate_up_through_quant | fused_r2_nt1 | 160.036 | 339.251 | 111.984 |
| 8 | gate_up_through_quant | fused_r4_nt0 | 160.036 | 207.302 | 29.534 |
| 8 | gate_up_through_quant | fused_r4_nt1 | 160.036 | 204.055 | 27.506 |
| 8 | gate_up_through_quant | fused_r8_nt0 | 160.036 | 167.441 | 4.627 |
| 8 | gate_up_through_down | fused | 245.166 | 240.277 | -1.994 |
| 8 | gate_up_through_down | fused_r2_nt0 | 245.166 | 410.041 | 67.250 |
| 8 | gate_up_through_down | fused_r2_nt1 | 245.166 | 401.787 | 63.884 |
| 8 | gate_up_through_down | fused_r4_nt0 | 245.166 | 277.311 | 13.112 |
| 8 | gate_up_through_down | fused_r4_nt1 | 245.166 | 275.516 | 12.379 |
| 8 | gate_up_through_down | fused_r8_nt0 | 245.166 | 252.318 | 2.917 |

Negative native latency change means faster; positive means slower. Input quantization is shared and outside timed regions.

| Serving group | Baseline weighted tok/s | Fused weighted tok/s | Model TPS change % | Exact matched tokens/prompts |
|---|---:|---:|---:|---|
| mxfp4-m1 | 34.510 | 0.000 | -100.000 | False |

Missing data stays pending. Failed or incomplete parity/ABBA results must not be presented as a successful optimization.

## Limits

- Prototype remains opt-in; parity/performance are reported independently.
- A faster or slower stage can be diluted or reversed in the full MLP and model.
- Three component repeats and four-request ABBA cases are exploratory, not p95 or significance evidence.
- Native tests use real weights with synthetic activations; full-model exact token comparison is separate.
- Profiled serving diagnostics are excluded from weighted model TPS.
