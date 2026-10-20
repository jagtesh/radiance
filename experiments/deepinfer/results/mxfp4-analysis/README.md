# MXFP4 fusion measurements

Native complete: True. All 144 layer/shape/pattern parity combinations passed: True. Serving ABBA complete: False.

| M | Native scope | Baseline median μs/layer | Fused median μs/layer | Latency change % |
|---:|---|---:|---:|---:|
| 1 | gate_up_through_quant | 166.149 | 166.745 | 0.359 |
| 1 | gate_up_through_down | 248.102 | 248.290 | 0.076 |
| 2 | gate_up_through_quant | 166.677 | 167.111 | 0.260 |
| 2 | gate_up_through_down | 249.996 | 249.140 | -0.342 |
| 4 | gate_up_through_quant | 167.452 | 167.274 | -0.106 |
| 4 | gate_up_through_down | 253.317 | 251.482 | -0.724 |
| 8 | gate_up_through_quant | 169.423 | 168.167 | -0.741 |
| 8 | gate_up_through_down | 258.483 | 256.933 | -0.600 |

Negative native latency change means faster; positive means slower. Input quantization is shared and outside timed regions.

| Serving group | Baseline weighted tok/s | Fused weighted tok/s | Model TPS change % | Exact matched tokens/prompts |
|---|---:|---:|---:|---|

Missing data stays pending. Failed or incomplete parity/ABBA results must not be presented as a successful optimization.

## Limits

- Prototype remains opt-in; parity/performance are reported independently.
- A faster or slower stage can be diluted or reversed in the full MLP and model.
- Three component repeats and four-request ABBA cases are exploratory, not p95 or significance evidence.
- Native tests use real weights with synthetic activations; full-model exact token comparison is separate.
- Profiled serving diagnostics are excluded from weighted model TPS.
