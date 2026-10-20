# Remaining-projection tile sweep

Validation: **PASS**. Sweep checks 2016/2016 plus prior LDS checks 224/224.

Seven distinct-shape actual-weight sample; synthetic BF16 activations; nine candidates, fixed original auto KS; component timings only. M is speculative rows, not hosted sessions.

Command: `build-deepinfer/bin/rad-native-mxfp4-projection experiments/deepinfer/artifacts/ordered-candidates/radiance_home/kernels/libr4d.so models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad 8 20 0 --sweep`

Source, raw JSONL, invocation and report hashes are in analysis.json. Invocation includes artifact hashes.

## Aggregate seven-weight rounds

Negative latency change is faster. Ratios compare candidate latency to baseline.

| M | Candidate | Ratio | Latency change |
|---|---|---:|---:|
| 1 | lds | 0.9826 | -1.74% |
| 1 | bk64_nt1_lds0 | 1.2000 | +20.00% |
| 1 | bk64_nt1_lds1 | 1.1370 | +13.70% |
| 1 | bk64_nt2_lds0 | 1.2894 | +28.94% |
| 1 | bk64_nt2_lds1 | 1.2317 | +23.17% |
| 1 | bk128_nt1_lds0 | 1.0035 | +0.35% |
| 1 | bk128_nt1_lds1 | 0.9915 | -0.85% |
| 1 | bk128_nt2_lds0 | 1.0604 | +6.04% |
| 1 | bk128_nt2_lds1 | 1.0563 | +5.63% |
| 8 | lds | 0.9953 | -0.47% |
| 8 | bk64_nt1_lds0 | 1.1933 | +19.33% |
| 8 | bk64_nt1_lds1 | 1.1207 | +12.07% |
| 8 | bk64_nt2_lds0 | 1.2385 | +23.85% |
| 8 | bk64_nt2_lds1 | 1.1745 | +17.45% |
| 8 | bk128_nt1_lds0 | 0.9881 | -1.19% |
| 8 | bk128_nt1_lds1 | 0.9838 | -1.62% |
| 8 | bk128_nt2_lds0 | 1.0264 | +2.64% |
| 8 | bk128_nt2_lds1 | 1.0240 | +2.40% |

## Hot repeated single-weight M8

| Weight | Candidate | Ratio | Latency change |
|---|---|---:|---:|
| blk.0.ffn_down.weight | lds | 1.0059 | +0.59% |
| blk.0.ssm_inz.weight | lds | 1.0005 | +0.05% |
| blk.0.ssm_out.weight | lds | 1.0233 | +2.33% |
| blk.3.attn_k.weight | lds | 1.0021 | +0.21% |
| blk.3.attn_qg.weight | lds | 1.0074 | +0.74% |
| dflash.blk.0.attn_output.weight | lds | 0.9954 | -0.46% |
| dflash.blk.0.attn_q.weight | lds | 0.9551 | -4.49% |
| blk.0.ffn_down.weight | bk64_nt1_lds0 | 1.1278 | +12.78% |
| blk.0.ssm_inz.weight | bk64_nt1_lds0 | 1.0744 | +7.44% |
| blk.0.ssm_out.weight | bk64_nt1_lds0 | 1.2912 | +29.12% |
| blk.3.attn_k.weight | bk64_nt1_lds0 | 1.3177 | +31.77% |
| blk.3.attn_qg.weight | bk64_nt1_lds0 | 1.2957 | +29.57% |
| dflash.blk.0.attn_output.weight | bk64_nt1_lds0 | 1.3057 | +30.57% |
| dflash.blk.0.attn_q.weight | bk64_nt1_lds0 | 1.4358 | +43.58% |
| blk.0.ffn_down.weight | bk64_nt1_lds1 | 1.1183 | +11.83% |
| blk.0.ssm_inz.weight | bk64_nt1_lds1 | 1.0310 | +3.10% |
| blk.0.ssm_out.weight | bk64_nt1_lds1 | 1.1386 | +13.86% |
| blk.3.attn_k.weight | bk64_nt1_lds1 | 1.1299 | +12.99% |
| blk.3.attn_qg.weight | bk64_nt1_lds1 | 1.1093 | +10.93% |
| dflash.blk.0.attn_output.weight | bk64_nt1_lds1 | 1.1342 | +13.42% |
| dflash.blk.0.attn_q.weight | bk64_nt1_lds1 | 1.2535 | +25.35% |
| blk.0.ffn_down.weight | bk64_nt2_lds0 | 0.8555 | -14.45% |
| blk.0.ssm_inz.weight | bk64_nt2_lds0 | 1.0325 | +3.25% |
| blk.0.ssm_out.weight | bk64_nt2_lds0 | 1.2508 | +25.08% |
| blk.3.attn_k.weight | bk64_nt2_lds0 | 1.1912 | +19.12% |
| blk.3.attn_qg.weight | bk64_nt2_lds0 | 1.2103 | +21.03% |
| dflash.blk.0.attn_output.weight | bk64_nt2_lds0 | 1.2607 | +26.07% |
| dflash.blk.0.attn_q.weight | bk64_nt2_lds0 | 1.4393 | +43.93% |
| blk.0.ffn_down.weight | bk64_nt2_lds1 | 0.8198 | -18.02% |
| blk.0.ssm_inz.weight | bk64_nt2_lds1 | 0.9691 | -3.09% |
| blk.0.ssm_out.weight | bk64_nt2_lds1 | 1.1440 | +14.40% |
| blk.3.attn_k.weight | bk64_nt2_lds1 | 1.0941 | +9.41% |
| blk.3.attn_qg.weight | bk64_nt2_lds1 | 1.0914 | +9.14% |
| dflash.blk.0.attn_output.weight | bk64_nt2_lds1 | 1.1672 | +16.72% |
| dflash.blk.0.attn_q.weight | bk64_nt2_lds1 | 1.2618 | +26.18% |
| blk.0.ffn_down.weight | bk128_nt1_lds0 | 0.9937 | -0.63% |
| blk.0.ssm_inz.weight | bk128_nt1_lds0 | 0.9959 | -0.41% |
| blk.0.ssm_out.weight | bk128_nt1_lds0 | 0.9366 | -6.34% |
| blk.3.attn_k.weight | bk128_nt1_lds0 | 0.9355 | -6.45% |
| blk.3.attn_qg.weight | bk128_nt1_lds0 | 0.9692 | -3.08% |
| dflash.blk.0.attn_output.weight | bk128_nt1_lds0 | 0.9340 | -6.60% |
| dflash.blk.0.attn_q.weight | bk128_nt1_lds0 | 0.9543 | -4.57% |
| blk.0.ffn_down.weight | bk128_nt1_lds1 | 0.9938 | -0.62% |
| blk.0.ssm_inz.weight | bk128_nt1_lds1 | 0.9924 | -0.76% |
| blk.0.ssm_out.weight | bk128_nt1_lds1 | 0.9269 | -7.31% |
| blk.3.attn_k.weight | bk128_nt1_lds1 | 0.9099 | -9.01% |
| blk.3.attn_qg.weight | bk128_nt1_lds1 | 0.9607 | -3.93% |
| dflash.blk.0.attn_output.weight | bk128_nt1_lds1 | 0.9152 | -8.48% |
| dflash.blk.0.attn_q.weight | bk128_nt1_lds1 | 0.8994 | -10.06% |
| blk.0.ffn_down.weight | bk128_nt2_lds0 | 0.6957 | -30.43% |
| blk.0.ssm_inz.weight | bk128_nt2_lds0 | 0.8212 | -17.88% |
| blk.0.ssm_out.weight | bk128_nt2_lds0 | 0.9299 | -7.01% |
| blk.3.attn_k.weight | bk128_nt2_lds0 | 0.9222 | -7.78% |
| blk.3.attn_qg.weight | bk128_nt2_lds0 | 0.8729 | -12.71% |
| dflash.blk.0.attn_output.weight | bk128_nt2_lds0 | 0.9431 | -5.69% |
| dflash.blk.0.attn_q.weight | bk128_nt2_lds0 | 0.9219 | -7.81% |
| blk.0.ffn_down.weight | bk128_nt2_lds1 | 0.6902 | -30.98% |
| blk.0.ssm_inz.weight | bk128_nt2_lds1 | 0.7914 | -20.86% |
| blk.0.ssm_out.weight | bk128_nt2_lds1 | 0.9012 | -9.88% |
| blk.3.attn_k.weight | bk128_nt2_lds1 | 0.8851 | -11.49% |
| blk.3.attn_qg.weight | bk128_nt2_lds1 | 0.8463 | -15.37% |
| dflash.blk.0.attn_output.weight | bk128_nt2_lds1 | 0.9168 | -8.32% |
| dflash.blk.0.attn_q.weight | bk128_nt2_lds1 | 0.9016 | -9.84% |

Across M1..8, BK64 aggregate latency increases 12.07–28.94%; BK128 NT2 increases 2.40–6.62%. Yet hot M8 blk.0.ffn_down.weight with bk128_nt2_lds1 is 30.98% faster.

BK64 aggregate rounds regress even where a hot individual projection improves. NT2 hot results also differ from aggregate rounds. Repeated single-weight cache behavior cannot predict streaming serving behavior. **Do not select hot-weight winners for production from this sweep.** Aggregate rounds also remain a component workload, not a full-model result.

The selected seven weights are a bounded distinct-shape sample, not all production projections. These independent changes do not establish cumulative gain. A single invocation provides no repeat or significance estimate.
