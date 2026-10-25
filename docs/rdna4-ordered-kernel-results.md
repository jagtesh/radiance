# RDNA4 ordered kernel experiments

Historical Radiance 1.3 measurements and experiment controls. The 1.12 rebase
retains reviewed production features and replaces or archives other paths; see
[the feature audit](RADIANCE-REBASE.md). These results do not validate the new engine, and
old experiment environment switches are not supported 1.12 ablations.

No new candidate produces a meaningful serving-throughput improvement in these comparisons. **No candidate is promoted:** existing production binaries/defaults are preserved, and all new candidates, including 05, remain source opt-ins. [Final decisions](../experiments/deepinfer/results/ordered-final-validation/default-decisions.json) record the switches and retained defaults.

Original numbering is retained: 05 norm/gather, 01 remaining MXFP4 projections, 03 BF16 side projections, 04 GDN state stores, 02 FP8 output head. These independent percentages must not be added.

## Serving evidence

Runs use C1, maximum context 114,656 and 11,264 MiB reserved headroom. ComfyUI is stopped for dedicated measurements. Release measurements have completion tracing disabled and device proposals at their current default. Requests use temperature 0.6, seed 42, top-k 40 and top-p 0.9. Each variant has code and prose requests. Per user policy, comparisons use one forward pass without reverse repeats; these samples establish no statistical significance.

05 uses ~8K prompts/512 outputs; others use ~2K/1,024. Baselines are per opportunity.

Generation TPS is `sum(predicted_n - 1) / sum(predicted_ms / 1000)`, excluding the first generated token. Total TPS is `sum(output token IDs) / sum(client elapsed seconds)`, including prefill and streaming overhead.

| Opportunity / candidate | Generation TPS baseline → candidate | Change | Request-total TPS baseline → candidate | Change | Median TTFT ms baseline → candidate |
|---|---:|---:|---:|---:|---:|
| 05 selected-row norm/gather, corrected route | 109.686 → 109.542 | −0.131% | 71.914 → 71.716 | −0.276% | 2460.176 → 2473.863 |
| 01 MXFP4 scale lookup in LDS | 152.724 → 152.533 | −0.125% | 140.150 → 139.940 | −0.150% | 607.712 → 610.461 |
| 03 BF16 side specialization | 152.678 → 152.322 | −0.234% | 140.076 → 139.710 | −0.261% | 609.753 → 613.305 |
| 04 cached state store | 152.619 → 151.395 | −0.802% | 140.026 → 138.963 | −0.759% | 609.483 → 611.515 |
| 04 non-temporal state store | 152.619 → 152.399 | −0.144% | 140.026 → 139.740 | −0.205% | 609.483 → 615.181 |
| 02 FP8 head LDS scales | 152.652 → 152.501 | −0.099% | 140.058 → 139.877 | −0.129% | 609.612 → 612.431 |
| 02 FP8 head alignment + LDS | 152.618 → 152.422 | −0.129% | 140.042 → 139.824 | −0.156% | 608.796 → 611.494 |

The 13 active release cases contain 26 requests and 14 baseline/candidate request pairs; all pairs have identical prompt hashes, complete token arrays and proposed/accepted draft counts. 04 shares its baseline. The four requests from inactive old05 and three diagnostic requests are excluded from performance counts. Raw request files, hashes and exact per-kind rates are preserved in the [corrected 05](../experiments/deepinfer/results/ordered-05-routed-serving/README.md), [01](../experiments/deepinfer/results/ordered-01-serving/README.md), [03](../experiments/deepinfer/results/ordered-03-serving/README.md) and [04](../experiments/deepinfer/results/ordered-04-serving/README.md) reports; head [scale-only](../experiments/deepinfer/results/ordered-02-serving/README.md) and [combined](../experiments/deepinfer/results/ordered-02-aligned-serving/README.md) reports complete the serving evidence.

## Native results and their limits

**05:** All 80 norm/gather groups pass. For width 5,120 and one selected output row, source M1 latency falls 17.894→8.791 µs (50.87%); source M8 falls 18.084→8.784 µs (51.43%).  The first serving comparison did not execute the fused route: MTP metadata incorrectly suppressed it although DFlash disabled actual MTP declaration. Its raw metrics/parity remain auditable but are excluded as optimization evidence by [route-audit.json](../experiments/deepinfer/results/ordered-05-serving/route-audit.json). Corrected serving is complete (table). [Route proof](../experiments/deepinfer/results/ordered-route-proof/route-proof.json) confirms four fused target dispatches among 3,100 valid captured dispatches. Archived binaries enabled corrected05 by default; rerun matrices now explicitly set `RADIANCE_EXP_NORM_GATHER=1` for the final opt-in source. Raw case/invocation evidence is unchanged. [Evidence](../experiments/deepinfer/results/ordered-05-native/README.md).

**01:** Seven sampled shapes pass 224 pattern comparisons. LDS lookup reduces aggregate per-projection latency 45.399→44.245 µs at M1 (2.54%) and 47.438→47.169 µs at M8 (0.57%). Gate/up and unsampled matrices are excluded. [Evidence](../experiments/deepinfer/results/ordered-01-native/README.md).

The subsequent tile sweep passes **2,016 checks** across seven weights × eight M values × four patterns × nine candidates, plus the prior 224 LDS checks. BK64 aggregate rounds regress 12.07–28.94%; BK128 NT2 regresses 2.40–6.62%. Yet hot repeated M8 `ffn_down` improves 30.98% with BK128/NT2/LDS. This discrepancy rules out choosing production settings from hot single-weight winners: neither cache pattern reproduces full serving. [Sweep, command, shapes and hashes](../experiments/deepinfer/results/ordered-01-tile-sweep-native/README.md).

**03:** All 1,440 comparisons pass: 48 layers × ten M × three patterns. M1 latency falls 6.537→5.425 µs (17.02%); M8 falls 5.933→5.385 µs (9.24%). M9 and M16 validate unchanged fallback behavior. In a four-step trace, 94.12% of BF16 dispatch intervals overlap same-step target MXFP4 intervals. BF16 completion follows the preceding MXFP4 projection by median 5.24 µs. Overlap limits isolated-speedup interpretation; it proves no occupancy, contention or wall-time saving. [Native](../experiments/deepinfer/results/ordered-03-native/README.md), [overlap artifact](../experiments/deepinfer/results/ordered-03-attribution/README.md).

**04:** All 768 comparison groups pass: 48 layers × eight accepted offsets × two candidate store modes, checking state, factors, convolution state, BF16/FP8 outputs, scales and canaries. M8 per-layer latency is 54.829 µs baseline, 55.809 cached and 54.548 non-temporal. Synthetic state timing excludes following GEMM/cache effects and page-moving callers. [Evidence](../experiments/deepinfer/results/ordered-04-native/README.md).

**02:** The target head is **FP8**, not BF16: `output.weight`, N248,320/K5,120. All 216 comparison groups pass, including F32 bytes, tails and guards. The original padded activation/output timing layout suggested 12–14% M8 alignment savings; that inference is withdrawn in the [scope audit](../experiments/deepinfer/results/ordered-02-native/scope-audit.json).

The [corrected native fixture](../experiments/deepinfer/results/ordered-02-contiguous-native/README.md) retains all 216 padded correctness groups but times production-contiguous A[K]/C[N]. M8 baseline 2159.524 µs becomes 2174.292 with LDS scales (+0.684% latency), 2170.524 aligned (+0.509%), or 2156.204 combined (−0.154%). The apparent large gain vanishes, matching ~2100 µs serving traces. Separate [route proof](../experiments/deepinfer/results/ordered-02-route-trace/README.md) verifies baseline SCALE_LDS=false 4/4 calls and candidate true 4/4; it establishes routing, not throughput. Combined aligned/LDS serving is complete and neutral/slightly slower (table). The [layout fixture](../experiments/deepinfer/results/ordered-02-layout-native/validation.json) passes a canonical byte roundtrip and 96 output comparisons: 24 head and 72 rerank, including stride5200/5248 tags.

## Recipe and next decisions

The [recipe audit](swift-recipes-audit.md) and [canonical recipe](../data/recipes/swift15-27b-mxfp4-df2.recipe) preserve all 18 ordered rules from the actual model-local recipe. Swift here is dense, so MoE recipes are not direct replacements. The target head is currently FP8; changing its precision is a separate quality-affecting conversion experiment. Original BF16 target/draft shards are absent locally, and reusing quantized weights cannot reconstruct them.

The largest serving loss is cached GDN stores (−0.802% generation TPS); none demonstrates meaningful gain. Route and stride errors were corrected with explicit superseding evidence. These results make no pipeline, full-loop replay or GPU-idle claim.


Final validation: build, plugin, recipe, native device and operator-schema documentation tests all pass (5/5); the native norm fixture passes another 80 correctness cases and its operand-shape/index contract. Four offline report regression tests pass. Production binary/kernel/architecture SHA256 values match the previously deployed defaults; both services are healthy. See [final checks](../experiments/deepinfer/results/ordered-final-validation/checks.json) and [production state](../experiments/deepinfer/results/ordered-final-validation/production-state.json).
