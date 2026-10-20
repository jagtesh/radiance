# Dense Swift-1.5 recipe and weight audit

The production dense Swift model already uses MXFP4 target/drafter linears, an **FP8 target output head**, and a separate searched U2 coarse draft head. Any earlier assumption that its target head is BF16 is incorrect. BF16 describes the original checkpoint and several retained tensors, including embeddings; it does not describe the current output head.

[Canonical recipe](../data/recipes/swift15-27b-mxfp4-df2.recipe) reproduces all 18 ordered noncomment rules from the [model-local recipe](../models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.recipe). It adds documentation only. The existing model, local recipe, manifest and launcher were not changed. Conversion, inference and quality comparisons were not run for this audit. Validation compared each ordered pattern, quantizer and ordered key/value option tuple, and separately checked the raw noncomment lines. All 18 rules match. The normalized ordered-rule text SHA256 is `1e1f989f0404d4e5d1cef90721e6002cc7c794c420cf6ad59da6ee3040717e07` (newline-terminated noncomment lines; this is not a model-file hash).

## Provenance and availability

The [build manifest](../models/swift-abliterated/build-manifest.json) pins these inputs:

| Input | Repository | Revision |
|---|---|---|
| BF16 target | `grimlee/Swift-1.5-Qwen3.8-27B-Abliterated` | `0e35abf5d32233d3b574ed1b8951264221b8872d` |
| DFlash2 drafter | `incoai/Qwen3.8-27B-DFlash2` | `015e795645c74b1a0eeef3b570031fb62e769bc5` |

The resulting RAD is 19,377,119,232 bytes (18.05 GiB), with 1,101 tensors and 319 MXFP4 tensors. Its recorded SHA256 is `0bf10ce1a924083b6e3db1006e1ea2788c86ce07ae11ddd9c793a4687f59a72d`; this audit checked the file size and retained metadata, without rehashing the 19 GB file. Quantization was direct round-to-nearest OCP MXFP4, without GPTQ or activation calibration. The manifest's validation records shape/encoding correspondence and a short inference check, not a BF16-relative quality evaluation.

[STATUS.txt](../models/swift-abliterated/STATUS.txt) records deletion of temporary target and drafter weight shards. The audit found the current Swift RAD and retained checkpoint configuration/tokenizer/provenance files, but no matching Swift 27B/DFlash2 safetensor shards in the inspected Radiance model tree, local Hugging Face cache or ComfyUI model tree. No suitable calibration Grams were found in the repository data. Other local ComfyUI text encoders are different models, not replacement weights for this target. This inventory is limited to those inspected locations.

`build/bin/rad-convert`, `build/bin/rad-info`, `build/radiance_home/quantizers/libquant.so` and the mixed Qwen architecture/kernel plugins are available locally. The source [conversion wrapper](../models/swift-abliterated/convert.sh) retains the required metadata overrides. Its FP8 keys select the mixed quantization architecture; actual per-tensor encodings remain authoritative. The current [production launcher](../scripts/serve-swift-abliterated.sh) uses TP1, one sequence, FP8 KV and 11264 MiB headroom. The older model-local `serve.sh` has stale eight-sequence settings and is not the main launcher's current configuration.

## Current encoding map

Sizes below come from the retained [rad-info inventory](../models/swift-abliterated/rad-info.txt), which reports 64 target layers, vocabulary 248320, hidden width 5120 and zero routed/shared experts.

| Tensor family | Current representation | Selected stored size |
|---|---|---|
| Target attention, delta-net large projections, gate/up and down linears | `fp4_e2m1*e8m0[1x32]`, RTN |319 MXFP4 tensors across target/drafter overall |
| Target `ssm_ab` | BF16 |960 KiB per listed layer |
| `output.weight` target head | `fp8_e4m3*bf16[128x128]` |1.18 GiB;248320×5120 |
| `dflash.draft_head.weight` | U2, group 128, F16 scale, U8 zero, least-squares clip search |331.54 MiB |
| `dflash.fc` and drafter attention/MLP linears | OCP MXFP4, group 32 |`dflash.fc`:66.41 MiB |
| Selector prediction/successor tables | BF16 |121.25 MiB each |
| Token embeddings | BF16 |2.37 GiB |
| Unmatched norms, convolution/selector weights and vision tensors | Kept from checkpoint |Per-tensor inventory |

The target head already rescores the coarse draft head's top 32 candidates: see `Dflash2::kRerankR` in [rad_block_dflash2.h](../arch/common/rad_block_dflash2.h) and the FP8/I8 rerank eligibility in [qwen35_fp8.cpp](../arch/qwen35_fp8/qwen35_fp8.cpp). This is an existing feature, not a newly identified optimization.

## Which repository recipes transfer

The dense [Qwen27B FP8/DFlash2 recipe](../data/recipes/q38-27b-fp8-df2.recipe) and [Quark MXFP4/DFlash2 recipe](../data/recipes/q38-27b-quark-mxfp4-df2.recipe) explain the same compressed head/drafter strategy already used here. Quark's byte-preserving import applies to its own prequantized checkpoint; switching to that different checkpoint would not preserve the abliterated Swift target's weights.

Despite its name, [swift15-w4nl64-i8-hc8m.recipe](../data/recipes/swift15-w4nl64-i8-hc8m.recipe) is for the different Swift Flash-Next MoE model. Its protected experts, rotated codebooks, HC mixing, PLE tables and MTP rules are not direct substitutions for the current dense graph. Its documented quality results cannot be transferred to this model.

Recipe rules are ordered, with the first match deciding each weight; unmatched weights retain checkpoint encoding: [recipe.h](../core/format/recipe.h). `--reuse` copies weights from the same checkpoint only when encoding, quantizer, options and shape match: [converter help](../tools/rad_convert.cpp). It cannot reconstruct deleted BF16 originals, and changing the quantizer still requires the source values. Requantizing decoded current weights is a separate experiment, not a clean original-BF16 conversion.

## Feasible experiment candidates

| Candidate | Exactness/quality classification | Required work and inputs |
|---|---|---|
| Kernel, layout or scheduling improvements reading existing FP8/U2/MXFP4 planes | Can preserve the current model, subject to explicit parity tests | Current RAD is sufficient; no recipe change inherently speeds a kernel |
| Refit the U2 coarse head against decoded current FP8 target-head values | Changes proposal approximation/acceptance; target weights stay fixed | A RAD-to-quantizer utility and new container variant; current U2 kernel contract can remain. Measure candidate recall, acceptance and total throughput |
| Searched I8 target head, borrowing the rule in [qwen4exp-w4nl64-i8-hc8m.recipe](../data/recipes/qwen4exp-w4nl64-i8-hc8m.recipe) | Changes target weights and potentially quality; not lossless | Original BF16 head for a clean comparison, supported I8 logits/rerank path, held-out quality and C1 latency measurements. Existing recipe's quality numbers belong to another model |
| GPTQ on the existing MXFP4 grid, initially selected down projections | Changes quantized target weights; quality/performance experiment | Original BF16 values, dense/DFlash calibration collection and held-out evaluation. Libquant exposes the shared FP4/E8M0 grid and GPTQ machinery; existing documented calibration taps are MoE-oriented |
| Higher-precision drafter projections | Keeps target weights fixed but changes acceptance, bandwidth and memory | Original drafter weights, compatible formats and measurements within the existing 11 GiB reserve; no throughput gain follows from precision alone |

The U2-head proposal experiment can use decoded current target-head values without downloading BF16 originals, but there is no existing recipe-only RAD-to-RAD command that performs that reconstruction. U3/U4 heads would additionally require a different coarse-head operator contract; the present DFlash declaration explicitly reads U2.

Draft-only changes preserve the target weights and the verifier's sampling rule, but altered acceptance and shape-dependent floating-point execution do not guarantee byte-identical output token sequences. Target quantization changes require a quality evaluation rather than a claim of lossless acceleration. Embedding compression would also change model inputs and needs operator support; the current embedding declaration expects BF16. No conversion, download, kernel experiment or quality claim is implied by adding this canonical recipe.
