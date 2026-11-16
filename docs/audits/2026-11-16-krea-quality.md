# Krea 2 quality investigation — production matrix and exact-delta A/B

[Comparison grid](evidence/2026-11-16/krea-quality/contact.png) · [Cached vs unfused LoRA comparison](evidence/2026-11-16/krea-quality/delta-ab.png)

2026-11-16; repository main 389ce67b. Investigation uses the production manager and custom C++ engine, with the existing HTTP Mac conditioning and VAE services. No builds or configuration changes by this investigator. A temporary config-only exact-delta A/B was authorized, completed, and restored; see results below.

## Findings ranked by relevance

1. **Measured stack-associated appearance change; mathematical stacking defect not yet established.** A full factorial adapter subset matrix on one daylight portrait prompt, seed231564, 768×768,8steps shows base mean sRGB luma0.6187 versus default0.5707 (-7.8%). Whole-image highpass RMS increases0.0100→0.0162. Style+realism without Identity V2 is similarly darker0.5654; Identity V2 alone0.6191. This narrows the brightness effect to style/realism and their interactions on this prompt, rather than V2 alone. Images change composition and identity, so highpass measures texture+edges, not sensor-noise causation. Visual inspection finds the default more textured and sharper in the shirt and window background; the severe low-light symptom is not reproduced by this bright prompt.
2. **Quantized combined delta execution differs numerically but did not explain the darkness in the matched A/B.** Active `lora-delta=cache` produces a single MXFP4 combined delta per adapted GEMM. New style+realism build logs150pools/6.10GiB and worst relative L2 error11.6%. The logger correctly takes sqrt of the squared-error ratio (`core/engine_lora.cpp:694`). This is neither12% pixel error nor proof of darkness causation. Follow-up exact execution produced essentially unchanged brightness and texture, as detailed below. Exact BF16-factor LoRA plus full-factor LoKr execution is available with `lora-delta=off` and can isolate this path without changing the base model or VAE.
3. **No stale-slot or adapter-order error reproduced.** Default repeat, reversed explicit adapter list, and return-to-base after all profile switches are byte-identical to their respective original PNGs. SHA256 values are in metrics.json.
4. **Rank truncation not supported as a cause for the current default.** Actual style adapter rank32 plus V2 rank256 =288 below max-lora-rank320. Realism uses full-factor LoKr, deliberately separate from the lowrank compression. Composition concatenates ranks when within capacity; actual worker logs report exact lowrank modules. Delta-only LoKr skips separate per-step factor copies, so the inspected path avoids an obvious double application.
5. **Earlier ComfyUI output is not a matched baseline.** Read-only saved workflow Krea2-Identity-Edit-INT8.json uses Identity V1.2 and12steps alongside style1.3/realism0.8. Current production uses V2 and8steps. No identical prompt, seed, schedule, quantization, VAE output and sampler state was run in ComfyUI; parity remains untested.

## Actual production route

- Manager `/v1/images/generations`, `model=krea2`; model file `models/krea2/krea2-edit.rad` shared by generate/identity_edit.
- Config: generation defaults768×768,8steps; max rank320, one combination slot; `lora-delta=cache`.
- Default generate stack: PornKrea2_epoch_10 strength1.3, krea2_identity_edit_v2 strength1, realism_engine_krea2_v3.1 strength0.8.
- `base` generate profile is empty. Required identity adapter is inserted for identity-edit mode, not ordinary generation.
- HTTP conditioning `192.168.2.249:8201/encode`; VAE `192.168.2.249:8199/vae`, expected SHA256 a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f.
- Rebalance omitted defaults off. Balanced rebalance control rendered mean luma0.6250; no large brightness change versus0.6187 base.
- Edit-only reference boost2 (attention bias log2) cannot affect these no-reference generate requests.
- Decoder converts BHWC float pixels already in[0,1] by clamp(v*255) to bytes, with no gamma transform. Quantization by truncation alone is below1/255; no independent VAE parity was measured.

## Initial matrix

| Case | Mean sRGB luma | Median | Fraction luma<0.1 | Highpass RMS |
|---|---:|---:|---:|---:|
| base |0.6187|0.7073|0.0387|0.0100|
| style only |0.5888|0.6419|0.0483|0.0109|
| realism only |0.5850|0.6523|0.0353|0.0117|
| Identity V2 only |0.6191|0.6896|0.0344|0.0115|
| style + realism |0.5654|0.5792|0.0372|0.0138|
| style + Identity V2 |0.5991|0.6196|0.0190|0.0117|
| realism + Identity V2 |0.5967|0.6625|0.0323|0.0133|
| default all three |0.5707|0.5728|0.0299|0.0162|
| base balanced rebalance |0.6250|0.7058|0.0353|0.0103|

Metrics use Rec.709 coefficients on sRGB bytes, not linear-light luminance. Highpass subtracts Gaussian blur sigma1pixel. Composition changes confound inter-profile texture comparisons. Same prompt/seed/canvas/steps and output PNG for all cases. Request JSONs, response receipts, PNGs, metrics.json, contact.png and run scripts live beside this report.

## Host checks and next isolation

Existing `build/tests/gen_lora_test` passes191134checks over8cases, including exact stacked operator composition, full LoKr inventory, mix_rows resets, and delta encode/decode. This is host testing, not GPU operator parity; the test log also prints missing gemm_nt_q plugin diagnostics in a negative declaration case.

Small reversible A/B: change only `[model:krea2] lora-delta=cache` to `off`, reload manager and use the same requests. Replaced storage is about6.10GiB; metadata-derived conservative unfused upper bound for rank320 lowrank factors1.30GiB plus all full realism LoKr factors1.46GiB, before scratch. Expected lower fixed VRAM but slower denoising. This changes quantization, arithmetic ordering and kernel path together; it can localize a defect to the delta route, not uniquely to quantizer versus execution layout.


## Completed exact-vs-cached-delta production A/B

Under both `/tmp/radiance-deploy.lock` and `/tmp/radiance-gpu-experiments.lock`, switched only `lora-delta=cache`→`off` at19:18:31UTC and reloaded the manager. Ran matched base/default/style+realism requests; restored original configuration bytes and reloaded at19:19:25UTC. No build. The final restored-default render is byte-identical to original cached-default. Original configuration bytes also verified identical. Logs prove the restored worker reads the original default stack from its delta cache (150pools).

| Matched case | Cached mean luma | Exact mean luma | Cached highpass RMS | Exact highpass RMS | RGB MAE/255 |
|---|---:|---:|---:|---:|---:|
| base |0.6187|0.6187|0.0100|0.0100|0|
| default |0.5707|0.5693|0.0162|0.0157|4.95/255|
| style+realism |0.5654|0.5666|0.0138|0.0136|2.68/255|

**Result:** disabling quantized combined deltas does not brighten the default stack; mean falls0.0014. Highpass falls about3%, without substantial visual clearing. Style+realism mean increases only0.0012. No-LoRA output is pixel-identical across the restart/path change. The default retains its darker, more textured appearance through the exact route, so the tested symptom is associated mainly with adapter effects/interactions rather than the combined-MXFP4 execution path on this prompt. This does not prove all LoRA maths correct or clear different prompts, seeds, editing, or a matched ComfyUI comparison.

Actual exact worker logs show256 exact lowrank modules and256 exact full-LoKr modules for default; cached route shows256 exact lowrank modules and16 exact full-LoKr modules separately, with the remaining LoKr terms carried in delta planes. This is intentional routing, not evidence of missing modules. Full-factor inventory was1.46GiB plus32MiB scratch in off mode versus20.47MiB factor fallback plus13.50MiB scratch in cached mode. Generic pool diagnostics list3.24GiB per rank320 slot; metadata-only memory estimates earlier in this report were planning estimates, not measured total resident VRAM. No before/after device-wide peak was captured.

Denoise timings are recorded in delta-ab-route-log.txt. End-to-end exact default30.78s and exact style+realism19.19s include adapter composition; comparison to cached repeat14.79s is not a controlled warm-latency benchmark. `delta-ab.png` presents cached/default versus exact/default full-size, and `contact.png` contains the subset matrix. `delta-ab-metrics.json` records pixel differences.

## Conclusion and remaining work

No confirmed stacking defect found in this bounded investigation. The current style+realism combination causes most of the measured brightness reduction even when executed through BF16 factors/full-factor LoKr. Identity V2 alone does not lower brightness here. Quantized combined delta changes pixels but does not account for the brightness shift on this matched prompt. Do not permanently disable delta based on these results alone.

The decisive remaining check is the user's actual offending prompt/image and a matched ComfyUI reference with identical adapter files/strengths, sampler/schedule/steps, base weights/quantization and VAE. Current earlier-workflow differences (V1.2 versusV2,12versus8steps, and different base quantization) prevent attributing the historical regression to one engine numerical component. Qwen/Kroma user reports are useful symptom context; no unrelated controls were run.


## Actual alpha/rank and LoKr scaling check

Read all scalar alpha tensors directly from deployed safetensors (see adapter-alpha-metadata.json). Style adapter has no per-module alpha tensor, rank32, metadata ss_network_alpha32; Radiance and local ComfyUI LoRA formula both default missing tensor alpha to1×multiplier. V2 has256alpha tensors all256 and rank256, so alpha/rank=1. Thus effective scales are style1.3 and V2 1.0 without an accidental rank256 divisor or amplification.

Realism has full w1[4,4] and full BF16 w2 in every module, plus alpha scalars approximately9.9992e9. These enormous alpha values are intentionally ignored for full/full LoKr: local ComfyUI comfy/weight_adapter/lokr.py initializes dim=None, only sets dim for factorized w1/w2, and uses alpha=1 when dim remains None (lines305–346). Radiance generic module_delta likewise leaves dim0 for full/full and applies only request strength; specialized full_lokr_terms/copy_full_lokr also applies only strength. Therefore no giant-alpha amplification or missing4×division is supported by the actual adapter/reference formulas. The data and source formulas were checked; GPU full-factor operator equality against a matched ComfyUI render was not tested.

One-prompt outcome does not disprove the user's reported regression. Incorrect stacking arithmetic was not reproduced, and has not been formally ruled out for every GPU op, alias, mode or input. Missing historical evidence remains: original offending prompt and negative prompt; exact seed/canvas/steps and workflow; old base checkpoint identity and quantization; old adapter file hashes includingV1.2; reference-image preparation where applicable; conditioning encoder version/output; actual sampler sigma/noise state; and VAE identity/output and pixel encoding. Saved workflow inspection alone cannot substitute for those receipts.
