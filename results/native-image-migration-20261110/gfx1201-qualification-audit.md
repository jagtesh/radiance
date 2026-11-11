# gfx1201 device qualification audit, 2026-11-11

Status: source audit and static necessary-constraint screening only. No GPU API call,
model allocation, model load, compile, service change or restart was performed. The current
host graph-binding receipts do not establish device support. No source implementation was changed.

## Current evidence

`gfx1201-static-candidates.py` reads the actual current `libr4d/r4d_rows.cpp` registration
arrays and screens the distinct device geometries emitted by the existing host plan logs.
`gfx1201-static-candidates.json` records source/log hashes, candidates and limitations.
Eight focused positive/negative geometry checks passed. Qwen has 32 distinct geometries,
Krea identity edit 59, Kroma 0.3.1 59, and Kroma 0.3 57. Every screened geometry has at least
one candidate; no absent operation name or necessary-constraint hole was found.

This script is a static screen, not the core resolver: it does not validate schema defaults,
derived facts, priorities, layout hooks, physical strides, launch rejection checks, fusion
legality, adapter site attachment, or executable gfx1201 code-object coverage. Its input logs
are under `/tmp` as recorded in JSON; preserve those or supply equivalent fresh logs before
reproducing. Run `python3 results/native-image-migration-20261110/gfx1201-static-candidates.py`.

The high-row MXFP4 geometry satisfies `cGemmMxfp4A8Tiled`: M >= 1, K divisible by 64,
N divisible by 16, `dtype=mxfp4a8`. Qwen width4096/FFN12288 and Krea width6144/FFN16384
satisfy this. BF16 attention rows exist for head_dim128 and GQA1/4, including
`attn_dense_ref_bias` for identity edit. Modulated norm rows accept widths4096/6144
(group128, <=8192). This is necessary coverage only.

A production selector test needs an isolated declaration-only plugin or harness. Existing
`rad-convert` host runs strip device rows (`core/plugin/loader.cpp:420` onward) because no
card is visible, so adding a GPU plugin to that home would not itself prove device resolution.
No shared build slot was granted during this audit; compilation was not started.

## Prioritized qualification blockers

1. **Current ABI/device artifact is unqualified.** Current source ABI is 37. The deployed Comfy
   ctypes wrapper (`experiments/krea2_mxfp4/probe_r9700.py`) explicitly requires ABI15 and loads
   `/opt/radiance/build/radiance_home/kernels/libr4d.so`, whose timestamp is 2026-10-20. Do not
   replace that file as part of a native build. Keep a separate ABI37 native plugin/home and
   verify its gfx1201 code objects and kernel symbol coverage. Timestamp is not a source hash.
2. **Production resolver and layout coverage remain pending.** Pure host registration sources
   are explicitly separated in `libr4d/CMakeLists.txt` (`R4D_DECLARATION`). The smallest next
   host test should load current architecture plugins, a declaration-only current r4d plugin
   whose launch/init functions fail if called, and current core selector, with `instances=false`.
   Feed source encodings and check every band, weight layout, adapter site and dtype. Do not
   reinterpret a fake backend as GPU execution. Missing device code coverage must be tested
   separately against the real isolated plugin.
3. **Native/deployed numerical parity is not established.** Current native plain execution views
   narrow F32 source tensors to BF16 (`core/build/rad_builder.cpp:208` onward). Krea and Kroma031
   retain 174 F32 and 10 BF16 logical source weights; Kroma03 retains 184 BF16. Main DiT RMS
   gains are BF16 views, fusion/refiner norm gains F32 views. Comfy RMSNorm evaluates its gain
   addition and normalization in F32, then rounds the result to input dtype. Native mod norm uses
   `norm_once=1`, which avoids an extra BF16 rounding before multiplying the gain. The deployed
   loader requests model dtype BF16, so source narrowing alone does **not** prove a deployed
   precision discrepancy. Observe actual loaded deployed parameter dtypes before deciding parity.
4. **LoRA semantics need actual-path comparison.** Runtime attachment reads the GEMM activation
   buffer: for MXFP4 that is E4M3 codes plus group128 scales (`core/lora/declare.cpp:255` onward).
   Shrink supports that grid; generator expand selects `lora_expand_mm`, explicitly rounding its
   F32 shrink intermediate to BF16 before WMMA. Comfy applies patches through weight casting /
   dequantization and can requantize patched MXFP4 weights. A runtime additive delta on coded
   activations and a patched/requantized weight are not generally numerically identical. Required
   checks include actual deployed LoRA route, adapter keys/row parts, ranks/scales, base-to-adapter-
   to-base transitions, and identity edit references. Host name matching does not settle this.

## Arithmetic boundaries that are shared, not proven migration differences

The deployed `R9700MXFP4.linear` already calls `r4d_rad_quant_act_fp8` with group128 and
`r4d_gemm_mxfp4a8_tiled`, with the same fragment permutation, scale transpose and row exponent
maximum used by native MXFP4 layouts. The checkpoint's weight-only quantization metadata does
not mean its deployed inference leaves activations BF16.

`r4d_mxfp4.h` folds weight blocks into E4M3 relative to a row maximum exponent: differences
through 8 are exact; 9..12 can round; >=13 vanish. FP8 activation quantization and this weight
fold differ from ideal BF16 dequantized GEMM, but are shared by the deployed wrapper. They
must be represented in the numerical oracle instead of being mislabeled native regressions.
The native resolver can select skinny/decode kernels at small row counts while the deployed
wrapper forces the tiled kernel; arithmetic/rounding parity across these rows is pending.

## Smallest isolated GPU qualification proposal (not executed)

Preserve the active LLM process and KV. Acquire a separate image lease with an explicit hard
allocation cap; refuse before allocation if the live budget cannot admit it. Do not restart,
unload, shrink KV, or load a whole model for these checks.

Start with one op at a time and a **512 MiB lease**. This is a proposed cap, not measured peak.
The largest Krea packed gate/up matrix [32768,6144] is 96 MiB codes + 6 MiB E8M0 scales;
at M257 its BF16 output is about 16.1 MiB. Inputs, FP8 codes/retiles/scales and rank64 adapter
pools fit comfortably below the proposed cap if a dense full-weight GPU oracle is forbidden.
A full BF16 dense oracle alone would add 384 MiB; compute reference tiles on the CPU instead.
Account for scratch and allocator/runtime residency and enforce the cap before running.

Use canonical installed checkpoint row slices first (N256, real K4096/6144/12288/16384) at
M1/8/9/64/65/128/129/257 to cross selector bands. Compare canonical codes/exponents and
relayout round trips before arithmetic. Then compare native selected GEMM against the deployed
forced-tiled route on identical BF16 inputs, recording selected kernel, tune parameters,
activation codes/scales, output L2/max error and BF16 disagreement. Separately compare against
an ideal dequantized reference with the shared FP8/fold error labeled.

Next qualify real widths4096/6144 modulated norms, F32/BF16 gain variants, QK normalization /
rotary, dense GQA1/4 attention and BF16-rounded identity bias, then rank16/64 LoRA packed/plain
sites and base-adapter-base behavior. Only after these pass should a separately admitted full
native denoiser/image/edit run be designed. Checkpoint bytes (3.71 GiB Qwen, 7.62 GiB Krea/
Kroma031, 7.02 GiB Kroma03) are lower bounds only; they exclude activations, layouts, scratch,
VAE and allocator overhead. No full-model VRAM admission value has been established here.
