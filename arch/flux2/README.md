# FLUX.2 Klein 4B native foundation

This is an offline C++ contract for the installed production FLUX.2 Klein 4B
Q4_K_M denoiser. It is **not an executable inference plugin**. The production
`pytorch-flux2` profile remains unchanged. `arch/flux3` is a different model and
is not used here.

The code provides strict name, shape, rank and original per-tensor dtype
admission; spans into the read-only GGUF mapping; a denoiser stage declaration;
the resolution-dependent sigma schedule; ordered reference position IDs;
reference letterbox geometry; remote conditioning left padding; /16 latent
packing; and a host Euler reference. None of these claims image generation,
kernel parity, GPU validation, or production readiness. Binding checks the
container profile and complete tensor schema, not the identity of weight values.

## Source evidence

Traced locally on 2026-11-11, without importing Python or loading weights onto a
device:

| Source | Observed contract |
| --- | --- |
| `inference_service/models/flux2.py` | Remote text encoder on port 8200; each ordered reference uses `fit_reference_tensor(..., 1024, 16, method="lanczos")`, VAE encode, then `ReferenceLatent`; `BasicGuider`, custom scheduler and Euler |
| `inference_service/workflows/flux2_klein.py` | Exact GGUF/Flux2 VAE filenames; default four steps; request order for references; output limit 1536 squared; tiled VAE decode 512/64 |
| `deploy/llama-swap/profiles/pytorch-flux2.json` | Current Python workflow/profile boundary; left untouched |
| `/code/ComfyUI/comfy/model_detection.py:264` | Global modulation, biasless linears, SiLU gated MLP, theta 2000, four 32-wide RoPE axes, reference method `index`, reference index scale 10, text axis 3 |
| `/code/ComfyUI/comfy/ldm/flux/model.py` | Distinct image/text double streams, then joint single streams; references appended after generated image; joint order text/image/references; references use current timestep; final output removes reference rows |
| `/code/ComfyUI/comfy/ldm/flux/layers.py` | Sequential attention/MLP residuals in double blocks; fused QKV+gated MLP input and parallel output in single blocks; timestep sinusoid width 256 and multiplier 1000; final modulated LayerNorm |
| `/code/ComfyUI/comfy/model_base.py:1089` | Remote conditioning is left-padded with zero vectors to at least 512 rows, never truncated |
| `/code/ComfyUI/comfy_extras/nodes_flux.py:37` | Empty latent shape `[1,128,height/16,width/16]` |
| `/code/ComfyUI/comfy_extras/nodes_flux.py:183` | Empirical-mu scheduler, branch at image sequence length 4300, steps+1 sigmas ending at zero |
| `/code/ComfyUI/comfy_extras/nodes_edit_model.py:6` | `ReferenceLatent` appends reference latents, preserving order |
| `inference_service/torch_runtime.py:105` | Uniform fit and centered black padding, Python ties-to-even rounding |

Installed checkpoint:
`/code/ComfyUI/models/diffusion_models/flux-2-klein-4b-Q4_K_M.gguf`,
2,604,311,104 bytes. GGUF architecture metadata says `flux`; distinguishing
Klein 4B therefore requires the tensor schema rather than this generic string.
The tensor payload extent is 2,604,300,288 bytes. The 149 tensors are:

| Stored dtype | Count |
| --- | ---: |
| F32 | 60 |
| BF16 | 9 |
| Q4_K | 50 |
| Q5_K | 30 |

Shapes establish hidden width 3072, 24 heads of 128, text width 7680,
five double blocks, twenty single blocks, and MLP width 9216. The schema
preserves actual Q4_K/Q5_K selection at every block, F32 Q/K norms, and BF16
embedders/modulation/output. It rejects substituted dtypes, extra tensors,
missing tensors, duplicate names and altered shapes. No dequantization or
precision change occurs. The installed Q8_0 sibling is deliberately rejected.

## Host verification

Run from any directory:

```sh
bash /opt/radiance/tools/flux2/check-host.sh \
  /code/ComfyUI/models/diffusion_models/flux-2-klein-4b-Q4_K_M.gguf
```

The script creates an isolated temporary C++ build, runs the focused host tests,
and reads only the checkpoint header/directory. It neither reads tensor payload
contents nor launches an inference runtime. It removes temporary binaries on
exit. The probe reports unsupported execution explicitly.

The four-step 1024-square schedule is approximately
`[1, 0.96738404, 0.908143938, 0.767199934, 0]`. Tests compare against independent
scalar equation fixtures with float tolerance; bitwise PyTorch/GPU parity has
not been measured. The stage declaration is a host description, not a graph
submitted through `rad_decl_*`.

Host helper bounds are explicit: output grids at most 9216 tokens, reference
grids at most 16384 tokens each, and remote text at most 65536 rows. These are
staging admission limits, not measured production maxima. There is no borrowed
FLUX3 limit of ten reference images; callers must admit aggregate conditioning
memory before allocating a device graph. The helpers support one image lane.

## Work remaining before native inference

1. Build and register the actual RAD denoiser graph with exact double/single
   residual structure, global modulation and Q/K RMSNorm/RoPE; audit device
   operations against the declared semantics.
2. Execute preserved Q4_K and Q5_K weights through verified native kernels or
   an explicitly approved precision-preserving loader/execution route. This
   foundation does not assume generic quant kernels match ComfyUI's dequantized
   arithmetic or silently relabel GGUF bytes as another format.
3. Bind and validate the exact Flux2 VAE checkpoint, its latent packing and
   normalization, Lanczos image fit, encode, and tiled 512/64 decode. The local
   VAE file exists (336,211,292 bytes); its graph/payload has not been validated
   by this tool.
4. Integrate the existing C++ macpro conditioning RPC, keeping its 7680-wide
   remote tensor contract, reference order, sampler, request semantics and
   configuration-based admission. The host helper does not make an HTTP call.
5. Match seeded production noise, timestep-to-model conversion, tensor
   accumulation/rounding and full Euler/VAE output against actual production
   receipts, then validate GPU memory, correctness, speed and images. Host
   arithmetic tests do not establish those properties.

## Source hashes

SHA256 of the small source files read for this trace (not checkpoint payloads):

```text
5d4d329a5105f72113bbcad2f767cb46adbca1bd66799ca0563377c0c94693f5  inference_service/models/flux2.py
e85bea7e309f3821b6e21d881b4f1bcd9eb4747e652264ba56b596d51ee96cd7  inference_service/workflows/flux2_klein.py
8eb52fa9c068a0b8ba86285d28cdc89fc002406e14340bf199e80f48cb9d6bad  deploy/llama-swap/profiles/pytorch-flux2.json
b24635f2d8087844766f9583e3b9bbeba0938223018a20e6649da2e0f7d54368  /code/ComfyUI/comfy/ldm/flux/model.py
d7ee59e51234766a03834471eee4adc2152cd39248fc39d4e70bb1b3ba8b6a5e  /code/ComfyUI/comfy/ldm/flux/layers.py
71c9d804a9acfb7a828fecb8fcc4b93e28f4417f0c4259a68910f4027059741f  /code/ComfyUI/comfy_extras/nodes_flux.py
4189c5df787a5d685ac1da86193321a32dda0b9f40a5395176d65a1c1e62a47d  /code/ComfyUI/comfy/model_detection.py
8f012cea828736e9fe1ac1753f67dfdbeade79cfeba48d5bc26d4c58549ed759  /code/ComfyUI/comfy/latent_formats.py
```
