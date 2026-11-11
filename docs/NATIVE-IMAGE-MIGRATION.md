# Native image inference migration

Requested 2026-11-10: replace local Python image inference with native Radiance
execution for the llama-swap catalog. The user explicitly selected keeping Mac
text/vision and VAE services over HTTP. This expands the earlier Qwen-only scope;
it does not authorize restarting/unloading live services or discarding LLM KV.

Status: incomplete. No production image workflow has been switched by this work.
The compatibility changes below do not establish checkpoint, GPU or image parity.

## Serving path confirmed from source

The text path is llama-swap HTTP proxy → native Radiance HTTP server. The configured
Python entrypoint is a launcher, not an LLM inference implementation:

- `deploy/llama-swap/config.yaml` launches `python -m inference_service` with a
  Radiance profile and llama-swap's allocated `${PORT}`.
- `inference_service/__main__.py` resolves the native command and either execs it
  or starts it under the shared GPU budget supervisor in `dynamic_budget.py`.
- `deploy/llama-swap/profiles/radiance-qwen-amd.json` supplies the executable,
  model, native HTTP host/port, serving parameters and kernel environment.
- `core/server/server.cpp` registers the native HTTP routes. The image equivalents
  already exist in `core/server/images.cpp`; forwarding HTTP alone is not a native
  model implementation.

Production image profiles select `kind: pytorch`. `inference_service/pytorch.py`
owns their HTTP/queue lifecycle and sends newline JSON over persistent pipes to
`pytorch_worker.py`. Workflow/model classes import installed Comfy inference
libraries. The old `config.comfyui.yaml` is a separate legacy path through a
ComfyUI HTTP engine and is not the production catalog inventory.

Target: llama-swap HTTP → Radiance native HTTP/workflow/driver → native GPU
inference; native HTTP tensor adapters call explicitly configured Mac auxiliaries.
Local Python workers and per-request SSH commands must disappear from that route.
Offline conversion/development tools are separate from inference execution.

User update, 2026-11-10: Mac auxiliaries use the authenticated public router at
`http://192.168.2.191:8000`, with `/vae` for all VAE identities; SSH is no longer
needed. Native C++ encode/decode tests passed at 64×64 for all five configured
VAE fingerprints. The authenticated public `/encode` route returned 404 and
its model routing is pending. See [public-vae-native-http.md](../results/native-image-migration-20261110/public-vae-native-http.md).

## Catalog and required native behavior

Inventory from `deploy/llama-swap/config.yaml` and its referenced workflow source,
not a claim about live process residency. None of these entries is qualified for
native replacement yet. Preserve aliases, output sizes, reference preparation,
seeds, schedules, LoRAs, errors, cancellation and GPU admission.

| Model IDs | Production identity/behavior | Native implementation gap |
| --- | --- | --- |
| `qwen-image`, `qwen-edit` | Qwen Image 2.1 Quark MXFP4; 25 steps; Mac conditioning/VAE; ordered edits up to 16 references | Native driver and architecture are connected and host-tested; qualify public encoder, exact checkpoint, scheduler and real generation/edit parity |
| `kreation`, `kreation-full`, `spaceship` | Krea Turbo Quark MXFP4, configured LoRA stacks; different canvas defaults; spaceship style/expansion controls | Native text-to-image driver, remote taps/VAE and rebalance are host-tested; qualify public encoder, GPU checkpoint, workflow defaults and LoRA behavior |
| `krea2-edit` | Krea Turbo Quark MXFP4 reference conditioning | Preserve its separate reference-conditioning path; text-only Krea support is insufficient |
| `kroma`, `kroma-031` | Distinct Kroma 0.3/0.3.1 Quark MXFP4 checkpoints; 12/8 steps; different latent/decode choices | Preserve checkpoint identities and per-workflow behavior over native Krea support |
| `kroma-enhance` | Kroma 0.3 image-to-image; preserves dimensions; denoise 0.25 | Native latent initialization, truncated noise/sigma path and image enhancement contract |
| `krea2-anygles`, `krea2-anygles-loras` | Camera yaw/elevation/distance; SAM body geometry, spatial conditioning, Anygles rank-32 adapter | Native geometry and camera control graph plus LoRA composition; generation alone is insufficient |
| `flux2` | FLUX.2 Klein 4B Q4_K_M; four-step schedule; ordered latent references | Native exact FLUX.2/GGUF graph and scheduler; bundled FLUX.3 is not a substitute |
| `firered-edit` | FireRed 1.1 INT8 ConvRot plus Lightning eight-step LoRA; up to three references; shift 3.1 | Exact native FireRed graph, quantization, conditioning and LoRA route |
| `moss` | MOSS SFT INT8 ConvRot; shift 5, skip-layer guidance layer 22, CFG 3, SGM-uniform | Native exact graph/quantization and guidance/scheduler behavior |
| `z-image` | Z-Image Turbo INT8 ConvRot; local Qwen3-4B encoder and AE | Native graph, encoding and exact quantized checkpoint |
| `esrgan-upscale` | `4x-ESRGAN.pth`; fixed 4x; alpha preserved; no steps/size override | Native ESRGAN weight import, tiled network execution and alpha handling |

`ltx-text-video` and `ltx-image-video` are also Python-backed catalog entries, but
serve `/v1/videos`, not image generation. Keep their migration separate and retain
the explicitly paused LTX Mac encoder work. Native LTX architecture presence is
not parity for these workflows' two-stage AV schedules/refinement.

The existing native image plugins commonly describe BF16/block-FP8 paths. The
shared linear layer also supports MXFP4, but that fact does not prove compatibility
with the installed single-file Quark diffusion checkpoints. Do not convert to a
different precision or model identity and advertise the result as a completed
migration without an explicit decision and parity evidence.

## Implemented compatibility changes

- Native image JSON and multipart requests accept the existing `steps` spelling
  (integer 1..100), alongside native `num_inference_steps` (1..200).
- Sending both requires equal non-null values. Both obey fixed-schedule checks;
  errors identify the field actually supplied. Null retains native optional-field
  behavior.
- Repeated multipart scalar fields and masks are rejected; repeated image parts
  remain ordered references. This preserves the Python service's scalar duplicate
  refusal rather than silently overwriting an earlier value.
- `tests/images_test.cpp` covers dispatch, conflict/range/type refusals,
  fixed-schedule behavior and multipart parsing. Its fake generator checks API
  behavior only; it does not execute models.

Validation on 2026-11-10: `cmake --build build --target images_test -j 4`
completed; `ctest --test-dir build -R '^images_test$' --output-on-failure`
passed (0.11 seconds for the test). No live service reload, GPU model run or
production router change was performed.

## Native components added on 2026-11-10

`core/gen/qwen_pipeline.{h,cpp}` now implements a standalone C++ auxiliary pipeline:
bounded, duplicate-checked configuration; explicit remote providers; ordered RGB
reference preparation; grid rounding and black letterboxing (including the
different explicit-canvas centering); VAE reference encoding; conditioning; zero
latent allocation; and VAE decode/pixel conversion. Calls use native HTTP clients,
owned tensors and cancellation checks. No Python or SSH process is invoked.

The serving bridge, generator driver and Qwen architecture accept explicit
`--image-aux-config` settings. Krea text-to-image has equivalent initial wiring,
including twelve-tap conditioning, rebalance presets and VAE latent layout
conversion; Krea image editing remains pending. Host tests cover these paths
with fake inference passes. Native VAE requests have also passed small live
checks through the authenticated router for all five configured fingerprints.
Public conditioning routing, GPU execution, preprocessing/EXIF and generated
image parity still require qualification on real requests.

`core/format/checkpoint.cpp` now recognizes the actual local diffusion format
`quark_ocp_mxfp4_group32_even`, validates its complete layer manifest and reads
its `_mxfp4_scale` planes as E8M0. Packed codes remain byte-identical; excluded
floating-point tensors retain their original dtype. Missing manifests/exponents,
shape/dtype disagreement, duplicate/unlisted tensors and NaN exponents are refused.
This supports the exact deployed artifact encoding, independently of the remaining
graph/name-map, auxiliary and driver integration.

Read-only native source checks compared first/middle/last code and exponent rows
of every packed weight in the four installed artifacts:

| Artifact | Packed weights | Sampled rows | Result |
| --- | ---: | ---: | --- |
| Qwen Image 2.1 | 192 | 576 | Exact bytes |
| Krea Turbo | 240 | 720 | Exact bytes |
| Kroma 0.3 | 240 | 720 | Exact bytes |
| Kroma 0.3.1 | 240 | 720 | Exact bytes |

Receipts: [source-validation.json](../results/native-image-migration-20261110/source-validation.json)
and the accompanying per-source logs. These checks do not hash entire artifacts,
execute a model, allocate GPU memory or establish numerical/image/LoRA parity.
The source-test metadata directory contains a minimal geometry placeholder for
the reader test only; it is not a deployable model configuration.

After rebuilding the affected native objects and relinking, `checkpoint_test`,
`qwen_pipeline_test`, `provider_wire_test` and `images_test` all passed. The actual
staged adapter configuration was also parsed by the native test. See
[host-tests.log](../results/native-image-migration-20261110/host-tests.log).

## Required completion evidence

Implement and validate exact checkpoint operations/components first, then exercise
generation/edit requests through llama-swap with saved decoded outputs and model
identities. Include ordered multi-reference inputs, explicit/automatic canvas,
defaults/overrides, LoRAs, deterministic seed checks, admission, disconnect,
cancellation and failure recovery. Measure actual VRAM and LLM coexistence before
changing matrix residency rules. Host tests alone cannot qualify GPU execution.

Only replace router commands after each workflow passes those checks and a live
switch is authorized. An incomplete workflow must stay on its existing route;
there must be no hidden Python fallback inside an advertised native route.
