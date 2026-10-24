# PyTorch workflow services

## Decision and boundaries

Unsloth checked at upstream commit `b276691bb5aad4e192f56d6c0d7c11c399558c7b`
(2026-10-24). Its `studio/backend/core/inference/diffusion_lora.py`,
`supports_lora()`, rejects GGUF + Diffusers LoRAs. The native engine's
`_NATIVE_LORA_FAMILY_TOKENS` excludes Krea. This is a source-level blocker for
our existing Krea-2-Turbo Q4 GGUF plus three adapters, not a claim that all
Unsloth Krea inference is unsupported. INT8/FP8 bake or dense weights would be
a different deployment and require separate AMD/memory validation.

Source: https://github.com/unslothai/unsloth/blob/b276691bb5aad4e192f56d6c0d7c11c399558c7b/studio/backend/core/inference/diffusion_lora.py#L673

Implement an intermediate PyTorch backend that reuses installed Comfy inference
libraries and specific node methods. Do not launch Comfy's HTTP server, UI,
prompt queue, history store, graph executor, or arbitrary node discovery.
This is not yet a standalone distribution of those libraries; keep their
licenses and installed source intact rather than copying code without provenance.

- llama-swap owns public routing, aliases and process residency.
- The workflow API owns request validation, bounded admission, timeouts and responses.
- One private worker owns loaded tensors and executes an explicit Python pipeline.
- The model layer (`inference_service/models/krea2.py`, later
  `qwen_image_2_1.py`, etc.) owns model-specific inference operations.
- The workflow layer (`inference_service/workflows/kreation.py`, etc.) sits
  ABOVE the model layer and explicitly composes its engine, adapters and
  inference sequence. Multiple workflows can reuse a model engine implementation.
- Shared modules can include kernels, loaders, encoders, quantization and
  model-specific inference primitives as well as API/process infrastructure.
- JSON service profiles contain deployment settings only: interpreter/library
  paths, module selection, queue limits and process timeouts. No JSON recipes.
- Clients select a named workflow using OpenAI's `model` field. Clients cannot
  replace weights, adapters or execute arbitrary graphs.

Krea adapter order follows actual graph edges: base -> RLY adapter (0.8) ->
PornKrea2 (0.8) -> realism_engine (1.2). Node numbering/display titles are not
execution order. Preserve the remote Mac Krea encoder, Euler/simple, CFG 1,
8 steps, 768 square and tiled VAE decoding.

## Progress

- [x] Audit current upstream Unsloth's exact quantization/LoRA gates.
- [x] Identify the existing Krea graph's execution order and inference primitives.
- [x] Add separate Python Krea model and Kreation workflow layers, plus a persistent worker.
- [x] Add thin API with shared bounded queuing and safe cancellation/worker ownership.
- [x] Verify configuration and lifecycle/error paths with CPU tests (23 passing).
- [x] Run real AMD inference with the exact three adapters and defaults: 768x768 PNG,
  8 steps, seed 42, 40.002 seconds for generation. Artifact: `build/pytorch-validation/kreation.png`.
- [ ] Document launch/integration and remaining workflow migrations.

Do not restart the running router to install this experiment. Stage a separate
profile and validate it in isolation. GPU validation must respect existing model
residency; record any unload explicitly. Do not claim the other workflows have
migrated on the strength of Krea alone.

## Staged implementation and operation

The Krea service is staged, NOT registered in the live router. The deployed
Comfy services remain the current production implementation. No running service
has been restarted, unloaded or replaced by this work.

Deployment profile: `deploy/llama-swap/profiles/pytorch-krea2.json`. Its JSON
contains only deployment choices; the entire workflow is readable Python.
The public model ID for this staged service is `kreation`.

```sh
build/llama-swap/venv/bin/python -m inference_service \
  --config deploy/llama-swap/profiles/pytorch-krea2.json --check

# Only after arranging GPU residency; binds loopback only:
build/llama-swap/venv/bin/python -m inference_service \
  --config deploy/llama-swap/profiles/pytorch-krea2.json --port 18620

curl http://127.0.0.1:18620/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"kreation","prompt":"A blue ceramic cup","seed":42}'
```

The API uses the existing pinned aiohttp environment; its private tensor worker
uses the already installed ROCm PyTorch environment at `/code/ComfyUI/.venv`.
Installed source revisions: ComfyUI `f7fc7244898ecf29805408c881dd50c95290e337`,
ComfyUI-GGUF `373048b8403a7820620065210a691263d4da0a61`. This intermediate
backend depends on those libraries and existing weights; it does not vendor or
repackage them. The Mac encoder tunnel at loopback port 8201 is also required.

Only prompt, seed, size and steps are generation overrides. The workflow fixes
weights, LoRAs, CFG, sampler and scheduler in Python. `n=1`, `b64_json`, and
quality `auto`/`standard` are supported. Defaults: 768x768, 8 steps; size ceiling
is 1,048,576 pixels with each dimension <=1536 and divisible by 16. Images are
returned inline without filesystem output/history endpoints.

Admission allows one active plus four waiting requests. Cancellation, execution
timeout or inference/protocol failure stops the private worker before releasing
admission; the service then fails readiness. It does not secretly restart a
worker and reload GPU weights. Unload/load the service to recover. Linux parent
death protection and process-group cleanup also apply. This cancellation policy
discards that worker's loaded weights; graceful cooperative GPU cancellation can
be added separately if it can prove work has stopped.

`python -m unittest discover -s tests/inference -v` passes 23 CPU tests,
including actual pinned llama-swap lifecycle checks with fake engines and the
new worker protocol, reuse, queue limit/expiry, crash, disconnect and timeout
paths. These tests do not prove GPU/ROCm inference compatibility.

Live AMD validation is pending. Automatic approval review rejected concurrent
startup: the current Radiance process leaves about 7 GiB of free VRAM while
Krea's GGUF alone is 7.4 GiB, before adapters and activations. No worker was
started. Approval to unload Radiance is needed before that test; unloading loses
its in-memory KV cache. Keep the router running throughout.

After real Krea inference passes, register the service with llama-swap in its
exclusive group during an authorized config reload. Then migrate Qwen Image 2.1
(generation and edit workflows above its own model engine), Flux2, Kroma and
Moss individually, and inventory full-profile/edit/video variants separately.
Do not create placeholder model engines or claim they are migrated until their
actual inference paths are implemented and tested.


## Expanded migration inventory (user authorized 2026-10-24)

Radiance was explicitly unloaded for validation; its prior KV cache was discarded.
The llama-swap router remains running. The user authorized implementing all other
workflows. Active registries and archived API exports were inspected; repeated
copies and saved prompt/seed changes are not separate workflows. Old graph JSON
is evidence for migration, never input to the new inference runner.

| Python workflow | Model engine | Implementation / real GPU verification |
| --- | --- | --- |
| kreation (Q4, Mac encoder) | Krea2 | Implemented / passed defaults |
| qwen_image | QwenImage2_1 | Implemented / passed defaults |
| qwen_edit | QwenImage2_1 | Implemented / passed defaults |
| flux2_klein | Flux2 | Implemented / passed defaults |
| kroma_031 | Krea2 architecture | Implemented / passed defaults |
| moss_image | MossImage | Implemented / passed defaults |
| kreation_full (FP8, local encoder) | Krea2 | Implemented / pending GPU validation |
| kroma (0.3, CPU encoder) | Krea2 architecture | Implemented / pending GPU validation |
| krea2_edit | Krea2 identity-edit operations | Implemented / pending GPU validation |
| ltx_text_video | LTX2_5 | Implemented / pending GPU validation |
| ltx_image_video | LTX2_5 | Implemented / pending GPU validation |
| firered_edit | FireRed | Implemented / pending GPU validation |
| krea2_anygles | Krea2 camera/control operations | Implemented / pending GPU validation |
| krea2_anygles_loras | Same Krea2 engine, different adapter sequence | Implemented / pending GPU validation |
| kroma_enhance | Krea2 architecture | Implemented / pending GPU validation |
| chroma_hd | Chroma | Implemented; checkpoint absent from installed model folder |
| esrgan_upscale | ESRGAN | Implemented / pending GPU validation |
| spaceship | Krea2 + optional prompt expansion | Implemented / pending GPU validation |

Archived Qwen local-encoder INT8 exports refer to
`qwen_image_2.1_int8_convrot.safetensors`, absent from the installed model folder.
Preserve that distinct configuration explicitly if implementing its local variants;
do not silently replace it with Q4 and call it the same workflow. Current full
registry Qwen workflows already use Q4 + remote encoding; those deduplicate into
the active generation/edit pair.


All 18 named workflow implementations in the inventory now exist as Python.
Two additional modules preserve archived local-encoder/INT8 Qwen variants;
those need the absent original INT8 transformer before GPU validation.
No model substitutions were made. Optional spaceship styling/prompt expansion,
LTX prompt expansion, Anygles camera controls and ESRGAN alpha handling are
implemented explicitly rather than interpreted from source graphs.

The first six image workflows passed real GPU inference. Detailed default-run
results and PNGs: `build/pytorch-validation/images-default/results.json` plus
`build/pytorch-validation/kreation.json`. The expanded GPU sweep is in progress;
implementation is not yet a declaration that every path has passed inference.


The operator confirmed deletion of Chroma and the old INT8 Qwen transformer.
`pytorch-chroma-hd.json`, `pytorch-qwen-image-local.json` and
`pytorch-qwen-edit-local.json` now have `enabled: false` and a reason. Both the
API launcher and the direct worker reject disabled profiles before importing GPU
libraries. The working Qwen Image 2.1 Q4 generation/edit pair remains enabled.
`config.pytorch.yaml` stages 17 enabled Python workflows plus Radiance; it
retains all six original image-service names as aliases and excludes the three
disabled profiles. The pinned router validates this 18-entry configuration.
Video is exposed through `/upstream/<workflow>/v1/videos`, because pinned
llama-swap v266 does not dispatch `/v1/videos` by body model name. This uses its
existing passthrough, not an extra routing component.
