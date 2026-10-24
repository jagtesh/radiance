# Python model engines and workflows

## Paused: move both LTX encoders to the Mac

**Operator paused this work on 2026-10-24. Do not resume automatically.**
Both LTX encoders remain local. Existing remote Qwen/Flux2/Krea2/Moss encoders
are unchanged. No Mac deployment, tunnel, routing or service changes were made.

The intended follow-up is to reuse `~/code/qwen-remote-encoder` and its existing
binary metadata + safetensors protocol for both prompt expansion and LTX text
conditioning, with endpoint/device settings in service configuration. Validate
conditioning tensors before switching either video workflow.

Blockers found during read-only discovery and a tiny synthetic kernel check:

- The Mac has 64 GiB unified memory but only about 7.8 GiB disk space free.
  Its Data, Dev and LLM Library volumes share that capacity. The matching local
  INT8 ConvRot checkpoints total about 20 GiB: the LTX-specific Gemma 4 12B
  encoder with projections (~15 GiB) and Gemma 4 E2B prompt expander (~4.9 GiB).
  Arrange an alternate location or roughly 25 GiB free before copying weights.
- Installed Mac PyTorch 2.14.1 provides MPS, and the existing encoder runtime's
  `lt.py`, `gemma4.py` and `ops.py` hashes match the Linux copies. However, a tiny
  INT8 ConvRot test hits unsupported MPS `aten::_int_mm`. Resolve and measure
  this path (a correct Metal implementation or a validated alternative) before
  claiming compatible or fast inference. CPU fallback was suggested by Torch
  but has not been enabled or benchmarked.

Resume checklist, after the operator explicitly resumes:

1. Resolve storage and INT8/MPS compatibility without disturbing current encoders.
2. Implement both operations using the existing remote service/transport approach;
   keep endpoint and deployment settings config based.
3. Preserve the exact LTX-specific checkpoint, tokenizer, hidden-state processing,
   learned audio/video projections and conditioning metadata. Generic Gemma chat
   output or ordinary embeddings are not a substitute.
4. Validate shape, dtype, finite values, metadata, and numerical agreement against
   a local reference for positive/negative conditioning; test prompt expansion
   both without an image and with image guidance.
5. Switch profiles only after validation, then check both video workflows. Preserve
   resident Radiance/KV and do not restart services as part of resuming by default.

## Architecture

```text
Clients (LLM, image/edit, explicit video API)
  -> llama-swap (model IDs/aliases, dispatch, readiness, process residency)
    |-- LLM -> Radiance inference server
    |           |-- native admission queue, scheduler and cancellation
    |           `-- generation, context allocation and in-process KV cache
    `-- Image/video -> Python workflow service
                       |-- bounded admission queue, deadlines and cancellation
                       `-- private PyTorch worker (pipes)
                           -> workflows/*.py (explicit workflow sequence)
                             -> models/*.py (reusable model operations)
                               -> shared inference libraries and kernels
                               -> local encoders or existing remote Mac encoders
```

These are sibling branches immediately below llama-swap. The Radiance profile
launcher resolves file-based settings and replaces itself with the native server
using `exec`; it adds no workflow HTTP service or second inference queue.
Radiance owns its LLM admission queue, scheduling, generation and KV cache.
The image/video workflow service owns its bounded queue and worker lifecycle;
its Python workflow composes the model engine. Mac text encoding is a dependency
of selected media workflows; both LTX encoders remain local while their migration
is paused.

llama-swap owns routing and process residency, not either backend's inference
queue or Radiance's KV cache. Router concurrency limits govern proxy admission;
the backend queues govern inference admission and scheduling. The current
matrix policy permits Radiance plus one selected light image backend, or multiple
light image backends without Radiance; other workflows unload their peers. See
[allowed combinations and manual controls](COEXISTENCE.md).
Stopping or unloading Radiance destroys its in-memory KV cache. Router reloads
can also retire backends; a live router alone does not preserve that cache.
Cache-preserving redeploy/restoration remains unvalidated. Representative
Radiance/Qwen coexistence has passed; the full allowed matrix is not GPU-validated.

The workflow layer sits ABOVE the model layer. A workflow is readable Python:
load its engine, attach its adapters, prepare conditioning/latents, sample,
decode and return media. There is no JSON recipe interpreter, graph executor,
arbitrary node discovery, Comfy HTTP server or WebUI. Multiple workflows can
reuse a model-engine implementation while remaining separate services with
independent residency and queues. Kroma uses the Krea architecture; it does not
need a duplicate architecture implementation.

`inference_service/models/` owns model-specific operations. `models/diffusion.py`
shares diffusion loading, sampling and VAE primitives. `torch_runtime.py` shares
library setup, remote-encoder tensor transport and image conversion;
`text_generation.py` shares prompt generation. Existing ROCm/Comfy Kitchen
kernels and quantized model operations remain reusable library dependencies.
`common.py`, `image_requests.py`, `camera_requests.py`, `video_requests.py`,
`pytorch.py` and `pytorch_worker.py` own admission, validation and process/pipe
infrastructure. Workflow modules choose which primitives to compose.

JSON service profiles contain deployment settings only: interpreter/library
paths, workflow module, queue bounds and timeouts. Model weights, ordered LoRA
stacks and sampling choices live in workflow Python as explicitly requested.
Clients select the workflow through the OpenAI `model` field; they cannot choose
arbitrary checkpoint paths, adapters or graphs.

## Migration inventory

Active and archived registries were inventoried. Copied API exports and saved
prompt/seed differences were deduplicated. Source files remain intact for
reference/rollback; the new runtime never interprets those graph files.

| Workflow ID | Workflow module | Model engine | Real GPU status |
| --- | --- | --- | --- |
| kreation | kreation | Krea2 | Passed Q4 + three LoRAs, 768 square, 8 steps |
| qwen-image | qwen_image | QwenImage2_1 | Passed Q4, 1024 square, 25 steps |
| qwen-edit | qwen_edit | QwenImage2_1 | Passed Q4, 512 square reference, 25 steps |
| flux2 | flux2_klein | Flux2 | Passed Q4, 1024 square, 4 steps |
| kroma-031 | kroma_031 | Krea2 architecture | Passed Q4, 1024 square, 8 steps |
| moss | moss_image | MossImage | Passed INT8, 1024 square, 30 steps |
| z-image | z_image | ZImage | Passed INT8, CPU text encoder, 1024 square, 8 steps |
| kreation-full | kreation_full | Krea2 | Passed FP8/local encoder, 1024 square, 8 steps |
| kroma | kroma | Krea2 architecture | Passed 0.3/CPU encoder, 1024 square, 12 steps |
| kroma-enhance | kroma_enhance | Krea2 architecture | Passed input-image enhancement, denoise 0.25 |
| krea2-edit | krea2_edit | Krea2 identity operations | Passed INT8/identity LoRA, 840x1256, 10 steps |
| firered-edit | firered_edit | FireRed | Passed 1024 square, Lightning LoRA, 8 steps |
| esrgan-upscale | esrgan_upscale | ESRGAN | Passed 512 -> 2048 square |
| spaceship | spaceship | Krea2 | Passed default plain FP8 generation |
| krea2-anygles | krea2_anygles | Krea2 camera operations | Passed native SAM/MoGe + 8 steps |
| krea2-anygles-loras | krea2_anygles_loras | Same Krea2 engine | Passed native camera + distinct LoRA stack |
| ltx-text-video | ltx_text_video | LTX2_5 | Passed 640x320, 73 frames, audio, default 3s |
| ltx-image-video | ltx_image_video | LTX2_5 | Passed 320x640, 241 frames, audio, default 10s |
| chroma-hd | chroma_hd | Chroma | Disabled: original checkpoint deleted |
| qwen-image-local | qwen_image_local | QwenImage2_1 | Disabled: old INT8 checkpoint deleted |
| qwen-edit-local | qwen_edit_local | QwenImage2_1 | Disabled: old INT8 checkpoint deleted |

The installed Qwen Image 2.1 is `qwen-image-2.1-UC-Q4_0.gguf`; both current Qwen
workflows work with it. Disabled local variants preserve archived
`qwen_image_2.1_int8_convrot.safetensors` + local Qwen3-VL settings. The operator
confirmed deleting those old weights and requested keeping the variants off.
Their profiles set `enabled: false` and a reason; both API and direct-worker
entrypoints refuse disabled profiles before GPU initialization. They are absent
from the enabled router catalog. Restore original weights, enable the profile
and add its router entry to reactivate; no model substitution is implicit.

Kreation adapter order follows actual graph edges: base -> RLY (0.8) ->
PornKrea2 (0.8) -> realism_engine (1.2). Node numbering/titles were misleading.
The styled Anygles variant has a distinct stack (0.9/0.8/1.0), followed by its
0.5-strength control adapter. Its source graph bypassed the adapter CLIP outputs;
the Python workflow preserves the actual base-CLIP connection.

## API and lifecycle

Images use `/v1/images/generations` with JSON or `/v1/images/edits` with multipart
`image`, `model` and `prompt`. Prompt, seed, size and steps are supported where
the workflow has a meaningful override. Unknown fields are rejected. `n=1`,
`b64_json` and quality `auto`/`standard` are supported. Reference-derived edit,
enhancement, camera and upscale sizes reject misleading size overrides.

Camera edits additionally accept yaw (-180..180), elevation (-90..90) and
distance (0.1..3). Prompt is optional. Defaults differ between the two original
camera workflows. The native geometry path uses the installed MoGe/SAM assets.
ESRGAN preserves alpha and uses fixed 4x scaling; it has no sampling-step override.
Spaceship accepts boolean `darkbrush` and `expand_prompt` (both default false).
Its original prompt-expansion instruction is preserved in Python.

LTX uses its original explicit 8-step first-stage and 3-step refinement sigma
lists, Euler ancestral, separate audio/video CFG 1, joint AV latents, 2x learned
latent upscaling, tiled video VAE decoding and audio VAE decoding. Image-to-video
adds first-frame guidance at strengths 0.7 and 1. Text defaults to 640x320,
3 seconds; image defaults to 320x640, 10 seconds. Both use 24 fps and
`seconds * fps + 1` frames. Optional `expand_prompt` uses the original Gemma
prompt generator. Runtime duration is bounded to 1..10 seconds, dimensions must
be multiples of 64, and generic `steps` overrides are rejected.

Pinned llama-swap v266 does not dispatch `/v1/videos` by body model name. Use
`/upstream/ltx-text-video/v1/videos` (JSON) or
`/upstream/ltx-image-video/v1/videos` (multipart image). This is the router's
existing passthrough. Video responses are synchronous inline MP4s in
`data[0].b64_json`, with `media_type`, dimensions, frames and fps. This is an
explicit media extension, NOT the asynchronous OpenAI Video Jobs contract.
Images remain ordinary OpenAI-compatible image responses.

Each image/video workflow service owns one persistent worker and a bounded queue (one active plus
four waiting by default). CPU-heavy model initialization and GPU inference never
block the API event loop. Communication is private newline-JSON pipes; Python
and native diagnostics go to stderr so they cannot corrupt the protocol.
There is no internal HTTP engine or Comfy queue/history polling.

Cancellation, timeout, inference/protocol failure or shutdown stops the worker
and its process group BEFORE releasing active admission. The service then fails
readiness; it does not secretly restart and reload weights. Unload/load through
llama-swap to recover. Linux parent-death protection and systemd control-group
cleanup apply. Queued cancellation never submits work.

## Configuration and validation

Profiles: `deploy/llama-swap/profiles/pytorch-*.json`. The active expanded router
catalog is `deploy/llama-swap/config.yaml`: 18 Python workflows plus
Radiance, with allowed residency sets configured through the matrix router. All six previous image-service IDs and their
aliases remain accepted. The three disabled profiles are excluded.

```sh
# Validate without starting any engine:
build/llama-swap/venv/bin/python -m inference_service \
  --config deploy/llama-swap/profiles/pytorch-krea2.json --check
build/llama-swap/llama-swap -config deploy/llama-swap/config.yaml -validate

# Sequential real-inference validation after arranging exclusive GPU residency:
/code/ComfyUI/.venv/bin/python scripts/smoke-pytorch.py qwen-image qwen-edit flux2
```

`scripts/smoke-pytorch.py` refuses to contend with a router-owned backend. It
starts/stops each isolated service, saves full logs and decoded media, verifies
PNG/MP4 output and records timings/overrides. `--fast` is only a one-step wiring
check; default runs retain real workflow settings. `--seconds`, `--size`,
`--image` and `--extra` can exercise specific branches. Disabled profiles are
recorded as disabled and never launched.

The API uses the locked aiohttp environment under `build/llama-swap/venv`.
Camera-only optional dependencies are pinned in
`inference_service/requirements-camera.lock` and installed into ignored
`build/pytorch-deps` with `python3 scripts/setup-pytorch.py --camera`. Only the
two camera profiles add that directory to their worker Python paths. No existing
ROCm packages are replaced, and UI packages such as Gradio are not installed.

The worker uses installed ROCm PyTorch at `/code/ComfyUI/.venv` and imports the
installed inference libraries. Current revisions: ComfyUI
`f7fc7244898ecf29805408c881dd50c95290e337`, ComfyUI-GGUF
`373048b8403a7820620065210a691263d4da0a61`. Their code/licenses remain intact;
this intermediate backend is not a standalone redistribution of those libraries.
Remote encoder tunnels on loopback ports 8199..8202 remain dependencies for the
Q4/concurrent-derived image workflows. Local-encoder variants use local weights.

Validation artifacts: `build/pytorch-validation/kreation.json`,
`images-default/results.json`, `extended-default/results.json`, and
`camera-video-default/results.json` beneath that directory. Timings include
cold initialization unless explicitly labelled otherwise and are smoke-test
evidence, not comparative benchmarks. Generated media stays under ignored build/.

## Decision and progress

Unsloth checked at commit `b276691bb5aad4e192f56d6c0d7c11c399558c7b`
(2026-10-24). Its LoRA gate rejects GGUF + Diffusers adapters, while its native
engine's LoRA family list excludes Krea. Other precisions may work, but would
change our exact deployment. The user chose explicit PyTorch services instead.
Source: https://github.com/unslothai/unsloth/blob/b276691bb5aad4e192f56d6c0d7c11c399558c7b/studio/backend/core/inference/diffusion_lora.py#L673

- [x] Audit exact Krea/LoRA compatibility and inventory all unique workflows.
- [x] Separate workflow composition above reusable model engines and primitives.
- [x] Implement all 20 active/archived variants; disable three deleted-weight variants.
- [x] Validate the 13 enabled non-camera image workflows on the real AMD GPU.
- [x] Validate API, queue, cancellation, worker and alias paths with CPU tests.
- [x] Finish both camera and both video default GPU runs.
- [ ] Exercise optional styling/expansion and alpha handling.
- [x] Cut over the idle router, preserving PID 1937735 and backward aliases.
- [ ] Record final tests, deployment state and limitations.

The user explicitly approved unloading Radiance for validation; the old KV cache
was discarded. The initial idle reload preserved the router process; a later worker OOM caused
one automatic systemd restart, recorded below. A router config
reload shuts down its old backend routers, so perform cutover only while idle;
this is not a cache-preserving reload. Shared LLM/image residency and persistent
hybrid KV restoration remain separate, unvalidated work.



## Validation and deployment evidence

All 17 enabled workflows passed actual AMD GPU inference with their original
sampling defaults. Both video defaults produce decodable MP4s with an audio
stream: text 640x320/73 frames (153.402 s), image 320x640/241 frames (181.071 s).
The first default video sweep exposed VAE memory fallbacks with diffusion still
resident; both workflows now release diffusion before decode, and the final
public video check exercises that complete phase policy. The 30-test CPU suite
passes, including bounded admission, disconnect/timeout/crash cleanup, parent
ownership, alias rewriting, disabled-profile rejection, graph-derived Krea LoRA
order and both LTX memory boundaries.

The active catalog has 18 canonical models: 17 Python workflows plus Radiance.
The approved idle SIGHUP preserved router PID 1937735 before AND after. The
former config is `deploy/llama-swap/config.comfyui.yaml`; Comfy profiles and graph
snapshots remain available for deliberate rollback. The reload itself did not restart the router. A later optional-path OOM caused
one automatic systemd restart; see the containment record below. Cutover evidence: `build/pytorch-validation/cutover.json`.

The worker reuses installed inference sources, including local Qwen encoder and
preprocessing patches in the Comfy working tree. The recorded Git HEAD alone is
not a complete source snapshot; retain those installed modifications. Final
validation records selected source hashes alongside revisions and test results.

Initial failure artifacts remain separate from successful runs:
`camera-video-default` records the missing camera packages and first LTX worker
exits; `camera-video-retry` records successful camera runs, an explicitly stopped
old-policy text run and the successful one-second image-to-video check. Final
full defaults are in `video-default-fixed`. These records are not conflated into
claims of success for failed attempts.


### OOM incident and containment

The optional LTX prompt-expansion public check exposed an additional overlap:
the 5 GiB prompt generator survived while the 15 GiB main encoder loaded. A
worker was killed by host OOM. The unit's previous `OOMPolicy=stop` then stopped
the router, and systemd automatically restarted it once. This breached the
requested no-restart outcome even though no restart command was issued. No
Radiance KV cache was resident at that time. The current router PID is 2027919;
`NRestarts=1`. The initial SIGHUP record remains accurate for that earlier event,
but is not a claim that no later restart occurred.

The prompt generator is now released immediately after returning its string,
before the main encoder loads. A regression test exercises both video workflows
with expansion enabled and rejects any such overlap. The running unit now uses
`OOMPolicy=continue`, applied with daemon-reload without another restart, and
private workers set configurable `worker.oom_score_adj` (default 500) so they are
preferred OOM victims over the lightweight router. The real-router CPU test also
SIGKILLs a worker, checks router health/PID and recovers the model by unload/load.
Containment evidence: `build/pytorch-validation/oom-containment.json`.

Automatic approval review rejected repeating the live optional expansion test
after these fixes because explicit approval is needed for the residual host OOM
risk. The rejected retry did not execute. Default video generation remains
validated; the fixed optional expansion path has CPU regression coverage and
awaits explicit approval for its real GPU repeat.

### Comparison with working ComfyUI memory configuration (2026-10-24)

The operator requested a configuration audit before another GPU retry. The
installed `comfyui.service` journal explicitly records `DynamicVRAM support
detected and enabled` on ROCm 7.14/PyTorch 2.14.1. The initial Python bootstrap
parsed the same `--use-ck-attention --fast-disk --disable-pinned-memory` flags,
but omitted the memory initialization in `/code/ComfyUI/main.py`. Consequently
`CoreModelPatcher` remained `ModelPatcher`, rather than `ModelPatcherDynamic`;
Aimdo was not initialized and ROCm's enlarged virtual-address allocation was
not configured. Identical flags alone did not produce identical memory behavior.

Both LTX profiles now set `worker.comfy_memory_management: true` in their JSON
configuration. This initializes the installed allocator/Aimdo before tensor
imports, then activates DynamicVRAM before any model loader runs. Configured
DynamicVRAM fails startup explicitly if unsupported or initialization fails.
Other profiles retain their previously validated behavior (default false).
This infrastructure lives in `inference_service/comfy_memory.py`; workflows
remain explicit Python and do not acquire runtime or serving responsibilities.
The environment settings inside that helper mirror library-required startup;
operators select the behavior through the profile, not environment variables.

The stable saved text-to-video workflow matches the Python checkpoints, default
640x320/3 seconds/24 fps, both manual sigma schedules, Euler ancestral sampler,
CFG 1, and VAE tiling 512/64 with temporal size/overlap 64/16. Its outer prompt
expansion switch defaults to false; its saved R9700 setup note says expansion
had not been tested. The failed public check explicitly enabled expansion.
That does not establish whether the operator previously used expansion.

Two concrete migration defects were found: missing DynamicVRAM startup and the
prompt encoder surviving into the main encoder load. Both are corrected in
code. The relative contribution of each to the host OOM has not been measured;
there is no evidence that the original workflow inherently requires more RAM.
All 32 CPU inference tests pass, including memory initialization and encoder
lifetime regressions. Historical default GPU passes predate this memory startup
correction; both default LTX paths and optional expansion need GPU confirmation
with the corrected startup. No GPU retry or service restart was performed during
this audit. The previous automatic-approval rejection still applies to repeating
the live optional test without explicit approval. Native Radiance is ready with
262144 context/KV capacity; its cache was left resident during the audit.
