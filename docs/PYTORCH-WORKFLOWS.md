# Python workflow operations

The configured workers live in `inference_service/`; they reuse installed ComfyUI
inference libraries, custom loaders and kernels. The native Qwen migration is
staged, not selected by the current router. LTX Mac encoder migration is paused
by the user; see [open work](OPEN_WORK.md). Do not resume it automatically.
Historical implementation and validation are in [TASKS.md](../TASKS.md#2026-10-24).

## API and lifecycle

Images use `/v1/images/generations` with JSON or `/v1/images/edits` with multipart
or JSON references, `model` and `prompt`. Ordered references and explicit Qwen/FireRed
canvases follow [the edit contract](API_REFERENCES_AND_WAITING.md). Prompt, seed, size and steps are supported where
the workflow has a meaningful override. Unknown fields are rejected. `n=1`,
`b64_json` and quality `auto`/`standard` are supported. Enhancement, camera and upscale paths retain their own size restrictions.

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

Profiles: `deploy/llama-swap/profiles/pytorch-*.json`. The router catalog is `deploy/llama-swap/config.yaml`; inspect its enabled
entries and aliases rather than assuming a fixed model count. Allowed residency
sets are configured through the matrix router.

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
installed inference libraries. Their code/licenses remain intact;
this intermediate backend is not a standalone redistribution of those libraries.
Remote encoder tunnels on loopback ports 8199..8202 remain dependencies for the
Q4/concurrent-derived image workflows. Local-encoder variants use local weights.
