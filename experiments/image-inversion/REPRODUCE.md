# Reproducing the inversion pilot

The native experiment uses the normal authenticated Radiance manager and the installed Krea 2 Turbo and Qwen-Image-2.1 workers. The experiment folder contains all research clients. Shared engine changes live in the generator and image API. The manager’s existing generation route transports the request. The saved tensors and PNGs can be inspected offline.

## Native operation

POST to `/v1/images/generations` with the normal model, prompt, size and step fields and an additional object named `experimental_flow`. Its `direction` is either `invert` or `replay`. Its `bf16_le` is base64 of the normalized tensor in little-endian BF16, raster order, shape `[height/16, width/16, 64]`. One source tensor, one full-resolution Euler trajectory. Krea packs channels as `c*4 + y_offset*2 + x_offset`. Qwen stores its 64 normalized channels directly.

The worker uploads the supplied tensor on the first step. Inversion runs the receiving model's sigma list from clean to noise. Replay runs it from noise to clean. The last step returns the boundary tensor, grid and evaluation count under `experimental_flow`. Inversion returns an empty image array. Replay also decodes the final latent through the regular generation path. The caller never submits source pixels during replay. Refer to the native client for a complete request with packing and response validation. [Client](native.py)

## Run

From this directory in the Radiance checkout, use a Python environment with PyTorch, Pillow, NumPy and safetensors. The preparation code reads the latent normalization constants from the selected ComfyUI checkout and the VAE identities from the checked-in adapter configs. Images are served by Radiance.

```bash
PY=/code/ComfyUI/.venv/bin/python
mkdir -p .cache
c++ -O2 philox.cpp -o .cache/philox
"$PY" native.py pilot/reproduction --size 512
"$PY" score.py pilot/reproduction
"$PY" check_decoder.py pilot/reproduction
"$PY" verify.py pilot/reproduction
"$PY" step_check.py pilot/reproduction pilot/reproduction-steps
```

For scoring, install `lpips==0.1.4` alongside torchvision or place its wheel contents in `.cache/metrics`. LPIPS uses the SqueezeNet v1.1 ImageNet backbone and v0.1 learned calibration. Torchvision looks for `squeezenet1_1-b8a52dc0.pth` in `.cache/torch/hub/checkpoints` by default here. Scores use RGB in [-1, 1]. PSNR uses RGB8 pixel values, peak 255, and identical pixel geometry for both operands.

The preserved build used a shared Radiance checkout. `pilot/no-lora-512/rollout.json` identifies the manager, worker and source checkout. `engine.patch` captures the four modified engine/test files relative to that revision. To reproduce this build from a clean checkout of the recorded revision, apply the patch from the repository root before following the Radiance build procedure. An existing checkout that already contains the feature can run the clients directly.

Run `sha256sum -c SHA256SUMS` from the experiment directory to check the archived files. The asset hash lists refer to local model and configuration paths relative to the experiment directory. The model containers and remote text/VAE services are external prerequisites.

The archive verifier compares every input and output hash, the assignment of each saved tensor to its control, the per-request worker binary digest and the score table. For a fresh run the worker digest is read from its receipts. The original pilot also supplies an independent rollout digest.

Use a new run directory for a different engine build, set of weights, codec, or schedule. The client validates each completed request against its configuration and tensor checksums when resuming. The primary run in `pilot/no-lora-512/` sends `"loras": []` on every native request. To reproduce the supplementary `pilot/native-512/` run, supply `--deployed-adapters`. In the recorded Krea configuration the omitted field selects openkrea2 at 1.3 and krea2_identity_edit_v2 at 1.0. Qwen has no default adapter. The optional `--steps` overrides both model budgets for an ablation. The primary run sets Krea to eight and Qwen to 25. The Qwen plugin declares 40 as a generic default, but the actual external-auxiliary generation path selects its Comfy Euler/simple schedule and falls back to 25 steps when none are specified. [Generation driver](../../core/gen/driver.cpp) · [Qwen schedule](../../core/gen/qwen_comfy_schedule.h)

## What to inspect

- `photo.png`, `krea-generated.png`, and `qwen-generated.png` are the three inputs. Both generated fixtures and all controls use the same literal caption. The distinct fixture seeds are 501 and 502. The public-domain NASA portrait of astronaut Eileen Collins is distributed with scikit-image v0.25.2. [Image provenance](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut) · [Versioned input](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/astronaut.png)
- For source `photo`, `photo-krea-inverse.safetensors` is N1 and `photo-qwen-inverse.safetensors` is N2. `photo-krea-own.png` and `photo-qwen-own.png` are A1 and A2. In filenames, the model before `cross` is the receiving generator.
- The `codec` images decode each source's VAE encoding directly. PSNR and LPIPS against this reference show the added effect of the diffusion round trip. The codec reference uses the configured remote VAE and replay uses the local native decoder. `check_decoder.py` decodes the same generated final tensor both ways and compares the pixels. Both the reference and the published output are measured on the source canvas. For Krea's 2× decoder this includes one Lanczos downsample. Qwen starts from opaque RGBA. RGB metrics discard the output alpha channel.
- `fresh` uses the same Gaussian tensor in both generators (seed 304). `wrong` and `cross-wrong` take the next source's inversion in fixed cyclic order. `permuted` reorders the incoming cross-model tensor's 64 channels with seed 306 before replay. `repeat` replays the saved known noise with a different request seed. `normal` is ordinary seeded generation with the experiment field omitted.
- `controls.json` compares the recovered noise to the known original, starting independently from final latent and from decoded/re-encoded pixels. Matching pixels, matching a particular initial tensor, and transfer to the other model are distinct outcomes.
- `scores.csv` and `comparison.png` include every source, receiver and control. Each request receipt records the exact returned sigmas and tensor digests. The datasets are too small for population-level claims.

## Preliminary controls

`pilot/photo/` contains the 512-pixel *clean-codec* swaps. Reproduce them with `codec.py pilot/astronaut.png PILOT_OUTPUT`. `pilot/128/` contains a reduced-canvas CPU reference inversion using the two upstream checkpoints, four explicit Euler steps, and a separately recorded caption. The upstream weights were used before native support was available. The caption in this preliminary run describes a white suit, while the portrait shows an orange suit. The native pilot corrects it. The differences in caption, resolution, precision and schedule prevent a direct numerical parity comparison.

For the CPU run, the checkpoint repository, revision, path and SHA-256 are recorded in `flow.py`. Download them into the ignored `.cache/{krea,qwen}.safetensors` or pass `--weights`. `flow.py condition` stores each encoder's text-only output, `flow.py invert` reads the clean tensor from `codec.py`, and `flow.py replay` starts from a saved tensor. The native run does not require these upstream downloads.

## Build validation for the recorded pilot

The full production build completed, and all nine targeted engine, image and protocol tests passed on the build selected for rollout. The manager accepted its rolling restart with HTTP 202. The ready workers subsequently served every recorded tensor request on the same engine SHA-256. [Targeted test log](pilot/no-lora-512/feature-tests.txt) · [Rollout receipt](pilot/no-lora-512/rollout.json)

The broader 182-test host run had three skips, five CPU-emulator timeouts, one timing-test failure and two AVX coverage failures. The timing test and all five emulators passed on retry, including a standalone run of the paged-attention emulator beyond the CTest timeout. Both AVX coverage tests still reported missing CPU implementations for `leaky_relu` and `scale_add`.
