# Staged resolution for large Krea 2 pictures, and the local VAE

Measured 2026-11-20 on this machine (one Radeon AI PRO R9700, 32 GB), `krea2` with no LoRA,
8 steps, one engine started by hand with the manager stopped. Pictures and per-run JSON are in
`results/staged-resolution/`.

## What it does

A 2048×2048 picture is 16 384 image tokens a step. The opening steps only settle the
composition, so they can run on a smaller canvas:

1. The opening steps run at a smaller size (512×512 is 1 024 tokens).
2. At a boundary the driver reads the sampler's clean estimate, resizes it in latent space
   (bicubic) and puts it back on the flow interpolation at the next step's sigma with fresh
   noise: `x = (1 − σ)·resize(x0) + σ·noise` (`core/gen/latent_stage.h`).
3. The remaining steps run at the next size, and so on up to the request's own.

Resizing the noisy latent instead of the clean estimate leaves it under-noised and does not work.
Adding more noise than the schedule's sigma (so the model "has more to do") destroys the picture
once it is repeated over several boundaries.

## Using it

- A request: `"stages": [{"scale": 0.25, "steps": 1}, {"size": "1024x1024", "steps": 2}]`
  beside the OpenAI `size` (the MCP `generate_image` tool takes the same `stages` beside its
  `resolution`). The
  listed steps run on those canvases in order, the rest at the request's size. `"stages": []`
  turns a default plan off for that request.
- A model: `image-gen-stages = SCALE:PERCENT[,...]` in its `[model:NAME]` section, applied to
  requests of at least `image-gen-stages-min-pixels` (default 4 194 304, 2048×2048) that name no
  stages. Each entry ends at its cumulative share of the steps, so the plan holds at any step
  count. The plan measured below is `0.25:12.5,0.375:12.5,0.5:12.5,0.75:12.5`: at 8 steps, 512,
  768, 1024, 1536, then four steps at 2048. It is off (commented out in `[model:krea2]`): on 2026-11-21 the user
  judged staged 2048×2048 pictures substantially worse in real use, with LoRA stacks, which the
  comparison below (no LoRA, five prompts) did not cover. Every step runs at the request's size
  unless a request sends `stages`.
- Krea text to image with flow Euler only: one image, no mask, no references, no variations, no
  sampler switch. A default plan is skipped for requests it cannot serve; an explicit `stages`
  on one is refused.
- Previews are decoded at the request's size, so a staged request shows only those that fall in
  its full-size steps.
- A staged picture starts from small-canvas noise: the same seed gives a different picture from
  the unstaged one.

## Step cost

| Size | One step | 8 steps |
| --- | --- | --- |
| 512 | 0.17 s | 1.4 s |
| 768 | 0.40 s | 3.2 s |
| 1024 | 0.66 s | 5.3 s |
| 1280 | 1.13 s | 9.1 s |
| 1536 | 1.77 s | 14.1 s |
| 1792 | 2.68 s | 21.4 s |
| 2048 | 4.04 s | 32.3 s |

A full-size step costs as much as 23 steps at 512, so a plan's time is close to 4 s for each
full-size step it keeps.

## What was tried (2048×2048, five prompts)

| Plan (size of each step) | Denoise | Result |
| --- | --- | --- |
| 2048 ×8 (unstaged) | 32.3 s | reference |
| 512 ×3, 2048 ×5 | 20.7 s | as detailed as the reference |
| 512, 768, 1024, 2048 ×5 | 21.4 s | as detailed as the reference |
| **512, 768, 1024, 1536, 2048 ×4** | **19.1 s** | as detailed as the reference; the best plan found |
| 512, 640, 832, 1088, 1440, 2048 ×3 | 15.3 s | slightly less crisp, spindly detail on one prompt |
| 512 ×2, 1024 ×2, 1536 ×2, 2048 ×2 | 13.3 s | clean but visibly softer at full zoom |
| 512 → 2048 in eight geometric steps | 9.8 s | soft, grainy streaks in fine texture |
| 512 ×4, 1024 ×2, 1536, 2048 | 7.8 s | soft, hatching in foliage |
| 512 ×5, 2048 ×3 and 512 ×6, 2048 ×2 | 13.0 s, 9.1 s | cross-hatching over the whole picture on some prompts |

Findings:

- Fine detail is made by the full-size steps. Four of eight is where the picture stops being
  told apart from the unstaged one at full zoom; two gives a clean picture at about the detail
  of a good upscale.
- A jump is safe while there is a lot of noise left. 512 → 2048 before the fourth step is clean;
  the same 4× jump with three or fewer steps left hatches. Late in the schedule a step may at
  most double the size, which is why a gradual ramp beats one late jump.
- The pace that works is early and steep, then flat: rise through the first half, hold the full
  size for the second. A ramp that reaches the full size only at the last step is the cheapest
  and the worst.
- The starting size (512, 768 or 1024) changes the composition the seed gives, not the quality:
  all three were clean. 512 is the cheapest, so the plan starts there.

## Local VAE

`image-decode = local` in an image model's section runs its VAE on the card instead of at the
image-aux-config's VAE service. The text encoders stay on the Mac. The container must carry the
VAE:

```sh
scripts/add-vae-decoder.py models/krea2/krea2-edit-vae.rad \
    --vae models/vae-upscale2x/Wan2.1_VAE_upscale2x_imageonly_real_v1.safetensors
scripts/add-vae-decoder.py models/qwen-image-2.1/qwen21-quark.rad \
    --vae models/vae-qwen21/qwen_image_2.1_vae_bf16.safetensors --encoder
```

appends it in place (`build/bin/rad-add`; stop the worker first, `<file>.pre-append` keeps the
old header). Both VAE files are the ones the Mac serves, by checksum (`2413554b…` and
`bb21f747…`), so pictures are the same: the same seed decoded both ways differs by rounding
only.

| Model | What runs locally | Local against remote, same seed |
| --- | --- | --- |
| `krea2` text to image | decode (2× upscaling head) | 45 dB after JPEG |
| `krea2-edit` (identity edit) | decode; references still encoded at the Mac | 51 dB on the 16-pixel grid |
| `kroma`, `kroma-031` | decode | same decoder and path as `krea2` |
| `qwen-image` | decode | 52–54 dB |
| `qwen-edit` | decode and reference encode | 47–48 dB |

An identity edit whose canvas is not on the 16-pixel grid is decoded with its padded half-token
and cropped; the Mac cropped the latent first. The last 16 output pixels at the bottom and
right differ (29–34 dB there), without visible artifacts.

| Decode | Mac | Local |
| --- | --- | --- |
| krea2 / kroma 1024 (2048² out) | about 2 s | 0.12 s |
| krea2 / kroma 2048 (4096² out) | about 9 s | 0.64 s |
| qwen-image 1024 | 4.5 s | 0.27 s |
| qwen-image 1536 | 9.8 s | 0.62 s |

Memory. The VAE's activations live in the image arena, which a decode and a denoising step
never use at the same time, and the VAE's buffers are declared for the largest picture each
arena level can hold. The arena's full size does not change for any model.

- Krea 2 and Kroma: no level's transients grow (1.56 GiB at the smallest, 3.87 GiB at
  2048×2048). The weights are 48 MiB. The 2× head's 12 channels leave the card as bytes and are
  dealt out to pixels on the host, so nothing of the doubled size is held in VRAM.
- Qwen Image: its VAE is wide (144 channels at full size), and a request now commits more than
  its denoising needs: 0.36 GiB at 512×512 (0.16 before), 1.41 GiB at 1024×1024 (0.59), 3.16 GiB
  at 1536×1536 (1.28). The weights are 631 MiB. Decoding the tail in row bands would bring this
  back near the denoising figure at about 2.5 times the decode time; it is not done.

### Which decoders are banded

A banded decoder runs its tail (everything after the mid-block's attention) on a strip of rows
at a time, so its largest activations are strip-sized instead of picture-sized.

| Decoder | Models | Banded here? |
| --- | --- | --- |
| Wan 2.1 upscale2x, arch/krea2 | `krea2`, `krea2-edit`, `kroma`, `kroma-031` | No. Whole picture in one go. It fits inside the arena the denoising step already needs, so banding would save nothing. |
| Qwen Image 2.1 residual VAE, arch/qwenimage21 | `qwen-image`, `qwen-edit` | No. Whole picture in one go, which is why a request commits more arena than its denoising (3.16 GiB against 1.28 GiB at 1536×1536). This is the one banding would help; left as it is by decision on 2026-11-20. |
| Qwen Image 2.1 VAE encoder (reference pictures) | `qwen-edit` | No. Whole picture; its mid-block attention reads every pixel. |
| RRDBNet 4× tail, arch/esrgan | `esrgan-4x`, `realesrgan-x4plus`, `ultrasharp-4x` | Yes. 256-pixel tiles, and the 4× tail in strips of 32 tile rows. |

Both VAE plugins do contain a row-band split (`Vae::band_from`, arch/common/rad_vae2d.h), but
it only divides the tail between tensor-parallel ranks, each rank still holding its own band
at once. The image models run on one rank (`tp = 1`), so it is never taken, and arch/krea2
refuses it for the upscaling head. A sequential band loop on one rank does not exist yet.

Kroma enhancement keeps the Mac's decoder (it pastes onto its source there). The identity
edit's references still go to the Mac's VAE encoder: arch/krea2 has no encoder.
`image-decode = remote` (the default) is the rollback for each model.

## Whole request, 2048×2048, warm

| Setup | Time |
| --- | --- |
| Before: unstaged, Mac decode | 43.3 s |
| Unstaged, local decode | 34.7 s |
| Staged (512, 768, 1024, 1536, 2048 ×4), Mac decode | 30.0 s |
| Staged (512, 768, 1024, 1536, 2048 ×4), local decode | 21.4 s |
| Staged 512 ×2, 1024 ×2, 1536 ×2, 2048 ×2, local decode | 16.0 s |

## Not done

- Other models (`kroma`, `qwen-image`), non-square sizes, and LoRA stacks were not part of the
  comparison. The plan is per model and off unless its section sets it.
- Step-to-step feature caching (TeaCache and relatives) was left out: it needs neighbouring steps
  to be alike, and an 8-step distilled model's are not. It remains the candidate for
  `qwen-image`'s 25 steps.

`scripts/staged-resolution.py` is the prototype harness (it drives the worker's experiment
advances and resizes in Python); `scripts/staged-resolution.py time` re-measures the step costs.
