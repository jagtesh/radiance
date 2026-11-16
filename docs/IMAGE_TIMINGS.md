# Image generation times

> **A dated record, not the current deployment.** These were measured before radiance manager
> (2026-11-15), the image arena levels (`mem-arena-gen-levels`) and Stage 6b's merges: `krea2-edit`
> is now a parameter set of the `krea2` process and `kroma-enhance` of `kroma`
> (`deploy/manager/presets.json`), so they have no cold start of their own, and the image models
> now stay resident beside Swift, giving memory back between requests (docs/MEMORY_PRESSURE.md).
> `lora-delta = cache` is on for krea2. Re-measure before quoting a number.

Measured 2026-11-13/14 through the llama-swap router (since removed) on this machine (one AMD
Radeon AI PRO R9700, 32 GB), engine at commit `8691c1f7` or later, one model in memory at a time.
Each request used the model's default step count and one image. The text encoder and
VAE run on the Mac Pro (`192.168.2.249`), so every time includes those network calls.

- **Cold** is the first request after the model was unloaded: it includes starting the
  engine, loading weights and, for the Krea workers, loading the LoRA stack.
- **Warm** is a repeat request with the model already loaded (median where several were
  taken).
- The prompt was "portrait of a woman in a red coat on a rainy street, photo"; edits
  used "make the coat blue".

## Weights

| Model | Weights file |
| --- | --- |
| `qwen-image` | `models/qwen-image-2.1/qwen21-quark.rad` (Qwen Image 2.1 Quark MXFP4) |
| `qwen-edit` | same file as `qwen-image` |
| `kroma` | `models/kroma/kroma-enhance.rad` (Kroma 0.3 Turbo Quark MXFP4), enhancement off |
| `kroma-031` | `models/kroma/kroma-031.rad` (Kroma 0.3.1 Turbo Quark MXFP4) |
| `kroma-enhance` | same file as `kroma`, enhancement on |
| `krea2` | `models/krea2/krea2-edit.rad` (Krea 2 Turbo Quark MXFP4), LoRA profile `default` |
| `krea2-skye` | same file as `krea2`, LoRA profile `skye` |
| `krea2-edit` | same file as `krea2`, identity edit on |

## Times

| Model | Reference in | Output | Cold | Warm |
| --- | --- | --- | --- | --- |
| `qwen-image` | none | 512×512 | 6.1 s | 3.6 s |
| `qwen-image` | none | 1024×1024 | 16.7 s | 14.0 s |
| `qwen-image` | none | 1536×1536 | – | 36.2 s |
| `qwen-edit` | 1024×1024 | 512×512 | 6.5 s | 5.0 s |
| `qwen-edit` | 1024×1024 + 768×768 | 512×512 | – | 6.2 s |
| `qwen-edit` | 1024×1024 | 1024×1024 | – | 20.7 s |
| `kroma` | none | 512×512 | 6.3 s | 2.8 s |
| `kroma` | none | 768×768 | 8.9 s | – |
| `kroma` | none | 1024×1024 | 13.1 s | 9.6 s |
| `kroma` | none | 2048×2048 | – | 57.3 s |
| `kroma-031` | none | 512×512 | 5.5 s | 2.0 s |
| `kroma-031` | none | 1024×1024 | 10.4 s | 7.0 s |
| `kroma-031` | none | 2048×2048 | – | 40.7 s |
| `kroma-enhance` | 768×768 | 768×768 | 9.2 s | 5.8 s |
| `kroma-enhance` | 1024×1024 | 1024×1024 | – | 10.6 s |
| `kroma-enhance` | 1536×1536 | 1536×1536 | – | 28.5 s |
| `krea2` | none | 512×512 | 19.1 s | 9.2 s |
| `krea2` | none | 768×768 | 29.2 s | 19.6 s |
| `krea2` | none | 1024×1024 | – | 34.5 s |
| `krea2` | none | 2048×2048 | – | 149.6 s |
| `krea2-skye` | none | 512×512 | 14.5 s | 8.0 s |
| `krea2-skye` | none | 768×768 | 23.1 s | 16.9 s |
| `krea2-skye` | none | 1024×1024 | – | 29.8 s |
| `krea2-edit` | 1024×1024 | 840×1256 | 106.0 s | 96.3 s |

## Notes

- `qwen-edit` returns 512×512 unless the request asks for a size; ask for
  `size=1024x1024` to get the larger output timed above.
- `kroma-enhance` always returns the source's size.
- `krea2-edit` chose 840×1256 for a 1024×1024 source at its defaults.
- Qwen, Krea Edit and Kroma enhance accept at most 1536×1536; the other generators
  accept up to 2048×2048.
- A seed reproduces a picture exactly at the same size. The same seed and prompt at a
  different size is a different picture on Qwen, Kroma and Krea2 (compared at 512×512
  and 1024×1024, seeds 42 and 1234), so a 512 draft cannot be re-rendered larger by
  reusing its seed; pass the draft back as a source image instead.
- Before commit `0c9f18dc` a cold `krea2` default-profile request took 101 s; the
  LoRA stack load accounted for 78 s of it.

## With delta weights (`--lora-delta on`)

The Krea workers sum a LoRA stack into one 4-bit delta weight per layer and run it through the
model's own matrix kernel, instead of applying each adapter on every step. The times above are
the earlier per-step path; these replace them for the Krea workers. Same machine, router and
prompt, measured 2026-11-14.

| Model | Reference in | Output | Before, warm | Now, warm |
| --- | --- | --- | --- | --- |
| `krea2` | none | 512×512 | 9.2 s | 3.3 s |
| `krea2` | none | 768×768 | 19.6 s | 6.4 s |
| `krea2` | none | 1024×1024 | 34.5 s | 11.3 s |
| `krea2` | none | 2048×2048 | 149.6 s | 58.6 s |
| `krea2-skye` | none | 768×768 | 16.9 s | 6.5 s |
| `krea2-skye` | none | 1024×1024 | 29.8 s | 11.4 s |
| `krea2-edit` | 1024×1024 | 840×1256 | 96.3 s | 33.6 s |
| `krea2-edit` | 1024×1024 scene + 1024×1024 person | 1024×1024 | – | 64.8 s |

Without any LoRA (`lora_profile: base`) a 1024×1024 `krea2` image takes 6.9 s.

The delta weights of a combination of LoRAs and multipliers are built on the card when the
combination is first used: about 10 s for the default stack and 7 s for the Skye stack. So:

| Request | Time |
| --- | --- |
| `krea2` cold start, 768×768 | 27.1 s |
| `krea2-skye` cold start, 768×768 | 18.9 s |
| `krea2-edit` cold start | 52.5 s |
| `krea2`, switching a loaded model to the Skye stack, 768×768 | 14.4 s |
| `krea2`, switching back to the default stack, 768×768 | 20.5 s |

A Krea worker holds about 22.8 GB of VRAM: the LoRA share is the one delta (about 6.5 GiB for
the whole stack, whatever it holds) and about 1 GiB of working space. `--lora-delta cache` also
keeps each combination on disk (6.1 GiB each), which cuts a cold start by about 6 s; it was off
then and is on now. `scripts/lora-profile.py set PROFILE LORA=MULTIPLIER` changes a multiplier in
`deploy/lora-profiles/krea2.json`, stops krea2 through the manager when it is idle, and renders once
with the profile.

For the same seed a delta-weight image has the exact render's composition with small differences
in fine detail (PSNR 22.7 dB on the 1024×1024 default-stack test): the delta is stored at the
base weights' own 4-bit precision, within 12.4% of the exact delta.
