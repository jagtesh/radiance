# One image, two inversions

**Krea 2 Turbo and Qwen-Image-2.1 on one photograph and two generated controls**  
Pilot report · 20 November 2026

Both generators accepted a photograph-derived starting tensor and produced a new image from that tensor and a fixed caption. The best reconstruction of the photograph came from Krea with the two adapters used in this Radiance deployment. It preserved the position of the flight suit, helmet and background shuttle. The expression and facial detail changed. The same Krea checkpoint with its adapters disabled and Qwen at its default step budget both produced visibly different compositions. Neither direction of direct noise exchange showed reliable source-image reconstruction in this pilot.

![Original NASA photograph beside Krea without adapters, Krea with the deployed pair and Qwen.](portrait-comparison.png)

## What went into A1 and A2

A was NASA's photograph of Eileen Collins, measured at 512 by 512 pixels. Each model encoded A with its own VAE and walked its native flow-Euler schedule from clean latent to full noise. This gave two BF16 tensors with shape 32 × 32 × 64. We submitted each saved tensor to a fresh generation request with the same caption. Each request received exactly one starting tensor and the caption. We also replayed each tensor in the other model, preserving raster position and channel index. The two other inputs were independently generated portraits, one per model, with their original starting tensors saved. [Photograph provenance](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut) · [Research and prior art](README.md) · [Exact requests and reproduction](REPRODUCE.md)

The primary run explicitly disabled optional adapters. An initial run used the deployment defaults, which the worker log resolved to openkrea2 at 1.3 and krea2_identity_edit_v2 at 1.0 on Krea. We kept both runs. For the photograph, the pixels, caption, initialization procedure, schedule and scoring are held fixed across the Krea comparison. The Krea-generated fixture itself changes when its adapter settings change. The design cannot attribute the result to either adapter individually.

## The photograph

PSNR measures aligned RGB pixel agreement in dB, with higher values better. LPIPS measures perceptual distance, with lower values better. A fresh Gaussian tensor and the same caption provide a prompt-only comparison.

| Receiver and settings | Steps each way | Own inversion PSNR | Own inversion LPIPS | Fresh noise PSNR / LPIPS |
|---|---:|---:|---:|---:|
| Krea, adapters disabled | 8 | 6.68 | 0.686 | 7.84 / 0.627 |
| Krea, deployed adapter pair | 8 | **21.23** | **0.087** | 7.50 / 0.619 |
| Qwen | 25 | 9.32 | 0.575 | 8.03 / 0.628 |

The shuttle at the right of the original provides a visual check. The caption mentions an astronaut, flight suit, helmet and flag, and omits the shuttle. The deployed Krea reconstruction places it at the right edge again. Qwen generated a flag across the background and moved the helmet toward the middle. Krea with adapters disabled introduced diagonal streaks through the suit and background. [Full-size original](pilot/no-lora-512/photo.png) · [Krea with adapters](pilot/native-512/photo-krea-own.png) · [Krea without adapters](pilot/no-lora-512/photo-krea-own.png) · [Qwen](pilot/no-lora-512/photo-qwen-own.png)

The codec alone reconstructed the photograph at 30.71 dB on Krea and 34.12 dB on Qwen. To check the comparison between the independent codec and the deployed decoder, we gave both decoders the **same final tensor** from a generated fixture. Their outputs agreed at 51.91 dB for Krea without adapters and 51.11 dB for Qwen. Codec loss and decoder implementation differences are much smaller here than the observed inversion losses. [Decoder check](pilot/no-lora-512/decoder-check.json) · [Direct clean-latent swaps](pilot/photo/codec.json)

A follow-up doubled the step budgets while holding the photograph, encoded latent and adapter settings fixed. Qwen improved from 9.32 dB / 0.575 LPIPS at 25 steps to **11.26 dB / 0.365** at 50. Krea without adapters worsened from 6.68 dB / 0.686 at eight steps to **4.50 dB / 0.750** at 16. Each change affects both inversion and replay. The measurements do not localize the error to a particular interval. [Step check](pilot/step-check/scores.csv) · [Qwen at 50 steps](pilot/step-check/photo-qwen-own.png)

## Did exchanging the noise carry information about A?

We specified two comparisons before looking at the outputs. An own-model reconstruction should beat fresh noise and an inversion from a different image. A swap should beat fresh noise and a *swapped* inversion from a different image. We counted a win only when both PSNR and LPIPS improved against both controls. All controls used the same caption. The three inputs were cyclically reassigned for the wrong-image control.

| Run and receiving generator | Own round trips passing, out of 3 | Swaps passing the two control comparisons, out of 3 |
|---|---:|---:|
| Adapters disabled, Krea receiving Qwen noise | 0 | 2 |
| Adapters disabled, Qwen receiving Krea noise | 1 | 1 |
| Deployment defaults, Krea receiving Qwen noise | 3 | 0 |
| Deployment defaults, Qwen receiving Krea noise | 2 | 0 |

Under the deployment defaults, both models passed the own-model check on the photograph and on the Krea-generated input. Neither swap passed on either input. With adapters disabled, three swap cells passed numerically. No input passed both underlying own-model checks in that run, so those swaps are inconclusive under the original decision rule. For example, on the photograph, Qwen noise replayed by bare Krea scored 7.91 dB, fresh noise 7.84 dB, and a channel-permuted swap 7.95 dB. A small gain over fresh noise did not establish that channel alignment preserved the photograph. Three related portraits and one caption provide little precision for estimating a general transfer rate. [Primary image grid](pilot/no-lora-512/comparison.png) · [Primary scores](pilot/no-lora-512/scores.csv) · [Deployment image grid](pilot/native-512/comparison.png) · [Deployment scores](pilot/native-512/scores.csv)

## Did inversion recover the original noise?

Ordinary seeded generation and replay from the known starting tensor produced identical RGB pixels for both generators. Replaying the saved tensor a second time with a different request seed reproduced the final BF16 tensor exactly. Starting instead from the generated pixels and *estimating* the original noise gave the following errors, measured as the L2 norm of the difference divided by the norm of the original noise.

| Generator | From its saved final latent | From its decoded and re-encoded pixels |
|---|---:|---:|
| Krea, adapters disabled | 0.742 | 0.804 |
| Krea, deployed adapter pair | 0.851 | 0.882 |
| Qwen | 0.487 | 0.615 |

The Krea-generated portrait with default adapters reconstructed at 25.69 dB even though the inferred noise differed substantially from the original. The inverse tensor can therefore be useful for replay while recovering the historical seed remains a separate, harder question. Cross-model cosine similarities under the identity channel mapping were near zero for both matched and mismatched images. [Primary controls](pilot/no-lora-512/controls.json) · [Deployment controls](pilot/native-512/controls.json)

## Reproduction and scope

The folder includes the source PNGs, both estimated noises for every input, clean latents, output PNGs, step grids, per-request hashes and raw score tables. The two full runs each contain 44 verified tensor requests and 42 scored image comparisons. Both used the same native worker binary on an AMD Radeon AI PRO R9700. The worker binary hash is the build identifier. The rollout also records the checkout revision, and the native engine patch is archived beside it. [Downloadable N1](pilot/no-lora-512/photo-krea-inverse.safetensors) · [Downloadable N2](pilot/no-lora-512/photo-qwen-inverse.safetensors) · [Build and rollout](pilot/no-lora-512/rollout.json) · [Engine patch](pilot/no-lora-512/engine.patch) · [Environment](pilot/no-lora-512/environment.json) · [Weights and configuration hashes](pilot/no-lora-512/assets.sha256)

The experiment measures these quantized checkpoints, adapter profiles, explicit Euler inversion and a single coordinate mapping. A result for this setup leaves other inverse solvers and learned mappings open. The most direct follow-up would be a held-out set with different compositions and captions, with the Krea profiles declared in advance and the Qwen solver budget held fixed. The earlier research brief explains the relation to deterministic inversion and diffusion bridges. [Prior art and original protocol](README.md)
