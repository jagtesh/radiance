# One image, two inversions

Research brief and pilot protocol · 20 November 2026

**The native pilot is complete.** [Results and side-by-side reconstructions](RESULTS.md) · [Reproduction guide](REPRODUCE.md)

Given one image A, how faithfully can Krea 2 Turbo and Qwen-Image-2.1 each reconstruct it from their own inferred starting noise? Once each model can do that, does giving its noise to the other model preserve anything about A that the caption alone would miss?

## Try your own photograph

In Radiance Manager, open **Experiments → Image inversion** to use the same sign-in as the Denoising Lab. The Manager ships the page at `/v1/experiments/ui/inversion`.

For a standalone local run, open the upload page on the Radiance host, choose a photo, enter a one-sentence caption and select **Reproduce in both models**. The page shows the prepared input and both outputs, each with a PNG download. Krea uses its deployed adapter settings and eight steps. Qwen uses 25 steps. You can write a new caption for each photo. Both models receive exactly that text during inversion and replay. [Open the local upload page](http://127.0.0.1:8765/)

To launch the page from the repository root:

```sh
/code/ComfyUI/.venv/bin/python experiments/image-inversion/upload.py
```

If you access Radiance over SSH, forward port 8765 to your computer with `ssh -L 8765:127.0.0.1:8765 YOUR_RADIANCE_SSH_HOST`, then open the same link. The upload client uses the configured Radiance manager and codec services. It removes its temporary images and tensors when the request finishes. Save any PNGs you want to keep before closing the page.

## What counts as an inversion?

For this pilot, N1 is Krea's estimate of a starting tensor for A and N2 is Qwen's. Each model first encodes the same pixels into its own clean VAE latent. Starting at that latent, integrate its learned velocity field toward the noise end of the sampling schedule while holding the caption fixed. Save the resulting tensor. Then start a fresh generation from the saved tensor and caption alone. That produces A1 or A2. The source pixels, reference embeddings, intermediate trajectory and original clean latent must be inaccessible during this replay.

An arbitrary photograph has no historical generator seed. Even for a generated image whose seed we know, matching the pixels and recovering the actual starting tensor are separate measurements. If the intended question is whether **one model** can find two distinct codes for A, that is a second experiment. Repeating a deterministic inversion with identical inputs gives the same trajectory up to numerical variation. A stochastic inversion would need to specify which randomness is varied and which additional state replay requires. [DDIM](https://arxiv.org/abs/2010.02502) · [Zeng et al., WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Zeng_Inverting_the_Generation_Process_of_Denoising_Diffusion_Implicit_Models_Empirical_WACV_2025_paper.pdf)

## Closest prior work

| Work | What the authors tested | Consequence for this experiment |
|---|---|---|
| [Song, Meng & Ermon, DDIM](https://arxiv.org/abs/2010.02502) | Deterministic diffusion trajectories can encode observations and reconstruct them. | Establish the single-model round trip first. Use the local flow model's update rule for the implementation. |
| [Su et al., Dual Diffusion Implicit Bridges](https://arxiv.org/abs/2203.08382) | Encode with one independently trained domain model, traverse a common noise space, then decode with the other. Their ODE formulation relates cycle error to numerical integration. | This is the closest precedent for exchanging N1 and N2. Their results answer a domain-translation question under their coordinate choice. Our pair has different image codecs. |
| [Wu & De la Torre, CycleDiffusion](https://arxiv.org/abs/2210.05559) | An encoder into a Gaussian noise representation enabled translation between models trained on related domains. Their formulation also covers stochastic samplers. | Shared structure is an empirical hypothesis. Specify whether the representation is a single tensor or a sequence of noise draws. |
| [Zhang et al., ICML 2024](https://proceedings.mlr.press/v235/zhang24cn.html) | Different diffusion models sometimes generate similar samples from identical starting noise, including comparisons on CIFAR-10. | Run the same fresh Gaussian tensor through both generators. Some resemblance could occur even before introducing A. |
| [Huberman-Spiegelglas et al., CVPR 2024](https://arxiv.org/abs/2304.06140) | Stochastic DDPM inversion extracts a sequence of edit-friendly noise maps for a real image. | Relevant to the one-model, multiple-inversions interpretation. Replaying the full sequence gives the generator more information than our single-tensor experiment. |
| [Rout et al., RF-Inversion](https://rf-inversion.github.io/) and [Wang et al., RF-Solver](https://proceedings.mlr.press/v267/wang25ce.html) | The first uses controlled rectified flows for real-image inversion and editing. The second improves numerical integration for rectified-flow inversion. | Record any source-dependent guidance and the number of velocity evaluations. A result using extra information during replay answers a different question. |
| [Lightning-Fast Image Inversion and Editing, ICLR 2025](https://research.nvidia.com/labs/par/publication/lightning-fast_image_inversion-.html) | Guided Newton–Raphson inversion was tested on few-step generators including SDXL-Turbo and FLUX. | If reverse Euler performs poorly on Krea Turbo, test the residual of each discrete generation step before interpreting the failure as information loss. |

The basic inversion and cross-model transfer ideas have precedents. The narrower, reportable contribution would be a controlled comparison on **these two checkpoint and codec combinations**, including unsuccessful transfers. In a targeted search for Krea 2, Qwen-Image-2.1, inversion, shared noise and cross-model reconstruction, I found no primary study reporting this exact four-cell comparison. This was a targeted search, not a systematic novelty review.

## Why this pair is interesting

Read-only inspection of the configured Radiance checkpoint headers produced the following results. At 768 × 768 both models have room for a 48 × 48 grid of 64-value denoiser tokens. In Krea, four spatial positions from a 16-channel VAE form a token. In Qwen each token is already a 64-channel vector. The equality in array shape makes a direct swap possible as a specific experimental choice. Even a permutation of coordinates preserves the distribution of independent standard Gaussian noise, so matching shape, mean and variance alone tells us little about whether a particular image survives a swap. [Krea Turbo VAE configuration](https://huggingface.co/krea/Krea-2-Turbo/blob/main/vae/config.json) · [Qwen-Image-2.1 architecture](https://github.com/QwenLM/Qwen-Image-2.1)

| Local checkpoint observation | Krea 2 Turbo | Qwen-Image-2.1 |
|---|---|---|
| Checkpoint metadata name | Krea 2 Turbo Quark MXFP4 | Qwen Image 2.1 Quark MXFP4 |
| VAE channels / transformer input width | 16 / 64 | 64 / 64 |
| Codec detail that affects scoring | Embedded decoder has 2× output scaling | Decoder has four output channels |
| Baseline schedule in inspected checkout | Turbo, 8 steps, fixed full resolution for this test | External-auxiliary Euler/simple path uses 25 when steps are omitted (the generic plugin default is 40) |

The local Krea configuration enables multiresolution stages. Select ordinary generation, Euler, empty stages and no optional LoRA. Use an opaque RGB input for both branches, encode Qwen with opaque alpha, and score RGB at the source canvas. Record the actual Krea decode and resize path, Qwen alpha handling, and resolved sigma lists. A text-conditioned image edit would give the generator a second path back to A. At the time of the research pass the worker experiment parser exposed initial, advance, noise preview and reference operations. Implementing inversion needs a clean-latent start, access to the model step at chosen sigmas, and independent tensor replay. The existing reference operation alone cannot establish inversion. [Configuration](../../radiance.conf) · [Krea packing and decoder](../../arch/krea2/krea2.cpp) · [Qwen generator](../../arch/qwenimage21/qwenimage21.cpp) · [Worker experiment parser](../../core/server/images.cpp)

Reproduce the metadata inspection from the repository root. These commands open each container read-only.

```sh
build/bin/rad-info --meta models/krea2/krea2-edit-vae.rad
build/bin/rad-info --meta models/qwen-image-2.1/qwen21-quark.rad
```

## First pilot

1. Fix three opaque inputs of the same size before inspecting any reconstructions. Use one generated by each model with its actual starting noise and final clean latent saved, plus one original or openly licensed photograph. Record attribution and a short literal caption for each. Use the identical caption string on both branches and log each model's conditioning settings.
2. Decode each model's deterministic VAE encoding of A directly. Score and save this codec-only reconstruction V. For the two generated fixtures also replay the stored original noise through its own generator to measure repeatability. Invert once from the saved clean latent and once from pixels. Their difference isolates the effect of passing through the image codec.
3. For a transparent baseline, write the native Euler update as x_next = x + (s_next − s) v(x,s,c), with s decreasing during generation. For approximate inversion walk the same grid in increasing order. Verify the local sign, endpoint behavior and guidance against a saved native forward step. A reverse Euler step evaluates the field at the other end of the interval, so it introduces error even in exact arithmetic. If evaluation at zero is undefined, solve the last native forward update for its input using velocity at its native positive sigma. Log the residual and failed solves. Preserve each model's native step budget in the primary run.
4. Save N1 and N2 at the full-noise endpoint. Replay the four combinations below in fresh generation state, with the receiving model's forward schedule. For the swap, preserve raster token order and channel index exactly. Record shapes, dtype, tensor layout and checksums so another reader can reproduce the mapping.
5. For each receiving model run the same caption with a shared fresh standard Gaussian tensor, and with the other image's inverted tensor under a fixed cyclic reassignment of the three inputs. The first measures what the prompt supplies. The second tests whether the inverted code carries information specific to A. Add a fixed channel permutation of the cross-model tensor to probe whether the identity coordinate mapping matters.

| Starting tensor | Krea generates | Qwen generates |
|---|---|---|
| N1 from Krea(A) | **A1**, Krea round trip | Krea → Qwen transfer |
| N2 from Qwen(A) | Qwen → Krea transfer | **A2**, Qwen round trip |

**Readout.** Show A, both codec reconstructions, both own-model reconstructions, both swaps and the controls for every input. Measure RGB PSNR and LPIPS against A on identical canvases. Also measure distance to V to expose the diffusion round-trip error. On generated fixtures, report normalized L2 error to the saved noise. For N1 versus N2, report cosine similarity under the declared packing beside the wrong-image comparison. Show raw per-image values. Three inputs can reveal a broken method or motivate a larger study.

**Decision before expanding.** If own-model replay fails to beat prompt-only and wrong-image controls for an input, mark that transfer result inconclusive and investigate the codec and step residuals. If both round trips work and a swap improves on both controls, report which features survived, such as object position, color or fine texture, and replicate on a held-out licensed set. If only one swap direction works, report it separately. Archive all inputs, failed cases, lossless outputs, tensors, prompts, model and codec hashes, source revision, numerical settings and scoring versions with the eventual report.

**Execution.** The native runner and reproduction guide extend this research protocol. [Reproduction guide](REPRODUCE.md)
