# Muse Glimmer native Radiance archive

## Decision and current state

Use `unsloth/Muse-Glimmer-30B-GGUF` as the input to our own archive, replacing
the proposed Apple MLX package. Keep llama-swap as the lifecycle owner and
Radiance as the intended inference backend. No service has been restarted,
no weights removed, and no Glimmer entry enabled by this preparation.

The pinned inputs and proposed quantization settings live in
[`deploy/radiance-update/glimmer/inputs.json`](../deploy/radiance-update/glimmer/inputs.json).
The native target/DFlash2 port is in progress in `arch/muse_glimmer`; it is not
GPU validated or deployed. The executable quantization recipe is
`data/recipes/glimmer-q5-m2xfp4-df2.recipe`. `scripts/prepare-glimmer.py` reads
the manifest for checksum verification, downloads and conversion settings.
Use `--plan` before `--convert`. Neither command alters services or the router.

## Quantization approach

Start with UD-Q5_K_M rather than Q4 to retain more information before converting
again. Compare two candidates: source GGUF encodings preserved where supported,
and adaptive M2XFP4 (`adaptive=1`, `wide=1`) for supported linear weights. Keep
norms, embeddings, output head and vision weights at source precision initially;
choose changes using measurements rather than a blanket glob rule.

Our M2XFP4 quantizer searches exponent biases and subgroup multipliers. Its local
weight-error guarantee is relative to plain MXFP4 on the supplied weights, not
the original BF16 checkpoint or end-to-end model accuracy. Re-encoding Q5 adds
error and does not retain Unsloth's original quality claims automatically.
Importance-weighted or activation-calibrated alternatives require real model
calibration data and supported quantizer paths. This is not ParoQuant training:
no learned rotations are available from this GGUF.

Use the separately published `z-lab/Muse-Glimmer-30B-DFlash2` safetensors
checkpoint, pinned in the manifest. This is the actual Glimmer DFlash2 model;
Unsloth's `dflash-kquant.gguf` is an older drafter and is no longer selected.
The recipe applies adaptive M2XFP4 to draft linears, keeps norms and selector
weights wider, and uses an 8-bit draft head. Measure acceptance before promotion.
The draft's output multiplier and softcap are applied explicitly.

## Implementation boundaries

1. A Glimmer architecture plugin owns the target graph and tensor mapping:
   52 layers, width 6656, 32 query/2 KV heads, 128-dimensional heads, 2048-token
   local attention with every fourth layer global, local-only rotary behavior,
   gated attention, logit scale and final softcap. Match the reference graph
   exactly before introducing performance changes.
2. Checkpoint import owns GGUF metadata and tensor normalization, including
   merging a separately packaged draft and vision projector. The current
   `--draft-model` path must be verified for this GGUF; its existence alone does
   not prove Glimmer import works.
3. The draft integration owns the five-layer, 16-token-block draft, its eight
   KV heads, 2048-token window, target feature taps, embedding/head sharing,
   positional behavior and rejection rollback. Header taps `[2,14,26,38,50]`
   differ from the model card's zero-based layer labels `[1,13,25,37,49]`;
   establish the exact capture convention with reference tensors.
4. Vision integration owns the 50-layer perception encoder, projector,
   preprocessing, spatial merge and token insertion. Reuse existing kernels
   only where their numerical semantics match. Advertise vision only after
   this deployed path passes validation.
5. Conversion settings own encoding choices. Shared quantizers and kernels stay
   reusable; architecture code must not encode a particular quantization policy.
6. Radiance owns inference scheduling and KV/prefix cache. llama-swap owns model
   routing, process lifecycle and coexistence policy. Keep Glimmer outside shared
   GPU combinations until its memory footprint is measured.

## Progress and validation gates

- [x] Inspect original Swift conversion and current M2XFP4 implementation.
- [x] Pin Unsloth target, matching draft and vision filenames, revision, sizes
  and publisher checksums.
- [x] Inspect the first MiB of each GGUF using HTTP range requests; record
  observed metadata. Full-file checksums have not yet been verified locally.
- [ ] Port target architecture and import mappings; test declaration and shapes.
- [ ] Establish unmodified-source logits/tokenization parity against a reference.
- [ ] Integrate matching draft; test hidden-state taps, acceptance and rollback.
- [ ] Integrate and validate image preprocessing and conditioning tensors.
- [x] Download full pinned target, Glimmer DFlash2 and vision inputs; verify all hashes.
- [ ] Build candidate archives.
- [ ] Compare source-preserving and adaptive M2XFP4 quality and memory use.
- [ ] Stage a disabled config-based Radiance profile and accurate capabilities.
- [ ] Validate text, tools, vision, context bounds and draft decoding on the GPU.
- [ ] Replace the superseded Qwen alternative in the catalog after validation;
  perform any live cutover subject to the existing no-restart/cache constraints.

The selected target, DFlash2 weights/config and vision file total 24.34 GiB.
Reserve another 24 GiB for output and 2 GiB for scratch. After the user-authorized
Qwen, unused Chroma encoder and Kroma Q3 removals, 51.22 GiB was available before
staging; inputs fit within this conservative budget. No service was restarted.

The initial Glimmer archive is a text/draft development artifact. The vision
checkpoint is staged but the perception encoder is not yet integrated; do not
advertise vision or enable a production catalog entry based on download alone.

Sources: [Unsloth artifacts](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF),
[Unsloth guide](https://unsloth.ai/docs/models/muse-glimmer), and the pinned GGUF
header observations in the manifest.
