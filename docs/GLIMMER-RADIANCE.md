# Muse Glimmer native Radiance archive

## Native vision work paused by user — 2026-11-10

**Status: paused at the user's explicit request.** Swift and AMD Qwen image/video
serving is fixed and deployed; Glimmer image support remains unimplemented and
must continue to advertise `image=false`. Audio was explicitly dropped when no
native trained encoder was available; do not substitute transcription or captions.
The uncommitted transcription prototype, isolated environment and speech weights
were removed. No audio bridge was deployed.

The current shared runtime is `build/releases/media-abi37-20261110`, frozen from
source commit `2e368b4d` with FFmpeg decoding enabled. Native Glimmer text/DFlash
still uses `models/glimmer/glimmer-q5-m2xfp4-df2.rad`, whose metadata declares
`radiance.vision_enabled=0`. The separate compatible perception checkpoint already
exists at `models/glimmer/source/mmproj-kquant.gguf` (publisher hash and revision in
`deploy/radiance-update/glimmer/inputs.json`). Enabling FFmpeg alone does not add
those missing model weights or the missing architecture graph.

**Findings for the next implementation:**

- Projector GGUF: 50 ViT blocks, width1536,16heads/head width96, MLP width8960,
 14x14patches,32x32learned position table, spatial merge2, projected width6656.
 Weights include separate q/k/v with biases, pre/post LayerNorm, patch convolution
 without bias, three bias-free adapter matrices `mm.0/1/2.weight` with
 6144→4096→4096→6656dimensions. The GGUF patch tensor has3channels; its conversion
 has already folded the original temporal dimension. Do not duplicate frames into
 this3-channel tensor.
- Preserve learned position interpolation, one-based axial2Drotary positions,
 sparse32x32patch windows (three layers per four), global every fourth and final
 layer, exact-erf GELU, channel-outer pixel shuffle, and the model's perception
 normalization. Normalization/scattering must match the existing text embedding
 RMS normalization; arbitrary visual embeddings are not compatible.
- Native implementation points: `arch/muse_glimmer/muse_glimmer.cpp` currently has
 no encoder or `MediaRows` scatter. Reuse the architecture patterns in
 `arch/common/rad_block_vit.h`, `core/mm/processor.{h,cpp}`, and
 `core/engine_mm.cpp` where semantics match. The existing AMD dense attention has
 head64/72/80/128/etc. but no declared head96arm; add and numerically verify it.
 Existing `attn_dense` segment boundaries can express sparse windows once patches
 are grouped; avoid approximating rectangular edge-window lengths.
- Importing the separate GGUF remains to implement. `Checkpoint::add_file`
 currently merges safetensors only into a safetensors target; `--add` cannot
 directly merge this GGUF projector into the GGUF target. An explicit mixed-source
 import or a staged dequantized companion can reuse existing target/draft planes;
 preserve the original archive and hashes until a new one validates.
- Implement model-specific resize/normalization and image token insertion. The
 reference uses Lanczos resize with aspect-ratio selection under a configurable
4096merged-token default, `<|image_start|>`, `<|patch|>` placeholders and
 `<|image_end|>`. Verify actual vocabulary IDs from the pinned tokenizer. Do not
 enable video for Glimmer merely because another family supports it.
- Require processor reference fixtures, architecture declaration/step tests,
 reference-vs-native projection comparisons, GPU encoder checks, actual router
 base64 image requests, and retained text/DFlash/tool behavior before enabling
 vision in catalog metadata.

Primary references already inspected: local llama.cpp source at
`/code/lucebox-benchmarks/orcarouter/llama.cpp/tools/mtmd/models/muse-glimmer.cpp`,
its `clip.cpp` and `mtmd-image.cpp`; and the upstream Transformers
[model](https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py),
[image processor](https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/image_processing_muse_glimmer.py),
[shared vision helpers](https://github.com/huggingface/transformers/blob/main/src/transformers/vision_utils.py).
Temporary inspected copies are in `build/glimmer-vision-reference/` (ignored).
The references have interpolation differences: pin the selected implementation,
match the actual checkpoint convention, and establish numerical evidence rather
than silently choosing one. No native Glimmer vision code was changed before the
pause, no archive was modified, and no Glimmer vision test passed.

The completed media repair and live receipts are in
[results/swift-vision-20261110](../results/swift-vision-20261110/README.md).
The remainder of this document records the earlier text-only migration history.

## Decision and initial state

`radiance-glimmer` is deployed through llama-swap, with aliases `glimmer`,
`muse-glimmer-30b` and `glimmer-dflash2`. Radiance serves our native archive made
from `unsloth/Muse-Glimmer-30B-GGUF` UD-Q5 input and the matching Glimmer DFlash2.
The archive is 19.98 GiB (21,449,110,840 bytes), with 756 logical weights.
The initial service supports text, reasoning and tools. Vision is not integrated.

The user-authorized Qwen archive, unused Chroma encoder and redundant Kroma Q3
were removed to make room. Glimmer replaces the deleted Qwen catalog entry;
the old Qwen profile is disabled. Swift's engine/profile and image coexistence
policy remain unchanged. The router was reloaded while idle, preserving PID
2068841 and credentials. Swift was unloaded for the explicitly authorized GPU
tests, losing its KV cache. No service was restarted.

[`inputs.json`](../deploy/radiance-update/glimmer/inputs.json) pins input hashes,
conversion settings and status. The native target/draft graph lives in
`arch/muse_glimmer`, shared draft logic and quantizers in their common modules.
The executable recipe is `data/recipes/glimmer-q5-m2xfp4-df2.recipe`.
`scripts/prepare-glimmer.py` owns verification, download and conversion actions;
it does not alter services or the router. The profile owns runtime settings.
See [the validation receipt](glimmer-validation.json) for artifact provenance,
GPU evidence and the remaining quality/vision limitations.

## Quantization approach

Start with UD-Q5_K_M rather than Q4 to retain more information before converting
again. The current recipe uses adaptive M2XFP4 (`adaptive=1`, `wide=1`) for trunk
linears, BF16 embeddings, FP32 norms and a block-FP8 target output head. Draft
norms, selector and convolution stay wider; its output head is int8. A separate
source-preserving quality comparison remains a validation task, not a completed
result. Vision weights are staged separately and are not in this archive.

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
weights wider, and uses an 8-bit draft head. GPU validation accepted 398 of 1170
proposed tokens (34.0%) across the smoke requests.
The draft's output multiplier and softcap are applied explicitly.

## Implementation boundaries

1. A Glimmer architecture plugin owns the target graph and tensor mapping:
   52 layers, width 6656, 32 query/2 KV heads, 128-dimensional heads, 2048-token
   local attention with every fourth layer global, local-only rotary behavior,
   gated attention, logit scale and final softcap. Match the reference graph
   exactly before introducing performance changes.
   The GGUF target uses consecutive-coordinate rotary pairs (`gptj` in
   Radiance), as llama.cpp's `llama_model_rope_type` declares for Muse Glimmer.
   Its separately imported HF draft uses NeoX split-half rotary. Applying the
   draft convention to the target produced repetitive, invalid GPU replies;
   the architecture regression now checks the target's convention explicitly.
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
   GPU combinations until image coexistence is validated; it currently runs alone.

## Progress and validation gates

- [x] Inspect original Swift conversion and current M2XFP4 implementation.
- [x] Pin Unsloth target, matching draft and vision filenames, revision, sizes
  and publisher checksums.
- [x] Inspect the first MiB of each GGUF using HTTP range requests; record
  observed metadata. Full input checksums are now verified locally.
- [x] Port target architecture and import mappings; test declaration and shapes.
- [x] Check GGUF tokenization against a pinned Hugging Face tokenizer and corpus.
- [ ] Establish unmodified-source logits parity against a reference.
- [x] Integrate matching DFlash2; test declared tap IDs, geometry and logit transforms.
- [x] Measure full-model draft acceptance and compare greedy final answers.
- [ ] Establish reference hidden-state tap and exhaustive rollback parity.
- [ ] Integrate and validate image preprocessing and conditioning tensors.
- [x] Download full pinned target, Glimmer DFlash2 and vision inputs; verify all hashes.
- [x] Build and checksum the native adaptive M2XFP4/DFlash2 archive.
- [ ] Compare source-preserving and adaptive M2XFP4 quality and memory use.
- [x] Configure and enable the Radiance profile and llama-swap aliases.
- [x] Test chat rendering, recipient envelopes, required/lazy tool grammars and
  JSON-schema output; map OpenAI reasoning effort to Glimmer reasoning strength.
- [x] Add and numerically test AMD h128/GQA16 full/sliding attention and scaled softcap.
- [x] Validate text, tools, reasoning, JSON output, context allocation, prefix reuse
  and draft decoding on the GPU; verify the live service advertises no vision.
- [x] Replace the superseded Qwen alternative in the catalog and verify automatic
  loading through the public API without restarting llama-swap.

The selected target, DFlash2 weights/config and vision file total 24.34 GiB;
the independently pinned tokenizer reference adds 26.83 MiB.
Reserve another 24 GiB for output and 2 GiB for scratch. After the user-authorized
Qwen, unused Chroma encoder and Kroma Q3 removals, 51.22 GiB was available before
staging; inputs fit within this conservative budget. No service was restarted.

The initial Glimmer archive is validated for text and draft inference.
The initial profile was `deploy/llama-swap/profiles/radiance-glimmer.json`; it used
the isolated `build/glimmer-pinned` bundle, full 131072-token training context, FP8
KV, one sequence, bounded admission and the published sampling defaults.
The template override changes only the reasoning variable bridge; the original
template remains baked into the archive. Editing the profile takes effect on the
next backend load; explicit catalog changes require an idle router reload.

## Reproduction and lifecycle

`deploy/radiance-update/glimmer/build.json` pins the complete engine patch,
source tree, compiler and gfx1201 build. It is separate from Swift's production
engine manifest. The engine source branch is `update/glimmer-native` and its
clean worktree is `build/glimmer-source`.

```sh
python3 scripts/build-radiance-update.py --config deploy/radiance-update/glimmer/build.json --check
python3 scripts/build-radiance-update.py --config deploy/radiance-update/glimmer/build.json
python3 scripts/prepare-glimmer.py --plan
python3 scripts/prepare-glimmer.py --convert
```

The conversion config supplies `tokenizer_chain`, a verified explicit Hugging
Face processing chain. Token IDs and merge ranks must match the GGUF exactly;
the GGUF retains ownership of BOS/EOS/EOT, control-token types and chat framing.
This also imports the tokenizer's `ignore_merges` policy. The older inferred
`llama4` preset split the Hindi sample differently (315 corpus tokens versus
313 from Hugging Face); the explicit chain passes all 313 golden IDs, including
Unicode and ATEM control tokens. The fixture and independent token IDs live in
`tests/data/chat/glimmer-corpus.txt` and its `.ids` companion. `rad-tokcheck`
accepts GGUF input and `--chain` for this comparison.

The first conversion started before that mismatch was found. After it finishes,
`scripts/prepare-glimmer.py --refresh-tokenizer` reuses every existing weight
plane in place and appends corrected tokenizer/metadata tables. It neither
requantizes nor copies the 20 GiB weight payload. The native writer refuses
changes to existing encodings and archives open in other processes, commits
the header last, and keeps a `.pre-append` rollback header/length. Future fresh
conversions bake the configured chain directly.

After making the GPU available, `python3 scripts/validate-glimmer.py` launches
private target-only and DFlash2 servers from the configured profile. It checks
text/math, attention beyond the sliding window, prefix reuse, required streaming
and non-streaming tools, JSON schema and advertised context/capabilities. It
records responses, timings, metrics and complete logs under the configured
validation output directory, then stops only its own test processes. It does
not enable a profile, edit the catalog or unload router-managed backends.
Test settings are in `deploy/radiance-update/glimmer/validation.json`.

llama-swap owns automatic loading and incompatible
backend eviction when clients select Glimmer. `ttl: 0` deliberately disables
idle unloading, preserving residency until a swap or manual unload. Radiance
owns its queue and KV cache; evicting its process discards that cache. The user
has explicitly authorized backend unloads for this isolated Glimmer validation;
llama-swap itself must stay running.

The vision checkpoint is staged but the perception encoder is not yet integrated; do not
advertise vision or enable a production catalog entry based on download alone.

Sources: [Unsloth artifacts](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF),
[Unsloth guide](https://unsloth.ai/docs/models/muse-glimmer), and the pinned GGUF
header observations in the manifest.

## GPU results and limits

Both target-only and DFlash2 modes passed seven response checks: exact greeting,
arithmetic, a 5475-token sliding-window prompt, required tools, tool-result
continuation, streaming tools and JSON schema. Actual server tokenization matched
all 313 independent Hugging Face IDs. Repeated long prompts reported 5456 cached
tokens in target-only mode and 2048 with DFlash2. This demonstrates reuse, not
full-window cache restoration across process unloads.

DFlash2 decoded the three short text checks at 80.0, 107.7 and 109.5 tokens/sec,
versus 19.5–20.7 without it. These are smoke measurements, not a general benchmark.
Final answers matched in all three greedy comparisons; reasoning text matched
only for arithmetic, so byte-for-byte token-stream parity is not claimed.
The draft-enabled allocation used 17.48 GiB of GPU weights and 951 MiB of KV,
plus activations/driver overhead, with a 2.50 GiB embedding in pinned host RAM.
No full-131072-token prefill, source-logit accuracy benchmark or image coexistence
run was performed. Vision weights remain staged separately and unadvertised.

Raw evidence is under `build/glimmer-validation/20261025T224335Z/`; the public
API load and unchanged-router-PID evidence is `build/glimmer-validation/router.json`.
