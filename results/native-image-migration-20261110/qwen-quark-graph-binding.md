# Qwen Image 2.1 Quark checkpoint binding, 2026-11-11

`qwen-image` and `qwen-edit` select `qwen_image_2_1_quark_mxfp4.safetensors` through the local
Quark loader. The source used here is the original installed file at
`/code/ComfyUI/experiments/qwen21_mxfp4/weights/qwen_image_2_1_quark_mxfp4.safetensors`.
It contains 457 tensor entries and is 3,979,458,224 bytes. Its 87,720-byte safetensors header has
SHA256 `cf251be7c36bde91c9a4d57e4e6d499cc2a478f8189a1ee7fbe71efaa37aecc5`.
The header identifies Comfy-Org/Qwen-Image-2.1 revision
`aacf31a6d48e707f352ecba714cee0680da3479b` and AMD Quark revision
`313cb0b78ef364cb937598bc3431c46e28a226f4`.

The native stage uses the existing Diffusers directory reader, one symlink to the original
checkpoint, and metadata files. An empty local text encoder weight index pairs the exact external
Qwen3-VL-8B metadata with the Mac conditioner. ComfyUI revision
`775bf4c1d8106d56752689afd283c5b13dbbab60` supplies the rotary axes, epsilon, the `[gate; up]`
row order, conditioner configuration and the VAE affine values. All 128 affine constants were
compared against the installed `comfy/latent_formats.py`. The VAE channels match the public
native HTTP test against the configured VAE fingerprint.

| Check | Result |
| --- | --- |
| Native source import through the stage | 3,268 checks passed. All 192 packed weights and 576 sampled code/exponent rows matched source bytes. |
| Native architecture and conversion plan | 201 logical weights, 128 `fp4_e2m1*e8m0[1x32]` and 73 BF16, with no unused source entries and zero recipe quantizations. |
| Fused MLP | All 32 blocks read `[24576,4096]` logical code matrices and their `[24576,128]` E8M0 planes as one `[gate; up]` source each. The declaration retains both row parts. |
| Architecture tests | All 224 cases passed (279,838 checks), including 295 checks in six Qwen Image 2.1 cases and fused row parts on tensor-parallel rank 1 of 2. |
| Wrong source layout | Forcing the split mapping failed on the missing `img_mlp.gate_layer.weight` entries. |
| Wrong source geometry | Forcing MLP ratio 2 failed on the expected `[16384,4096]` code and `[16384,128]` scale views. |
| Changed source header | A same-size sparse fixture with one altered header byte was refused before metadata was written. |

Reproduce from `/opt/radiance` with a current `rad-convert`, `qwenimage21.so` and `libref.so`
from the same ABI. The host-only `home` contains the architecture in `architectures/`, `libref.so`
in `kernels/`, and an empty `quantizers/`. The staged directory must be new.

```bash
source=/code/ComfyUI/experiments/qwen21_mxfp4/weights/qwen_image_2_1_quark_mxfp4.safetensors
stage=/tmp/radiance-qwen21-quark-stage
python3 tools/stage_qwenimage21_quark.py "$source" "$stage"
RAD_TEST_QUARK_DIFFUSION_SOURCE="$stage" RAD_TEST_QUARK_DIFFUSION_META="$stage" \
  build/tests/checkpoint_test deployed_quark_diffusion_source_rows_match_the_native_import
rad-convert "$stage" --home "$host_plugin_home" --max-seqs 1 --plan-only --verbose \
  -o /tmp/qwen21-quark-plan-only.rad
```

Every declared operation had a host candidate in the plan. R9700 device dispatch, the deployed
activation/attention arithmetic, end-to-end images and edits, and adapter execution remain
unqualified. The stager hashes the header, and the source test samples payload rows. The run wrote
no model container and allocated no GPU memory.
