# Krea and Kroma Quark checkpoint binding, 2026-11-11

The host plans read the installed artifacts through the native Diffusers directory importer.
The stage adds metadata and a symlink to each original artifact. The text encoder configuration
describes the external Qwen3-VL-4B provider. Its empty weight index records that the local
generator has no encoder weights.

| Native plan | Installed checkpoint | File bytes | Header SHA256 |
| --- | --- | ---: | --- |
| Krea identity edit | `krea2_turbo_quark_mxfp4.safetensors` | 8,178,420,456 | `db7e21ee9e123e579281ca71c7a16cfd755cac5d56a30d615b0b4d045231648a` |
| Kroma 0.3 enhance | `kroma_v03_turbo_quark_mxfp4.safetensors` | 7,535,277,848 | `3dd066a339dcab26aaaf548585ff4664972c4ce67052a90e37aac94f00323b5e` |
| Kroma 0.3.1 generation | `kroma_v031_turbo_quark_mxfp4.safetensors` | 8,178,420,744 | `4670ee5b42aed84810e90315a93af2693cdeab7af4fd5968bcb59c39b08083cd` |

The Krea source identifies `Comfy-Org/Krea-2` revision
`1171f4dc7e325bf3734586942e737872506c73e1`. Kroma 0.3 and 0.3.1 identify `lodestones/Kroma`
revisions `09347873d44464c8a94e2c1059b3eb45bc792490` and
`94bfb29d748c0cd9319e7d9b489b7f9f3a6f6d92`, respectively. All identify Quark revision
`313cb0b78ef364cb937598bc3431c46e28a226f4`. The stager writes each identity into the staged
metadata and refuses a checkpoint passed under the wrong route.

All three headers describe 28 DiT blocks, width 6144, 48 query heads, 12 KV heads,
128 elements per head, 16384 FFN elements, and two layerwise and two refiner text-fusion
blocks. Each image token holds 64 values from the VAE's 16-channel 2×2 patch. ComfyUI revision
`775bf4c1d8106d56752689afd283c5b13dbbab60` supplies the rotary settings, modulation ordering,
normalization epsilon and text encoder metadata. All 32 Wan21 affine constants were compared
with that checkout's `comfy/latent_formats.py`.

| Check | Result |
| --- | --- |
| Native source read | Per artifact, 4,084 checks passed, covering 240 packed weights and 720 sampled code/exponent rows. |
| Host graph plan | All 670 entries accounted for per artifact. Each plan contains 334 logical weights, including 150 `fp4_e2m1*e8m0[1x32]` weights after QKV and gate/up stacking. Zero recipe quantizations. |
| Plain source dtypes | Krea and Kroma 0.3.1 each retain 174 F32 and 10 BF16 logical weights. Kroma 0.3 retains 184 BF16 logical weights. The architecture uses its existing BF16 execution views where declared, with the original source encoding retained in the plan. |
| Mixed text fusion | Packed layerwise blocks retain MXFP4; the BF16 refiners issue BF16 attention-gate and SwiGLU outputs for their plain projections. |
| Architecture tests | All 225 cases passed (279,866 checks). The new case checks flattened modulation ordering and the BF16 refiner conditioning pass. |
| Incorrect source layout | Forcing `transformer.comfy_source=0` on the Krea stage fails on absent Diffusers tensor names. |
| Incorrect geometry | Forcing `transformer.intermediate_size=8192` fails on the actual packed gate/up code and exponent extents. |

Reproduce with a current `rad-convert`, `krea2.so` and `libref.so` from the same ABI. The
host-only `home` has `architectures/krea2.so`, `kernels/libref.so` and an empty `quantizers/`.
Use a new destination directory for each stage.

```bash
base=$(mktemp -d)
experiments=/code/ComfyUI/experiments
python3 tools/stage_krea2_quark.py krea2-edit \
  "$experiments/krea2_mxfp4/weights/krea2_turbo_quark_mxfp4.safetensors" "$base/krea2-edit"
python3 tools/stage_krea2_quark.py kroma-enhance \
  "$experiments/kroma_mxfp4/weights/kroma_v03_turbo_quark_mxfp4.safetensors" "$base/kroma-enhance"
python3 tools/stage_krea2_quark.py kroma-031 \
  "$experiments/kroma_mxfp4/weights/kroma_v031_turbo_quark_mxfp4.safetensors" "$base/kroma-031"
for route in krea2-edit kroma-enhance kroma-031; do
  stage="$base/$route"
  RAD_TEST_QUARK_DIFFUSION_SOURCE="$stage" RAD_TEST_QUARK_DIFFUSION_META="$stage" \
    build/tests/checkpoint_test deployed_quark_diffusion_source_rows_match_the_native_import
  rad-convert "$stage" --home "$host_plugin_home" --max-seqs 1 --plan-only --verbose \
    -o "$base/$route-plan-only.rad"
done
```

The plans resolved every declared operation on the host. Their artifact checks hash the headers
and sample payload rows. GPU dispatch, adapter application, and native output parity remain
unverified. No weight file was copied, no model container was written, and no service was changed.
