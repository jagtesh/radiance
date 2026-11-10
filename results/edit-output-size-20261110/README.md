# Explicit edit sizes and aspect preservation

The Qwen and FireRed adapters now honor `size: "WIDTHxHEIGHT"`. Neither forces
explicit requests to the reference-derived 512/1024-area canvas. Automatic sizing
remains available by omitting size or choosing `auto`.

- Qwen aligns reference 1 to the exact requested canvas, prepares every reference
  on its native 32-pixel grid, then disables the encoder's further resizing.
- FireRed creates its requested sampling canvas independently of conditioning
  resolution. Its vision and VAE conditioning preserve all reference images.
- Flux2 reference preparation also uses this shared letterboxing path rather than its previous center-crop scaler.
- All preparation uses uniform resizing and **black letterboxing**. No center crop
  or independent horizontal/vertical stretch is used. Integer pixel dimensions
  necessarily round by up to a pixel.
- Existing API upload/pixel budgets remain; Qwen uses a 32-pixel dimension grid,
  FireRed a 16-pixel grid. Invalid geometry fails explicitly.

## Verification

`python-tests.log`: 102 tests passed, including explicit/auto request parsing,
reference/canvas handoff, all-reference conditioning, and reloadable FireRed weights.
`letterbox-probe.py` exercises actual tensor transforms on a 173x91 white source:

| Preparation | Canvas | Preserved content bounds | Padding |
| --- | --- | --- | --- |
| Explicit landscape | 768x512 | 768x404 | RGB 0,0,0 |
| Explicit portrait | 512x768 | 512x269 | RGB 0,0,0 |
| Qwen reference grid | 704x384 | 704x370 | RGB 0,0,0 |
| FireRed reference grid | 1408x736 | 1399x736 | RGB 0,0,0 |
| FireRed vision input | 529x279 | 529x278 | RGB 0,0,0 |

See `letterbox-results.json` for the actual assertions and measurements.
`live-probe.py` exercises two references per request through the public API in both
landscape and portrait orientations. Each output is decoded with Pillow and its
pixel dimensions must equal the requested dimensions. One sampling step is used
for pipeline verification; these are not image-quality or speed benchmarks.
Final live outcomes are recorded in `live-results.json` and their PNG artifacts.

## Repeated-request fix found during validation

The first FireRed request succeeded, but the next request failed while restoring
partially offloaded FP8 text-encoder weights: `Cannot set version_counter for
inference tensor`. This was a persistent-worker lifecycle bug, not an unsupported
resolution. The FireRed workflow now uses `no_grad` so cached quantized weights
retain the tensor version counters required when Comfy rewraps them as Parameters.
Other model contexts remain unchanged. The final live probe must run consecutive
sizes in one worker; restarting between requests would hide the original failure.

`live-before-black-band-update.json` and `live-before-encoder-reload-fix.json`
retain the earlier failures. They are historical diagnostics, superseded by the
final live results. Worker logs may also retain the original trace in their history.

Final Qwen/FireRed live results (two references each, HTTP 200):

| Model | Requested | Actual | Worker reuse |
| --- | --- | --- | --- |
| Qwen edit | 768x512 | 768x512 | First call |
| Qwen edit | 512x768 | 512x768 | Same worker, second call |
| FireRed | 768x512 | 768x512 | First call |
| FireRed | 512x768 | 512x768 | Same worker, second call |

`firered-conditioning-parity.json` confirms its text-conditioning template is byte
identical to the installed Qwen Edit Plus reference. The changed image transforms
preserve aspect ratio and pad black; the conditioning slots and reference-latent
list are retained. Model-generated content itself may change according to the edit
instruction; this receipt verifies the input geometry and exact output canvas.

The updated Flux2 reference path also passed a live edit with 320x160 and 160x320
reference images, returning HTTP 200 at the exact requested 768x512 output size.
See `flux2-reference-result.json`. Final `swift-restored.json` confirms the public
Swift route returned HTTP 200 `READY` with admission policy `wait` after the image
workers were exercised. No whole-router restart was needed for these Python
workflow changes: their workers were reloaded and subsequent cold loads use the
committed implementation.
