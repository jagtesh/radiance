# Native Glimmer archive

The configured input is Unsloth's `Muse-Glimmer-30B-UD-Q5_K_M.gguf` with the
matching `z-lab/Muse-Glimmer-30B-DFlash2` draft. Inputs and publisher checksums are
pinned in [the manifest](../../deploy/radiance-update/glimmer/inputs.json).

The output is `glimmer-q5-m2xfp4-df2.rad`. Q5 describes the input; inference uses
adaptive M2XFP4 linears and wider embeddings, norms and heads from
[the recipe](../../data/recipes/glimmer-q5-m2xfp4-df2.recipe). This is not a
claim of original BF16 accuracy or a trained ParoQuant conversion.

The initial archive supports text and DFlash2. The downloaded vision projector
is staged separately; the native perception encoder is not integrated. Do not
advertise vision from the source model's capabilities alone.

Conversion and GPU validation are in progress. The Radiance profile is disabled
until validation succeeds. See [the implementation and validation record](../../docs/GLIMMER-RADIANCE.md)
for build pins, tokenizer verification, lifecycle ownership and progress.

Large inputs and generated artifacts are ignored by Git. The manifest, recipe,
engine source/patch, profiles and validation receipts are tracked. A preallocated
archive file is not evidence of a completed conversion; require converter exit
success and the final validation receipt.
