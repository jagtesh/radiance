# Open work and paused tasks

Status consolidated 2026-11-10. Historical results are in [TASKS.md](../TASKS.md);
old runbooks are not instructions to rerun their service mutations. Preserve active
requests and contexts. Service restart, unload or KV discard needs separate user
authorization. Staged code/configuration is not a deployed or qualified route.

## Pipeline integration

[PIPELINE_API_FEEDBACK.md](PIPELINE_API_FEEDBACK.md) tracks all ten client reports
and image parameters. Remaining gates include image-resident LLM concurrency,
draft/refine co-residency, seed reproducibility, vision prefix reuse and throughput,
public capacity discovery/header propagation, missing Z-Image encoder and Kroma
coexistence. Keep routing restrictions until memory peaks and real requests qualify
an expanded combination. Queueing does not create additional GPU capacity.

## Native Qwen Image 2.1 migration

The 2026-11-10 request expands local native migration to all llama-swap image
workflows, keeping Mac encoder/VAE services over HTTP. The current catalog,
implementation gaps and staged API compatibility changes are recorded in
[native image migration](NATIVE-IMAGE-MIGRATION.md). Qwen remains the first
integration path below; the broader image scope is explicitly authorized.

Scope: Qwen generation and ordered reference edits first. Preserve model IDs,
request/response semantics, image preparation, reference order, steps, seed,
conditioning, LoRAs, cancellation and admission. No silent checkpoint/quantization
substitution or dropping references to obtain speed.

The intended local path is C++/native throughout, using explicitly configured,
interchangeable native local or remote text/vision and VAE adapters. Remote Mac
MLX/MPS providers may remain Python; the local path must not invoke a Python
bridge or per-request SSH process. Remote configuration must avoid loading unused
local encoder/VAE weights. No silent local/remote fallback.

Completed: staged C++ HTTP adapters and a persistent Mac application that loads
shared text/vision and VAE models once. [Mac application instructions and current
qualification gates](../deploy/macpro/README.md). The production router still
selects `inference_service.workflows.qwen_image` / `qwen_edit`, not the native
`qwenimage21` migration candidate.

Remaining:

- Qualify shared MLX/MPS/model-manager state under concurrent requests; mutable
  tokenizer/wrapper/request state must be private. Wrapper copying alone is not
  evidence of isolation. Account for disconnected work until it actually settles.
- Wire typed adapter settings to CLI/files, native preparation, conditioning,
  external reference latents, denoising and remote decoding.
- Establish deployed Quark checkpoint compatibility with native DiT operations.
- Run source-tensor/component checks and then complete public generation/edit
  parity through llama-swap, including error/cancellation and memory contention.
- Install/start/switch services only with the relevant authorization. FireRed,
  Flux2 and Krea are now explicitly in the expanded image scope; audio/video and
  the paused LTX Mac encoder migration remain separate.

## Glimmer vision — paused by user

Paused 2026-11-10. Keep `image=false`; the text archive declares
`radiance.vision_enabled=0`. Compatible perception weights are staged in
`models/glimmer/source/mmproj-kquant.gguf`, with identity in
`deploy/radiance-update/glimmer/inputs.json`. FFmpeg support does not implement
this model's missing encoder/scatter graph. Native audio was dropped: no trained
native encoder was available; captions/transcription are not substitutes.

On explicit resumption, implement the trained vision preprocessing and graph in
`arch/muse_glimmer/` and the media processor, matching independent source tensors
before rebuilding/advertising a vision archive. Preserve learned positions,
axial rotary/window behavior, spatial merge, normalization and scatter semantics.
The projector tensor already has three channels; do not duplicate frames into it.
The old detailed findings remain recoverable through the cleanup manifest.

## LTX Mac encoders — paused by user

Paused 2026-10-24. Both prompt expansion and LTX conditioning remain local. The
historical blockers were about 7.8 GiB free Mac disk versus about 20 GiB of encoder
weights, and unsupported MPS `aten::_int_mm` for INT8 ConvRot. Recheck those facts
only after explicit resumption; historical values are not current inventory.
Resolve storage and validated arithmetic/runtime support, compare conditioning,
then qualify both video workflows before switching placement. Do not silently
activate CPU fallback or claim it is fast.

## Decode and forest experiments

Use matched engine/architecture/kernel bundles; older ABI28/29 forest receipts
are not ABI37 validation. Production remains neural DF16 with coupling off, as
selected in the current configuration guides. No general sustained 150 tok/s
claim is established; genuine successful individual task runs remain in history.

For new decode work, screen approximately 5K input / 512 generated tokens with
verified KV reuse, then confirm survivors at natural EOS, higher context and
quality/correctness. Record full speculative-round committed throughput, cache
hits, acceptance, token provenance, per-interval minima, prefill and TTFT. Keep
CPU verification capacity separate from the neural drafter's trained block.

Recovered original-code, reconstructed component, host/emulated, GPU and full
serving evidence must stay distinct. Old documentation-inferred E1–E5 winners
remain excluded. Forest component gates do not establish complete request-state,
RNG/grammar, attention/KV, recurrent/convolution, selected-path commit, cancellation
and continuation parity. Qualify these before promoting any tree scheduler.
Reproduction code remains in `experiments/megacapybara/`, `experiments/deepinfer/`
and `tools/dflash/`; retain raw receipts and invalid-run notices.

## Strix Halo

Scope remains node2/node3 only; do not touch node1. Shared stored layouts and
minimal unified-memory accounting changes were the agreed approach. Earlier
zero-stub/selftest successes belong to their tested revisions. The final
2026-10-29/30 six-lane tuning pass was recorded outside this checkout and lacked
final verification; reconcile actual source/artifacts and run reference/device,
model and performance checks before claiming it complete. Historical node state
and temporary scaffolding are not a current deployment runbook.
