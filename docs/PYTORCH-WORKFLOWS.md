# PyTorch workflow services

## Decision and boundaries

Unsloth checked at upstream commit `b276691bb5aad4e192f56d6c0d7c11c399558c7b`
(2026-10-24). Its `studio/backend/core/inference/diffusion_lora.py`,
`supports_lora()`, rejects GGUF + Diffusers LoRAs. The native engine's
`_NATIVE_LORA_FAMILY_TOKENS` excludes Krea. This is a source-level blocker for
our existing Krea-2-Turbo Q4 GGUF plus three adapters, not a claim that all
Unsloth Krea inference is unsupported. INT8/FP8 bake or dense weights would be
a different deployment and require separate AMD/memory validation.

Source: https://github.com/unslothai/unsloth/blob/b276691bb5aad4e192f56d6c0d7c11c399558c7b/studio/backend/core/inference/diffusion_lora.py#L673

Implement an intermediate PyTorch backend that reuses installed Comfy inference
libraries and specific node methods. Do not launch Comfy's HTTP server, UI,
prompt queue, history store, graph executor, or arbitrary node discovery.
This is not yet a standalone distribution of those libraries; keep their
licenses and installed source intact rather than copying code without provenance.

- llama-swap owns public routing, aliases and process residency.
- The workflow API owns request validation, bounded admission, timeouts and responses.
- One private worker owns loaded tensors and executes an explicit Python pipeline.
- A JSON recipe owns model/VAE names, ordered adapters and all sampling defaults.
- Clients select a named workflow using OpenAI's `model` field. Clients cannot
  replace weights, adapters or execute arbitrary graphs.

Krea recipe order follows actual graph edges: base -> RLY adapter (0.8) ->
PornKrea2 (0.8) -> realism_engine (1.2). Node numbering/display titles are not
execution order. Preserve the remote Mac Krea encoder, Euler/simple, CFG 1,
8 steps, 768 square and tiled VAE decoding.

## Progress

- [x] Audit current upstream Unsloth's exact quantization/LoRA gates.
- [x] Identify the existing Krea graph's execution order and inference primitives.
- [ ] Add file-based recipe and explicit persistent PyTorch worker.
- [ ] Add thin API with bounded queuing and safe cancellation/worker ownership.
- [ ] Verify configuration and lifecycle/error paths with CPU tests.
- [ ] Run real AMD inference with the exact three adapters and defaults.
- [ ] Document launch/integration and remaining workflow migrations.

Do not restart the running router to install this experiment. Stage a separate
profile and validate it in isolation. GPU validation must respect existing model
residency; record any unload explicitly. Do not claim the other workflows have
migrated on the strength of Krea alone.
