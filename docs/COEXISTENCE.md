# LLM and image residency

## Work in progress

Configure llama-swap's matrix router to allow Radiance plus one light image
backend, or multiple light image backends without Radiance. Keep heavy image/video
workflows exclusive. Each inference service retains its own queue; no new gateway
or shared scheduler is introduced. Manual model load/unload remains available in
the llama-swap app and at `POST /api/models/unload/<model-id>`.

Planned light backends: Qwen Image 2.1 Q4 (generation or editing), Kreation/Krea2 Q4,
Moss SFT INT8, and Z-Image Turbo INT8. Qwen generation/editing are alternatives
because separate service processes duplicate the same weights. Z-Image weights
exist but require a Python model engine/workflow and catalog entry.

Progress:

- [x] Inspect installed model weights and upstream v266 matrix semantics.
- [x] Add Z-Image Python engine/workflow using installed weights and libraries.
- [x] Configure allowed combinations in YAML; test real router behavior with fake workers.
- [ ] Apply while idle and run representative GPU coexistence checks.
- [ ] Record measured limits, manual controls and final configuration.

Radiance retains full 262144 context configuration. Its attention/KV allocation
plus weights consumes most of the 32 GiB GPU; media backends may offload weights
to host memory and run slower. An allowed combination is a residency policy, not
a guarantee that arbitrary simultaneous resolutions/prompts fit. Host/GPU memory,
request order and active inference peaks still matter. No LTX Mac migration or
optional prompt-expansion GPU retest is included here.

Z-Image default validation passed: 1024 square, 8 steps, 36.517 seconds,
using the installed INT8 ConvRot transformer, CPU Qwen3 text encoder, and AE VAE.
All 33 CPU inference tests pass, including the real-router matrix eviction and
manual unload test. GPU metrics are live via the already installed
`/opt/rocm/core-10.0/bin/rocm-smi`, discovered through the unit PATH. YAML
`performance.disabled: false` and `performance.every: 5s` control polling. The idle
router was restarted to enable discovery; no backend/KV was resident. Monitoring
evidence: `build/pytorch-validation/gpu-monitor.json`.
