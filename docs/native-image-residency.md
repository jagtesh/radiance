# Native image residency through llama-swap

`scripts/stage-native-image-router.py` prepares a separate router configuration.
It does not restart anything or modify the active configuration. Models must be
selected explicitly and all local artifacts must exist. Existing matrix rules,
legacy groups, model IDs, aliases, endpoints, and unselected commands are preserved.

For example, using system Python with PyYAML:

```bash
python3 scripts/stage-native-image-router.py \
  --base runtime/llama-swap/active.yaml \
  --models qwen-image qwen-edit kroma-031 kroma-enhance \
  --gpu-policy deploy/llama-swap/gpu-policy.json \
  --output runtime/llama-swap/native-images
runtime/llama-swap/llama-swap \
  -config runtime/llama-swap/native-images/config.yaml -validate
python3 scripts/radiance_profiles.py show \
  runtime/llama-swap/native-images/profiles/qwen-edit.json
```

The staged `config.yaml` starts the native C++ binary directly for each selected
model, with `--gpu-policy` and `--gpu-peak-mib` on the command line; the engine
takes its own GPU lease. No Python process runs between llama-swap and the engine.
The staged `profiles/*.json` record what each command was generated from. The
native process calls the Mac conditioning and VAE services over HTTP. Each selected
model keeps the `--gpu-policy` of its command in the base configuration when
present; `--gpu-policy PATH` overrides it. The state
directory remains the shared policy's directory so native images and text share
admission accounting. A base mode without a policy remains without one.

The manifest at `deploy/llama-swap/native-images.json` names the current local
Qwen and Kroma artifacts. Qwen image and edit intentionally remain separate process
IDs even though their weights have the same path. This preserves the existing
matrix choices. Switching between them may reload those weights. Krea identity
editing is excluded: its measured identity-only residency is about 12.47 GB,
and the normal style LoRA stack and corresponding memory envelope remain pending.

All capacities are explicit. Repeatable overrides use `MODEL=VALUE`:

```bash
python3 scripts/stage-native-image-router.py \
  --models qwen-edit --output runtime/llama-swap/native-images-custom \
  --model-path qwen-edit=models/qwen-image-2.1/qwen21-quark.rad \
  --home-path qwen-edit=work/qwen-edit-native-bench/home \
  --aux-path qwen-edit=work/qwen-edit-native-bench/aux.json \
  --batch-tokens qwen-edit=2048 --context-tokens qwen-edit=2048 \
  --peak-vram-mib qwen-edit=6656 --max-pixels qwen-edit=262144 \
  --max-refs qwen-edit=1
```

`--binary` changes the executable. `--gpu-memory-mib MODEL=N` changes the global
effective card budget used by native placement planning, after other resident
allocations are deducted. It is not a per-process cap: setting it to 12288 MiB
can prevent Kroma startup when Qwen is already resident. The manifest leaves it
unset. It is distinct from the `--peak-vram-mib` lease reservation.
The latter must cover resident weights, retained activation/conditioning buffers,
and request peaks. Neither is a general allocator hard cap. The defaults reserve
6656 MiB for Qwen and 9216 MiB for Kroma, based on provisional observed peaks
of 5781 and 8297 MiB respectively. These figures concern bounded test workloads;
they do not establish arbitrary request safety or production co-residency.

The staged profiles first requested at most 262144 output pixels and one reference; since 2026-11-13 `kroma-031` takes 1048576 and `kroma-enhance` 2359296 (1536 x 1536), now that each runs alone.
The selected executable must include the HTTP admission bounds in
`core/engine.cpp`; an older executable is not sufficient.
Native HTTP admission enforces the advertised latent-token and reference bounds.
Fixed-buffer architecture allocations can remain larger; the startup warning
describes that retained allocation. A default output canvas larger than the
configured cap returns HTTP 400: clients should specify `size: "512x512"` for
these staged profiles. Kroma enhancement preserves the source dimensions and must
receive a bounded source. Reference preprocessing and conditioning allocations
also need live peak validation; a 512x512 output test does not establish arbitrary
reference dimensions, prompts, LoRAs, or concurrent-request safety.

The existing router matrix selects which processes can coexist. Normal swaps
wait for victims' proxied requests to finish, stop only the selected victims,
wait for process exit, then start the requested process. The native server handles
SIGTERM and drains HTTP work; its lease ends when the process exits. Forced explicit unload can
interrupt requests. Upstream swap teardown currently uses `healthCheckTimeout`
(600 seconds in this deployment); explicit unload uses `unloadTimeout` (30 seconds).

No image sleep/wake or weight-release endpoint is required for this integration.
`/admin/memory` controls text KV capacity and does not unload native image weights.
When the staged configuration is activated, the existing router operations can
preload and selectively unload a model without changing the coexistence policy:

```bash
curl -fsS -H 'Authorization: Bearer local' \
  http://127.0.0.1:8000/upstream/qwen-edit/health
curl -fsS -H 'Authorization: Bearer local' \
  http://127.0.0.1:8000/running
curl -fsS -X POST -H 'Authorization: Bearer local' \
  http://127.0.0.1:8000/api/models/unload/qwen-edit
```

Use the deployment's actual router origin and configured API key. The health
request starts the selected backend through the same router policy; unloading
targets that model ID. `/running` reports the processes still resident.

Before any production cutover, validate the staged router, HTTP size/ref rejection,
each real image route, both load orders, selective eviction with unrelated models
preserved, lease release after exit, and peak VRAM under the actual allowed request
and concurrency bounds. Production cutover and those live coexistence checks are
separate from successfully staging this configuration.

Validation on 2026-11-11: `runtime/llama-swap/native-residency-ready/config.yaml`
preserves the active matrix and validates all 21 model entries. Its four native
profiles use the same shared GPU policy. An isolated live router kept Qwen and
Kroma resident together, swapped Qwen variants without replacing Kroma, unloaded
Qwen selectively, and cleared all image leases after unloading. A real Qwen edit
matched the previous native output byte for byte. The oversized HTTP request was
refused with 400. Receipts are in
`results/native-image-migration-20261110/residency/receipt.json`.
The HTTP image suite passed 424 checks over 24 cases; native lifecycle and existing
budget/service tests passed. At that staging checkpoint, production routing had not been switched.
The deployment record below supersedes that status; broader sizes remain unqualified.

Production activation on 2026-11-11 uses the committed
`deploy/llama-swap/profiles/native-*.json` profiles and durable binaries/plugins in
`runtime/releases/native-images-20261111` (no runtime links into `/tmp`). The active
router preserves its previous matrix rules. Its prior configuration is retained
at `runtime/llama-swap/rollback/native-images-20261111/active.yaml`.
Real requests through port 8000 passed for Qwen Image, Qwen Edit, Kroma .031, and
Kroma enhancement. Request receipts and release hashes are in
`results/native-image-migration-20261110/production/`. The 262144 output-pixel and
one-reference limits remain in force; all other catalog backends retain their
existing implementations.

Production Swift/Qwen co-residency also passed in both load orders. Both served
requests, Qwen outputs matched the prior native fixture, and selective Qwen
unload retained the same Swift process. This is lifecycle/functional validation,
not a concurrent throughput benchmark. The mode renderer preserves native
profiles and configured matrix sets on future shared-mode renders.

Unsupported catalog entries use Radiance's native API-only mode:
`--disabled-model-reason TEXT --served-model-name ID`. This bypasses model loading,
GPU initialization and auxiliary calls. Its health probe returns 200 so the
router can reach it; inference endpoints return HTTP 503 with JSON
`error.code: "model_disabled"`, `error.type: "service_unavailable"`, and a message
explaining that the model is disabled until fully implemented and validated in
the C++ inference harness. Direct `/v1/models` metadata marks the model disabled.
There is no new llama-swap rejection rule or Python inference fallback.

The affected catalog entries are ESRGAN, FireRed, FLUX2, Anygles (both variants),
Krea Edit, Kreation (both variants), the older Kroma variant, LTX image/text video,
MOSS, Spaceship and Z-Image. Qwen Image/Edit, Kroma .031/enhancement and all three
text profiles remain enabled. The per-model reasons are recorded in
`results/native-image-migration-20261110/production/disabled-models.json`.
Future shared-mode rendering preserves the native rejection commands without
assigning GPU leases. Restoring a model requires a qualified native implementation
and replacing its `disabled-*.json` launch profile; it does not retry a legacy
backend automatically.
