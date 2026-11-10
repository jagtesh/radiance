# Image and LoRA GPU reservations

The configured ceiling is twelve total text requests, including the parent.
This is not a guarantee that every context/output allowance fits alongside an
image. `deploy/llama-swap/gpu-policy.json` is the settings source. See
[DYNAMIC_GPU_BUDGET.md](DYNAMIC_GPU_BUDGET.md) for safe resizing and
[TASKS.md](../TASKS.md#2026-11-02) for historical measurements and decisions.
No configured reservation is a measured minimum or universal workload bound.

## Reservation calculation

All policy amounts are **MiB** (1,048,576 bytes); **GiB = 1024 MiB**.

```
reservation = ceil(no-LoRA sampled workload peak MiB + 1536 MiB + LoRA allowance)
LoRA allowance = sum(enabled LoRA tensor bytes) / 1048576 + 512 MiB
```

A profile with no enabled adapters, including required adapters, has **zero**
LoRA allowance: no tensor sum and no extra 512 MiB. A zero-strength adapter is
not enabled. Required adapters absent from the selected stack are included;
a required filename already present in the stack is counted once. Krea Edit's
public `base` profile still has its required identity adapter, so it is not a
no-LoRA baseline. Measurements explicitly remove required and optional adapters.

LoRA estimates read safetensors shapes and dtypes rather than file length. The
installed `LoraLoaderModelOnly` calls `load_torch_file` without casting its source
LoRA tensors; stored F16/BF16/F32 sizes therefore describe the loaded source
precision. Configured precision estimates may widen but never shrink those
sizes. This is a tensor-size estimate, not measured GPU residency: patching,
merging, dequantization, caching and device movement can create additional copies.
The 512 MiB and 1536 MiB buffers remain provisional and combinations require live
validation. File-size fallback is disabled unless explicitly enabled and is
identified in each estimate receipt.

`reservation_mib_override` at workflow or named-profile level supplies a larger
explicit total. Profile settings take precedence. An override cannot undercut the
calculated baseline + headroom + LoRA sum. A workflow without a measurable baseline
must have an explicit provisional override and is not labeled qualified.

Example structure (illustrative amounts, not measurements):

```json
{
  "image_workflows": {
    "example-image": {
      "baseline_peak_mib": 4096,
      "baseline_no_lora": true,
      "baseline_status": "sampled representative no-LoRA workloads; provisional",
      "baseline_evidence": "results/example/results.json",
      "headroom_mib": 1536,
      "allocator_cap_mib": 5120,
      "lora_loaded_precision": "stored",
      "baseline_by_max_pixels": [
        {"max_pixels": 262144, "peak_mib": 3072, "allocator_cap_mib": 4096},
        {"max_pixels": 1048576, "peak_mib": 4096, "allocator_cap_mib": 5120}
      ],
      "lora_profiles": {
        "larger-stack": {
          "extra_headroom_mib": 512,
          "reservation_mib_override": 10240,
          "allocator_cap_mib_override": 9216,
          "allow_file_size_fallback": false
        }
      }
    }
  }
}
```

The smallest measured tier covering the requested pixel count is selected. Unknown
larger tiers fail admission instead of extrapolating a peak. Qwen Edit uses its
independently measured edit baseline. Its automatic canvas follows the first
reference at approximately 512² pixels; explicit canvases follow the
[edit API contract](API_REFERENCES_AND_WAITING.md). Qualify larger requested edit
canvases separately; a historical default-canvas peak is not their measurement. Aspect ratios and
reference content may change workspaces, so a pixel tier is a qualified sample
boundary, not proof for every image of that area.

## Allocator policy and measurement interpretation

Worker-private VRAM includes resident weights, temporaries, workspaces and allocator
cache. It excludes Radiance and the remote Mac encoder/VAE. A driver sample is not
an exact instantaneous maximum; sampling gaps are recorded. PyTorch high-water
allocated/reserved bytes supplement it but do not include every driver allocation.

Broad-budget and bounded-allocator measurements are retained separately. Krea at
1024 square used about 8.74 GiB private VRAM with a 15.5 GiB allocator cap, versus
about 2.85 GiB with a 5 GiB cap and offloading. Both are measured footprints under
different policies. Neither establishes a model's minimum requirement. The
installed Comfy memory manager honors the allocator fraction and streams/offloads
weights accordingly. The bounded policy is selected to leave more capacity for KV.

The policy's allocator cap is an upper bound for the no-LoRA worker. LoRA allowance
is added, and the result is bounded by reservation minus 512 MiB for non-PyTorch
allocations. An explicit profile allocator override must also fit that bound.
Resolution tiers may provide a larger allocator cap. Raising only a reservation
need not cure an allocator OOM; the corresponding cap may also need raising.

The earlier Qwen 4.55 GiB sample was a small-workload peak under its previous
allocator policy. Its proposed 4.55 + 1.5 = 6.05 GiB reservation was a provisional
starting point, not a measured requirement for editing or larger resolutions.
The new policy uses independently measured no-LoRA bounded baselines and validates
the resulting lower or larger totals through the router.

## Ownership and profile transitions

The launcher acquires the full reservation before starting a tensor owner. LoRA
workflows initially load an internal adapter-free idle stack, never used for
inference. This prevents a large default stack from blocking a request for a
smaller named profile before the request can be inspected.

The service serializes generation. Before a profile, workload tier or applicable
budget changes, it stops and reaps the old private worker, waits for its private
VRAM to disappear from driver accounting, and keeps the old reservation until
then. It then acquires the new full calculated reservation, safely shrinking or
draining Radiance as necessary, before starting the new worker and loading the
selected adapters. Restarting the tensor owner discards old model clones, patches
and allocator caches. This deliberately trades reload latency for clear ownership.

Unsafe native shrink returns 409 and can drain new text admissions while existing
requests finish. Text capacity waits by default; opt-in rejection mode returns
429 with Retry-After. Image
admission failure does not truncate active text. A failed image/profile operation
leaves the private engine stopped; unload/reload that model before retrying. No
automatic image generation retry is performed. Model unload releases the lease and
grows KV; failed growth is deferred safely. Startup alongside an image may still
limit the initial KV virtual carve, as described in the native memory contract.

Unlisted video/image workflows remain exclusive. Simultaneous multiple image
workers with a text model are not enabled by the routing matrix. Z-Image remains
unqualified because its configured `qwen_3_4b.safetensors` encoder is absent; its
explicit provisional override is not a measurement.
