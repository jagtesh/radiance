# Workflow and LoRA VRAM budgets

The current dynamic modes target **12 total concurrent text requests**, including
any parent agent. They share actual available KV capacity; twelve is a ceiling,
not a promise that every context mixture fits beside every image profile.
`gpu-policy.json` contains the operational settings. Use
`scripts/inference-mode.py shared --apply` or `text --apply` to render and restart
llama-swap. Text-only mode removes image/video models. The native safe KV resize,
context admission and drain contract remains documented in
[DYNAMIC_GPU_BUDGET.md](DYNAMIC_GPU_BUDGET.md).

## Decision record: original intent and rationale (2026-11-02)

This section preserves why the settings were chosen. The measurements and service
state below are a record of the implementation-time validation, not a claim that
the running configuration will always remain identical. The original refinement
request is reproduced verbatim at the end of this document.

The initial idea was to let multiple text agents use a shared KV pool rather than
assigning a fixed VRAM slice to each worker. Text-only mode would make the GPU
available to text inference; shared mode would give image workloads the capacity
they reasonably need and let Radiance use the remainder. Both KV capacity and
context admission needed to change with the running workloads. Shrinking might
require evicting idle caches or draining active work, but must preserve active
requests rather than silently truncate their context or output allowance.

The desired concurrency was refined to twelve total text agents, including the
parent. Representative sizing was roughly 8,000 input tokens per child and
25,000–30,000 or more for the parent, with system instructions and tools alone
potentially accounting for 4,000–5,000 tokens. Admission therefore counts actual
rendered input, maximum allowed output, block rounding and speculative lookahead;
these example sizes are not fixed per-agent allocations. For example, a 25k parent
with 4k output allowance plus eight 8k children with 2k output allowance requires
about 109k shared tokens before the rounding/lookahead margin.

The original performance criterion was to benchmark concurrency until aggregate
throughput stopped improving meaningfully or individual streams became slow,
with less than 30 tok/s considered slow. The user also identified a benchmark
pitfall: repeating prompts could reuse KV and invalidate a cold-input comparison.
The qualification therefore used distinct tasks, disabled prompt caching, verified
zero cached tokens, and counted real inference input tokens including tools.

The image refinement started from these historical policy envelopes:

| Workflow | Original reservation, GiB | Interpretation |
| --- | ---: | --- |
| Krea / Krea Edit | 6.5 | Conservative policy envelope; not a measured minimum |
| Moss | 7.5 | Conservative policy envelope; not a measured minimum |
| Qwen Image / Qwen Edit | 9.5 | Conservative policy envelope; not a measured minimum |

Krea and Qwen selecting compact MXFP4 weights did not prove that these envelopes
were necessary, nor that their order ranked actual consumption. The prior Qwen
sample of approximately 4.55 GiB was image-worker-private VRAM, including weights,
intermediates, workspaces and allocator cache, excluding Radiance. It could miss
brief spikes and did not qualify every resolution or edit workload. Thus
4.55 + 1.5 = 6.05 GiB was a provisional starting point, to be replaced or refined
by representative measurements rather than treated as a universal requirement.

The agreed formula separates three things: a measured no-LoRA workload baseline,
provisional 1.5 GiB headroom, and a profile-specific allowance equal to enabled
LoRA tensor sizes plus 0.5 GiB. An empty/disabled stack gets no LoRA allowance.
This avoids both reserving for adapters that are not used and counting adapters
twice in a supposedly no-LoRA baseline. Explicit overrides cover demonstrated
additional needs; estimates alone cannot establish the safety of merging or
patching copies.

Measurement showed that allocator policy itself changes residency. Bounded
allocation with offloading was chosen to preserve KV capacity, with a possible
latency cost; broad-budget measurements were retained for comparison. Resolution
tiers avoid reserving for the largest image when generating a smaller one. Old
workers are reaped before releasing their reservations because live profile
switches can otherwise retain old models, patches, LoRAs or allocator caches.

The final implementation-time summary table is retained here exactly at its
reported precision. These are bounded-policy no-LoRA samples and calculated
reservations, not minimum requirements or unrestricted-allocator measurements:

| Workload | Sampled no-LoRA peak | Calculated reservation |
| --- | ---: | ---: |
| Qwen Image 512² | 2.33 GiB | 3.83 GiB |
| Qwen Image 1536² | 4.06 GiB | 5.56 GiB |
| Qwen Edit | 3.11 GiB | 4.61 GiB |
| Moss 1536² | 6.93 GiB | 8.43 GiB |

Those rows have no enabled LoRAs; Krea profile reservations additionally include
their adapter allowances. Moss 1536² needed a larger 7.5 GiB allocator cap after
smaller caps failed. Scheduler interleave 8 passed the text-only workload but
missed the stream floor during image compute; interleave 16 passed the tested
overlap cases at the cost of roughly 51–56 seconds maximum TTFT. These tradeoffs,
and the missing Z-Image encoder, should remain visible when revisiting settings.

To revisit the policy, retain the model/workflow, allocator/offload configuration,
resolution, reference-input and adapter details with each new baseline. Measure
without optional or required LoRAs, then validate the calculated reservation with
the actual enabled stacks and normal generation steps. Test profile/tier growth,
down-switches, release and concurrent text before promoting changes. Check actual
input/output token counts, cache hits, per-stream decode, aggregate throughput and
TTFT separately. Revisit headroom or explicit overrides when a tested case fails;
do not relabel a configured limit as measured consumption or extrapolate a small
workload to all resolutions.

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
larger tiers fail admission instead of extrapolating a peak. Qwen Edit derives a
512-resolution latent from the reference and uses its independently measured edit
baseline; its reference input tests are recorded separately. Aspect ratios and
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
requests finish. Text capacity exhaustion returns 429 with Retry-After. Image
admission failure does not truncate active text. A failed image/profile operation
leaves the private engine stopped; unload/reload that model before retrying. No
automatic image generation retry is performed. Model unload releases the lease and
grows KV; failed growth is deferred safely. Startup alongside an image may still
limit the initial KV virtual carve, as described in the native memory contract.

Unlisted video/image workflows remain exclusive. Simultaneous multiple image
workers with a text model are not enabled by the routing matrix. Z-Image remains
unqualified because its configured `qwen_3_4b.safetensors` encoder is absent; its
explicit provisional override is not a measurement.

## Evidence

`results/image-budget-v2/` retains baseline workload receipts, allocator OOMs,
actual calculated reservation breakdowns and live profile transition samples.
Baseline measurements use four denoising steps to exercise repeated compute and
workspace allocation; later live qualification uses normal workflow steps.
No configured reservation or allocator cap is reported as measured consumption.

The 12-agent Swift test with `--prefill-interleave 8` and busy prefill chunks of
256 produced 512 committed output tokens per request, with no cache hits:

| Parent input tokens | Child input tokens each | Wall aggregate tok/s | Slowest decode tok/s |
| ---: | ---: | ---: | ---: |
| 29,991 | 7,950–8,431 | 107.6 | 31.0 |
| 36,592 | 8,912–8,913 | 96.3 | 32.9 |

These are measured workloads, not a universal 30 tok/s guarantee. Prefill latency,
output acceptance and image compute contention matter in addition to VRAM.

The largest selected no-LoRA baseline in each workflow's tested set is shown
below. Baseline columns are sampled private VRAM, rounded up to MiB. Reservation
columns are calculated policy amounts; public Krea Edit profiles also add their
required identity adapter even when named `base`.

| Workflow | Largest tested target/reference | No-LoRA sampled baseline MiB | Baseline + 1536 MiB reservation, before LoRAs |
| --- | --- | ---: | ---: |
| Krea generation | 1024×1024 | 2920 | 4456 |
| Krea Edit | 840×1256 target | 4374 | 5910 |
| Moss | 1536×1536 | 7099 | 8635 |
| Qwen Image | 1536×1536 | 4154 | 5690 |
| Qwen Edit | 512² / 1024² references, 512² derived output | 3186 | 4722 |

Smaller tiers reserve less. At 512 square, Krea's no-LoRA baseline is 2040 MiB
and its base reservation is 3576 MiB (3.49 GiB). Its default stack adds about
3451.38 MiB of source tensors plus 512 MiB, giving 7539 MiB (7.36 GiB) total.
Qwen Image's 512-square no-LoRA baseline is 2388 MiB; its reservation is
3924 MiB (3.83 GiB). These lower figures were validated with the bounded streaming
policy; they must not be generalized to an unconstrained allocator policy.

Moss 1536 square required the explicit 7680 MiB (7.5 GiB) allocator tier after
allocator OOMs at 5120 and 6656 MiB. Its selected total reservation is 8635 MiB
(8.43 GiB). No tested LoRA combination required an additional total-reservation
override beyond the formula. Other profile/resolution combinations, long diffusion
prompts, unusual aspect ratios, arbitrary references and semantic image-quality
parity are not qualified by these checks.

All 18 live image/profile cases passed, including normal workflow sampling steps. Recorded unloads restored full physical KV
backing and the 262144-token context ceiling. The Krea growth test observed about
9.7 seconds of draining while twelve existing text requests completed unchanged;
a new native request received HTTP 429 with Retry-After=1. A temporary named-profile
override of 9000 MiB was acquired, then removed and returned to normal policy.
Transition samples explicitly retain the old larger reservation until its worker
is reaped; their peaks are not attributed to the new smaller profile.

The first interleave-8 compute-overlap run fell to 25.3 tok/s, despite correct VRAM
admission. The final deployment uses `--prefill-interleave 16` and busy chunks of
256: the first twelve-agent/Qwen-Image overlap run completed uncached at a slowest
31.5 tok/s and 94.2 wall aggregate tok/s. Prefill latency increases in exchange
for decode progress: maximum TTFT was about 50.6 seconds in that mixture. The
interleave-8 text-only rows above remain evidence for that earlier setting.

A second final-setting overlap test used a 36,592-token parent and 8,912–8,913-token
children: all twelve completed uncached, slowest decode 31.9 tok/s, wall aggregate
85.5 tok/s, maximum TTFT 56.5 seconds. In each overlap test six output streams
actually overlapped the image's compute interval; this was not only a prefill
or idle-residency test. Qwen text passed twelve concurrent requests with the
final setting at 38.2 tok/s slowest decode and 96.6 wall aggregate tok/s.

The final live protocol check confirms that worker allocator peaks are available
on its private health endpoint and are stripped from public image responses.
Native/public context both changed to 208704 beside the 512-square Qwen lease,
then returned to 262144 after unload. `deployment.json` records verified healthy
MCP listeners on 4206/4209, shared mode, warm Swift, twelve request slots,
interleave 16, no image leases and full restored KV, together with binary/source
hashes. The full inference suite passes 90 tests. No additional total-reservation
overrides remain installed from validation.

## Original user refinement request (verbatim)

> We discussed the image VRAM reservations in a side conversation and refined the approach. Please incorporate this into the current dynamic KV/context implementation.
>
> The objective remains 12 concurrent text agents sharing available KV capacity dynamically, with image workloads taking only the VRAM they reasonably need.
>
> You had configured conservative image reservations: Krea/Krea Edit 6.5 GiB, Moss 7.5 GiB, and Qwen Image/Edit 9.5 GiB. We questioned whether these reflected the compact MXFP4 weights. Inspection confirmed that the Krea and Qwen workflows select MXFP4 models, but those reservation values are policy envelopes—not measured minimum requirements or a reliable ranking of actual consumption.
>
> The recorded Qwen Image test sampled approximately 4.55 GiB of image-worker private VRAM. That includes resident weights, intermediate tensors, workspaces, and allocator cache; it excludes Radiance’s memory. It is a sampled workload peak, so brief spikes may be missed, and it does not establish requirements for every resolution or editing workload.
>
> We agreed on this budgeting approach:
>
> Image reservation = measured no-LoRA workload peak + 1.5 GiB + LoRA allowance
>
> - Qwen has no LoRAs. Provisionally use 4.55 + 1.5 = 6.05 GiB, then validate.
> - For other workflows, measure a representative no-LoRA baseline and add 1.5 GiB.
> - For a profile with enabled LoRAs, add the summed estimated resident tensor sizes of every LoRA in the profile, plus another 0.5 GiB.
> - A profile without enabled LoRAs gets zero LoRA allowance.
> - Estimate tensor sizes at their actual loaded precision; use file sizes only as a documented fallback. Loading/merging/patching may create additional copies, so validate this estimate.
> - Keep units explicit—these calculations use GiB/MiB.
>
> Please implement model/workflow baseline and headroom settings, plus LoRA-profile reservation settings with an explicit override. Avoid double-counting LoRAs in baseline measurements.
>
> Acquire the full calculated reservation before loading or switching profiles. Adjust Radiance’s shared KV pool and context admission accordingly. Account for any retained old LoRA/model allocations, or evict them before releasing their reservation. Preserve active requests using the existing safe shrink/drain behavior.
>
> Measure missing baselines and test representative resolutions, editing inputs, LoRA combinations, profile switches, reservation release, and concurrent text generation. Treat the proposed buffers as provisional until validated; report any combination that needs a larger override.
>
> Please complete this within the current implementation task, test it, update the documentation, and bring it online. Do not present configured reservations as measured consumption.
