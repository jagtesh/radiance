# Workflow/profile GPU budget validation

See [the operational guide](../../docs/IMAGE_VRAM_BUDGETS.md) for formulas, units,
configuration, limits and interpretation. Reservations and allocator caps are
policy amounts; sampled private VRAM and allocator high-water marks are measurements.

- `baselines/`: isolated no-LoRA workloads with a broad 15.5 GiB allocator cap.
  LoRA catalogs and required adapters are explicitly cleared in measurement profiles.
- `bounded-baselines/`: no-LoRA baseline measurements with a 5 GiB allocator cap
  for Krea/Krea Edit/Moss, and 5.5 GiB for Qwen generation/editing. Each receipt
  records the actual cap, private sample intervals and PyTorch high-water marks.
- `moss-1536-larger-cap/`: 6.5 GiB allocator OOM at 1536 square, after the 5 GiB
  failure in bounded-baselines. Neither failed peak is promoted as a baseline.
- `moss-1536-cap-7p5/`: an initial harness attempt was rejected by the pre-existing
  smaller measured pixel tier; this is an admission rejection, not an allocator OOM.
- `moss-1536-cap-7p5-qualified/`: corrected measurement override; 7.5 GiB cap passes.
  The measured private peak is 7099 MiB rounded up; reservation is 8635 MiB.
- `calculated-reservations.json`: arithmetic/estimated tensor breakdown by workflow,
  named profile and resolution tier. These are NOT measured consumption figures.
- `live-profiles/`: five Krea requests through the router, including base,
  darkbrush, default and skye, then back to base. All pass. The harness expected
  JSON from a successful plain-text unload and stopped; its note records that.
- `live-edits-and-resolutions/`: remaining thirteen live cases, including normal workflow sampling steps, all passing,
  including Krea Edit profiles, Moss through 1536 square, Qwen Image through 1536
  square and Qwen Edit with square/wide reference inputs. Release receipts confirm
  full physical KV and 262144-token context restoration.
- `live-profile-summary.json`: samples grouped by selected lease/profile/tier to
  separate old-worker transition peaks from selected-profile residency. No sampled
  reservation overruns were observed. Samples may still miss short spikes.
- `twelve-agents-interleave8.json`: two uncached, independent twelve-agent text
  workloads pass the stream floor with long parent/child inputs.
- `image-compute/`: interleave 8 allowed all twelve requests but the slowest stream
  fell to 25.3 tok/s during image compute; this FAILS the 30 tok/s target.
- `profile-growth/`: requests a larger Krea stack with twelve text requests active.
  Draining is observed; new native text receives 429/Retry-After=1; all original
  requests finish 512 tokens with zero cache hits. A temporary 9000 MiB explicit
  profile override is acquired and removed, then base/unload restores capacity.
- `image-compute-interleave16/`: final scheduler candidate, twelve agents plus
  Qwen Image generation: all complete uncached, slowest stream 31.5 tok/s.
- `python-tests.log`: full inference regression suite, including ownership/drain
  rollback, resolution tiers, required adapter accounting, precision, overrides,
  stale leases and worker protocol tests.
- `text-mode-render.json`: current renderer produces only Swift/Qwen, twelve text
  requests each. Earlier live text-only/image-rejection evidence remains under
  `../runtime-budget/`.

The raw `sampled_private_peak_bytes` in live case rows covers the full transition
and may include the previous worker before it is reaped. It is not isolated new
profile consumption. Compare it with the maximum reservation held during the
request, or use the selected-lease summary for profile/tier samples.

Z-Image is unqualified: its configured `qwen_3_4b.safetensors` encoder is absent.
Its 6656 MiB explicit provisional override is not a measured peak. No model files
were downloaded, substituted or deleted. High-resolution/LoRA combinations absent
from the case list and semantic image-quality parity are not qualified.

Final receipts:

- `image-compute-interleave16-heavy/`: repeat with a 36592-token parent and
  8912–8913-token children; all twelve complete uncached, slowest decode 31.9 tok/s.
- `qwen-twelve-interleave16.json`: Qwen text, twelve requests; all complete uncached,
  slowest decode 38.2 tok/s.
- Each final compute-overlap run has six output streams overlapping actual image
  compute, rather than just overlapping idle image residency or input processing.
- `final-protocol-and-context.json`: real GPU allocator high-water telemetry stays
  on private health; public response excludes it. Native/public context both 208704
  under the 3924 MiB Qwen lease, then native context restores to 262144 on unload.
- `deployment.json`: final healthy services, exact live arguments, full restored
  native/public context, no image leases, policy/source/binary hashes.
- `policy.json`: final policy snapshot in MiB. The temporary 9000 MiB override was
  removed. Buffers remain provisional, despite passing the tested workloads.
