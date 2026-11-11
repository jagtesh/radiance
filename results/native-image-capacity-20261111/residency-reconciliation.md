# Image residency evidence, 2026-11-11

These are different workloads and accounting scopes, not measurements of one
common model configuration. GB below is decimal; GiB is 1,073,741,824 bytes.

| Route and request | Weight residency and measurement | Observed peak |
| --- | --- | --- |
| Original Python Kroma 0.3.1, 512×512, 8 steps, no image reference | ComfyUI `--novram`; local loader and sampling, Mac text encoder; remote VAE excluded. Device-wide sampled usage includes a 59,912,192-byte baseline. | 1,508,229,120 bytes (1.508 GB) in the recorded warm run. [Receipt](../native-image-migration-20261110/prior-kroma-comparison/receipt.json) |
| Native Kroma 0.3.1, 512×512, 8 steps, no reference | Resident 7.02 GiB native weights; sampled device-wide usage; Mac encoder and VAE. | 8,699,310,080 bytes (8.699 GB). [Receipt](../native-image-migration-20261110/native-benchmarks/receipt.json) |
| Native Qwen Edit, 512×512, 25 steps, 1 reference | Resident 3.71 GiB weights, 1.00 GiB conditioning cache, 472.38 MiB arena; sampled device-wide use. | 6,061,285,376 bytes (6.061 GB). [Receipt](../native-image-migration-20261110/qwen-memory-investigation/receipt.json) |
| Native Qwen Edit, 1024×1024, 2 references | Latest staged profile: resident 3.71 GiB weights, 6.00 GiB backed conditioning KV, 1.36 GiB arena. Process DRM residency includes its private and shared allocations; the latter is not established cross-process reuse. | 11,523.5 MiB process resident (approximately 12.08 GB); the device-wide sample includes other clients. [Receipt](gpu/receipt.json), [server log](gpu/server.log) |
| Native Krea Edit, 512×512, 10 steps, identity adapter only | Resident 7.02 GiB base weights; the 4.23 GiB arena includes a 2.60 GiB identity adapter slot. Optional realism/style stack excluded. Sampled device-wide usage. | 12,466,581,504 bytes (12.467 GB). [Receipt](../native-image-migration-20261110/native-benchmarks/receipt.json), [server log](../native-image-migration-20261110/native-benchmarks/krea2-edit-live-fixed.log) |
| Python Kreation base, 1024×1024, 4 steps, no LoRA | ComfyUI worker log explicitly reports partial loading and asynchronous weight offload; private VRAM sampling excludes shared allocations. Not an all-weights-resident native measurement. | 3,060,936,704 bytes sampled **private** peak (3.061 GB); total device residency not established by this figure. [Receipt](../image-budget-v2/bounded-baselines/pytorch-krea2/results.json), [worker log](../image-budget-v2/bounded-baselines/pytorch-krea2/worker.log) |

The Swift receipt identifies the actual Swift model and reports 15.70 GiB in
its GPU weights pool, with its existing 2.37 GiB token embedding placement in
host memory. This is a prior profile, not a current live measurement. [Launch](../swift-decode-default/validation/gpu-smoke/launch.json), [server log](../swift-decode-default/validation/gpu-smoke/server.log)

No comparable native Krea base-without-LoRA total, 1024 Krea with the complete
realism stack, or three-model co-residency peak has been established. The 6 GiB
Qwen cache is the tested profile's actual backing, not a proven minimum for all
1024×1024 two-reference inputs. Do not add these separate peaks as if they were
simultaneous measurements.

The newly staged Krea full-inventory design requests a rank-320 adapter pool
of about 3.24 GiB plus about 1.455 GiB of full-LoKr factor storage, including
when a request chooses the base variant. Those are planned persistent
allocations, not a measured no-adapter native peak; their final 1024-pixel
device residency and execution peak remain pending validation.
