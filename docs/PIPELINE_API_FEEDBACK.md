# Pipeline API feedback audit

2026-11-10. This audit compares the supplied client feedback with the current
checkout and existing saved API receipts. No new GPU workloads, restarts, model
unloads, or live configuration changes were performed for this audit. Earlier
live receipts establish their recorded deployment, not current process identity.

| Item | Status and evidence | Remaining work |
| --- | --- | --- |
| 1. LLM concurrency beside an image model | Capacity waiting is implemented in native admission, router, and Python services. Saved public probes demonstrate parking under KV pressure and overlap when capacity is available. [Receipts](../results/api-references-waiting-20261110/live-image-edits.json). | Six to eight simultaneously running requests beside an image model remain unqualified. Waiting prevents ordinary capacity rejection; it does not create GPU capacity. Measure with the client's prompt and explicit output allowance. |
| 2. Multiple edit references | Implemented, ordered, with successful public Qwen two-reference requests. Repeated `image[]`, `image`, `images[]`, and `images` are accepted. | Client can use the [request contract](API_REFERENCES_AND_WAITING.md); Qwen supports up to 16 references. |
| 3. Seed reproducibility | Unresolved. Kreation passes the parsed seed through `Diffusion.sample` to KSampler. This establishes plumbing only. | Compare two warm requests and a separately authorized cold-load request with identical prompt, size, steps, LoRA profile, weights, conditioning, and runtime. Hash conditioning, initial noise, latent, and decoded pixels to locate divergence. Do not attribute it to weights without evidence. |
| 4. Draft + refine + LLM resident | Not enabled: `deploy/llama-swap/config.yaml` allows one image model beside an LLM; Kreation and Krea Edit are alternatives. | Measure combined residency and peak execution budgets before changing routing. Separate processes duplicate their shared base weights. A shared worker or CPU-resident inactive weights may reduce reload costs, but neither has been validated here. |
| 5. Parallel vision throughput and prefix reuse | Unresolved. The reported throughput gain is about 1.81x (8 × 12 / 53), not evidence of eight-way scaling. Image content participates in prefix identity (`core/mm/processor.cpp`); scheduler reuse also requires compatible cached state. | Run a completed warm priming request, then matching sequential and concurrent requests with identical message/image prefix and different suffixes. Record `cache_n`, TTFT, prefill, decode, per-stream and aggregate rate. Simultaneous cold requests alone do not establish reuse. |
| 6. Capacity discovery | Native 429 responses already carry configured `Retry-After`; Python 429 responses carry 5 seconds. `/server_info` exposes configured concurrency/in-flight state; native `/admin/memory` supplies budget state. | Public routing/auth access and header propagation need checking. These are snapshots, not a reliable free-slot reservation: admission depends on prompt + output + lookahead and draining. A client-facing capacity contract remains open. |
| 7. Qwen Edit output size | Explicit size is implemented. Saved public checks returned both 768×512 and 512×768 as requested. [Receipts](../results/edit-output-size-20261110/live-results.json). | Use a 32-pixel grid. Without explicit size, first-reference aspect determines a roughly 512²-pixel canvas. References use aspect-preserving black letterboxing. |
| 8. Z-Image | A saved failure identifies a missing text encoder, rather than a sampler failure. `results/image-budget-v2/baselines/pytorch-z-image/worker.log` ends in `FileNotFoundError` for `qwen_3_4b.safetensors`. Current adapter still requests it; current text-encoder inventory lacks it. | Restore a compatible Qwen3 encoder or implement and qualify a compatible remote encoder. Qwen3-VL is not a filename substitute. Full generation and coexistence remain untested. |
| 9. Model parameters | Source-derived reference below. | Limits are adapter acceptance limits; qualification at maximum resolution is separate. |
| 10. Kroma eviction | Confirmed routing policy: Kroma falls into the exclusive workflow set. | Keep it outside the default rotation until measured coexistence qualifies it. |

## Image parameter reference

This table covers the image workflows discussed above, from the Python adapters
in this checkout. It is not a model capability claim or a live performance result.
For ordinary sampled workflows, steps accept integers 1–100, `n` must be 1,
`response_format` must be `b64_json`, and seed accepts integers 0 through
2^53−1. Guidance, negative prompt, and denoise/strength are not client parameters;
unknown fields are rejected. Sampler settings below are fixed by the adapter.

| Model | Default size | Maximum requested pixels | Size grid | Default steps | CFG / denoise |
| --- | --- | --- | --- | --- | --- |
| `kreation` | 768×768 | 1,048,576 | 16 | 8 | 1 / 1 |
| `kreation-full` | 1024×1024 | 2,359,296 | 16 | 8 | 1 / 1 |
| `krea2-edit` | 840×1256 | 2,359,296 | 8 | 10 | 1 / 1 |
| `qwen-image` | 1024×1024 | 2,359,296 | 16 | 25 | 1 / 1 |
| `qwen-edit` | First-reference aspect, about 512² pixels | 2,359,296 | 32 | 25 | 1 / 1 |
| `firered-edit` | First-reference aspect, about 1024² pixels | 2,359,296 | 16 | 8 | 1 / 1 |
| `flux2` | 1024×1024 | 2,359,296 | 16 | 4 | Custom Flux sampler |
| `moss` | 1024×1024 | 2,359,296 | 16 | 30 | 3 / 1 |
| `z-image` | 1024×1024 | 2,359,296 | 16 | 8 | 1 / 1; currently missing encoder |
| `kroma` | 1024×1024 | 2,359,296 | 16 | 12 | 1 / 1 |
| `kroma-enhance` | Input dimensions; explicit size rejected | 2,359,296 input pixels | Input-derived | 12 | 1 / 0.25 |
| `esrgan-upscale` | Fixed 4× input dimensions | 1,048,576 input pixels | Input-derived | No steps accepted | No diffusion sampler |

Explicit sampled canvas dimensions must each be 64–1536 pixels and satisfy the
listed grid and pixel budget. Input-preserving enhancement/upscaling use their
own source-image checks. Multi-reference counts and total upload limits are in
the [edit API guide](API_REFERENCES_AND_WAITING.md).

A seed does not promise the same composition when resolution changes: the latent
shape and sampling computation change. For preserving a selected draft, test a
fixed draft through edit or upscale and compare identity/composition, time, and
quality. No faster or more faithful route has been established by this audit.
