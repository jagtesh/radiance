# Shared ComfyUI benchmark harness

`bench-comfy.py` makes no service changes and defaults to inspection without inference:

```
python3 experiments/deepinfer/bench-comfy.py --out experiments/deepinfer/results/comfy-inspection
```

Inspection found the current saved Qwen clean template uses the existing
`TextEncodeQwenImage21Remote` helper encoder but **local** `VAELoader` and
`VAEDecodeTiled`. The installed remote encoder extension implements remote encoding/image
preparation only; no remote VAE nodes appeared in ComfyUI `/object_info`. This differs from
the intended helper-offloaded VAE configuration. Do not present active diffusion results from
this graph as measurements of a fully helper-offloaded setup. The harness refuses execution
with a local VAE unless explicitly overridden.

Once the actual remote-VAE API graph is available, preserve that graph and run:

```
python3 experiments/deepinfer/bench-comfy.py --api-graph /path/to/verified-remote-vae-api.json --run --repeats 3 --out experiments/deepinfer/results/comfy-alone
python3 experiments/deepinfer/bench-comfy.py --api-graph /path/to/verified-remote-vae-api.json --run --repeats 3 --with-llm --llm-base http://127.0.0.1:8080 --out experiments/deepinfer/results/comfy-shared
```

If deliberately benchmarking the actual saved **local-VAE** configuration instead, replace
`--api-graph ...` with `--allow-template-local-vae`. That is a different operating profile and
must be labeled accordingly. No active diffusion benchmarks have been run by this agent.

The translator preserves the saved model, remote encoder, latent geometry, sampler and tiled-VAE
parameters; it replaces prompts with neutral text and assigns deterministic per-repeat seeds.
The template uses PNG/8-bit/sRGB saving; equivalent native `SaveImage` avoids frontend-only
dynamic-combo serialization. A unique neutral scene-reference suffix forces remote encoding
to run on each repeat, preventing conditioning-cache hits from hiding helper work. Raw original
prompts, remote endpoints and full graphs are not saved. The output prefix is restricted to
`deepinfer-benchmark/`.

Each run saves queue delay, total execution and client end-to-end time, status, node classes,
seed and graph hash. Execution time includes model loading, remote encoding, sampling, VAE and
image saving. It is **not** a pure denoising measurement. Server history timestamps determine
execution time; polling adds up to 250 ms to end-to-end time. The first (cold) run is saved
individually: compare subsequent warm runs separately. Three repeats are exploratory and cannot
establish a reliable p95.

`--with-llm` uses the same request/tokenization code as `bench.py` and issues repeated sequential
requests while diffusion runs. The last request may complete after diffusion; this is stated in
the LLM summary. Per-image client intervals are intersected with LLM client-request intervals,
and the summary records overlap counts, seconds and fraction. These establish simultaneous
outstanding requests, not a GPU kernel-level overlap trace. Failed diffusion, failed LLM requests,
empty LLM load or zero overlap makes the process fail after saving its summary.
It does not reset caches or alter services. Existing ComfyUI queue work causes
refusal, and timeout never interrupts another user's queue. A timed-out benchmark prompt may
remain running; its identifier is saved for explicit follow-up.

`shared_suite.py` runs the three profiles sequentially and restores the original services in LLM
then ComfyUI order. It requests model/cache unloading before each profile and polls PyTorch
reserved GPU memory (`torch_vram_total`) down to at most 64 MiB, saving before/after snapshots.
This verifies the asynchronous `/free` operation has released model/cache allocation before
starting the next profile. It refuses to treat an unsuccessful preexisting summary as complete.
