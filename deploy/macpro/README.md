# Qwen auxiliary HTTP application (staged)

`qwen_aux_http.py` is a single Mac-only application serving the existing MLX Q4
text/vision encoder and MPS FP16 Qwen Image 2.1 VAE. Both model objects are created
once at startup. `/encode` and `/images` preserve the existing encoder tensor
protocol; `/vae` accepts `encode` and `decode` with an expected VAE SHA256.
`/health` reports both backend identities.

Handlers use async I/O and dispatch inference off the event loop. There is no
application semaphore or explicit concurrency cap on the Mac. Each call owns its
inputs, outputs, wrapper and tokenizer context. Weights are shared. Disconnected
work remains accounted for until its task settles. Grad mode is established in
each inference thread. Shared Comfy model-manager state still needs qualification
under concurrent VAE requests; copying a wrapper alone does not prove isolation.

Install `requirements-http.txt` in the existing Mac MLX environment before running:

```sh
/Volumes/Dev/code/jagtesh/comfyui-mlx/.venv-qwen/bin/python qwen_aux_http.py --port 8203
```

The application binds to loopback. Forward local port 8203 to Mac loopback 8203
with the existing SSH tunnel infrastructure. SSH carries HTTP only; no per-request
SSH command or Python subprocess is launched by Radiance. `qwen-adapters.json`
records the intended native adapter settings and the current VAE fingerprint.
The current native factories accept typed settings; CLI/file wiring is pending.

The existing port-8199 encoder already keeps its MLX model warm. It has not been
replaced or stopped by these changes. The new combined application has not yet
been installed or started on the Mac, and the production router is unchanged.

## Remaining migration work

- Qualify shared MLX/MPS runtime state and memory with concurrent real requests.
- Make VAE model-manager and any module caches request-safe without reloading weights.
- Wire adapter configuration, native preparation, external conditioning/latents,
  and remote decode into the generator driver and Qwen architecture.
- Establish deployed Quark checkpoint compatibility with the native DiT route.
- Validate full generation/edit API parity through llama-swap, including all
  ordered references, schedules, seeds, LoRAs, cancellation and memory admission.

Host wire/handler checks do not establish any of those GPU or end-to-end results.
