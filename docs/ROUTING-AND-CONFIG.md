# Routing and configuration

llama-swap owns model IDs, proxying, backend processes and allowed residency
combinations. Radiance owns text admission, batching and its in-process KV cache.
llama-swap starts the `radiance` engine directly for every model; there is no
Python launcher or media service in between. The MCP
adapter calls router APIs and owns no GPU model. Backend unload/restart discards
that process's cache; rendering configuration alone does not activate it.

## Configuration sources

| Setting | Source |
| --- | --- |
| Router catalog, aliases and residency matrix | `deploy/llama-swap/config.yaml` |
| Active installed router configuration | `runtime/llama-swap/active.yaml`; verify the systemd unit before assuming this is live |
| Model ID to launch profile | `deploy/llama-swap/model-profiles.json` |
| Launch command generation | `scripts/radiance_profiles.py` (`sync` rewrites `config.yaml`; `scripts/inference-mode.py` renders `active.yaml`) |
| GPU budgets and text concurrency | `deploy/llama-swap/gpu-policy.json` |
| Backend settings | `deploy/llama-swap/profiles/*.json` |
| Krea named/ordered LoRA stacks | `deploy/llama-swap/lora-profiles/krea2.json` |
| MCP endpoint configuration | `deploy/mcp/` |
| Mac auxiliary migration | [Mac application](../deploy/macpro/README.md) |

Use [the router runbook](../deploy/llama-swap/README.md) for installation, API and
rollback commands. Context, concurrency, headroom, decode choice and queue policy
belong in profiles/configuration. Profiles are resolved into each model's `cmd`
when the configuration is generated, so an edited profile takes effect only after
`config.yaml`/`active.yaml` is rendered again and the router reloads; staged files
are not proof of the running binary or settings. Mode `--apply` operations restart
services: use only with explicit restart authorization.

## Residency and admission

The configured shared matrix permits either Swift or AMD Qwen with one of
`qwen-image`, `qwen-edit`, `moss`, or `z-image`.
Image-only mode allows compatible alternatives/multiple light workers. Qwen
generation/edit are alternatives. Heavy/orphan workflows, including Kroma and
the Krea workers (`krea2`, `krea2-skye`, `krea2-edit`), remain exclusive: loading
one evicts everything else, the LLM included. `krea2` and `krea2-skye` joined them
on 2026-11-13 so their LoRA slot can stay at rank 320, where the default stack
fits exactly; Krea Edit was moved there on 2026-11-13 because its 16384 MiB
reservation left the LLM less cache than its minimum, so the worker refused to
start beside it. Inspect the actual YAML when changing policy.
Permission in the matrix does not guarantee memory fits or that a workflow works.

Text uses shared dynamic KV capacity, not a fixed slice per request. Admission
includes rendered prompt, allowed output, cache rounding and lookahead. Transient
capacity waits by default. [Waiting and image API contract](API_REFERENCES_AND_WAITING.md),
[dynamic memory](DYNAMIC_GPU_BUDGET.md) and [image envelopes](IMAGE_VRAM_BUDGETS.md)
describe the current behavior. Six to eight concurrent text executions beside an
image and two-image-plus-text residency remain unqualified.

Python `worker.minimum_available_ram_gib` refuses before tensor-worker creation
when Linux MemAvailable/cgroup-v2 headroom is too small. Omitted/zero disables it.
It is a snapshot, not a RAM reservation or GPU budget. HTTP 503
`insufficient_memory` includes actionable availability information; health may
remain 200 with `ready: false`. A killed worker alone does not prove OOM: inspect
journals, cgroup `memory.events`, swap and request history.

Krea LoRA profiles use `worker.lora_profiles_file` and
`worker.default_lora_profile`; ordering and strength come from the shared registry.
Clients select named `lora_profile` values, not arbitrary checkpoint paths. Required
identity adapters still count toward reservation when a profile is called `base`.
Qwen and Kroma have no Krea LoRA registry and reject that parameter.

## Read-only inspection

```sh
systemctl status llama-swap.service --no-pager
systemctl cat llama-swap.service qwen-mac-encoder-tunnel.service
podman ps -a --format '{{.Names}}\t{{.Status}}'
runtime/llama-swap/llama-swap -config deploy/llama-swap/config.yaml -validate
```

Authenticated `GET /running`, `/v1/models` and `/api/performance` can inspect
catalog/state. Probe `/upstream/<model>/server_info` only when that model is
already resident: an upstream request can otherwise load it and change residency.
Native `/admin/memory` is a direct-loopback control, not a public free-slot promise.

Keep API credentials out of output and command arguments. Do not restart, unload,
or discard KV as part of routine inspection. Historical deployment facts and
superseded configurations are in [TASKS.md](../TASKS.md); paused Glimmer/LTX and
native Qwen migration gates are in [open work](OPEN_WORK.md).
