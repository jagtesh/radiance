# Configuration: radium against upstream Radiance 2.3.0

2026-11-29. A read-only inventory for the plan to remove inconsequential differences from upstream:
option names and meanings first, the file format last. The full per-option table (276 rows: name,
class, argument forms, both defaults, both help texts) is `experiments/config-convergence/options.tsv`,
made by `extract.py` beside it from both trees' `core/config.cpp`.

## The option sets

| | options |
|---|---|
| radium | 225 |
| upstream 2.3.0 | 180 |
| at the split | 135 |
| in both | 130, all already present at the split |
| radium only | 95 (94 added since, plus `attn-prefill-fp8`, which upstream removed) |
| upstream only | 50 (46 added in 2.x, 4 radium removed or renamed) |

Of the 130 shared options, **124 have the same meaning and the same default**: the parsers set the
same `Config` fields from the same initialisers. Upstream has renamed nothing since the split.
Upstream's engine no longer takes a command line at all (`--config FILE`, `--check`, `--help`); its
option table survives as the list of YAML keys.

## Shared options that differ (6)

| option | radium | upstream |
|---|---|---|
| `kv-cache-dtype` | `bf16`, `fp8`, `fp8_v4`, `k6_v4`; production Swift runs `fp8` | `bf16`, `i8`, `fp8` only where a plugin allows it; the packed caches are refused |
| `host-pool-mib` | the value as given | a total, divided by `tp` |
| `prefill-span` | as at the split | also serialises side-by-side lone prefills |
| `reasoning-effort`, `reasoning-effort-map` | `none` / `minimal` always turn thinking off | passed through when the template has a level by that name |
| `mm-max-patches` | auto 16384 with a vision tower | also 0 in a build without a media decoder |
| `--config` | the INI `radiance.conf`, merged ahead of the command line | the fleet YAML, the process's only setting |

## Renames radium made that upstream did not

| radium | upstream | |
|---|---|---|
| `vram-reserve-mib` | `gpu-headroom-mib` (alias `gpu-headroom`) | pure: the same `Config` field, the same default 96 |
| `mem-host-reserve-mib` | `host-headroom-mib` | the same concept and default 4096; radium enforces it continuously, upstream at startup pinning |
| `log-level` | YAML `server.log` | file level upstream |
| `mem-spill-dir`, `mem-kv-save-dir` | YAML `memory.disk-tier` | by concept |
| `mem-weights-ram` | YAML `park.ram` | by concept; different values |
| `mem-claim-timeout` | YAML `scheduler.load-timeout` | by concept |

## Radium-only options (95)

Memory executor, manager link and hot cache 55 (the 53 `mem-*`, `manager-link`,
`vram-reserve-mib`); image generation 9; LoRA 6; speculative decoding 6; sampling and reasoning 5
(`loop-guard`, the `thinking-wrapup*` three, `tool-strict-level`); admission 4; configuration and
diagnostics 4; layout cache 2; model identity 2; `checkpoint-turn-ring`; `attn-prefill-fp8`.

## Upstream-only options (50)

Speculative decoding 29 (`draft-depth*`, `draft-hybrid*`, `draft-suffix*`, `draft-verify`,
`draft-probe*`, ...): engine features, a code port and not only names. Prefill scheduling 7, four
of them plain (`mixed-step-target-ms`, `long-prefill-token-threshold`, `prefill-room-gate`,
`prefill-tail-snapshot`). Diagnostics 7 (`diagnose*`). Memory 4, of which two are the renames above
and two conflict with radium's design (`gpu-memory-mib`, `prefix-cache-mib`).
`control-vector-variant`, `expert-split`, `weight-sidecar`.

## Manager against fleet

| radium | upstream | difference |
|---|---|---|
| `[manager] listen` | `server.host`, `server.port` | one key against two |
| `api-keys-file`, several keys | `server.api-key` / `api-key-env`, one key | |
| `max-body-mib` 64 | `server.max-body-mib` 512 | default |
| `hold-timeout-s` 300 | `scheduler.load-timeout` 120 s | default; cold image loads pass 120 s |
| `worker-stop-timeout-s` 45 | `scheduler.drain-timeout` 30 s | |
| no idle unload | `models.X.ttl` | none in radium |
| the `mem-*` arbitration thresholds (victim score) | `priority`, a card ledger | a different model |
| `mem-vram-reserve-mib` 256 | `memory.gpu-headroom-mib` 96 | default |
| `hot-cache-pool-*` | `memory.host-mib` | a pre-faulted pool against one budget |
| `routes.toml` IDs that set nothing | `models.X.aliases` | routes also set request fields |
| `[manager:NAME]` listing, capabilities, limits; `mcp*`; the keys file | none | |

## The file format

Both engines end in the same place: the file's keys become `--key value` tokens fed to the one
option parser, with each token's source remembered. Radium reads an INI (`load_config_file` in
`core/config.cpp`: `[global]`, then the `use =` sections, then `[model:NAME]`); upstream reads YAML
with a vendored rapidyaml (`core/fleet/config.cpp`: `defaults` under each model's keys). So radium
could take upstream's reader as a second front end. What stands in the way:

- each side refuses the other's unknown keys (95 one way, 50 the other);
- radium's `[global]` mixes server keys with model keys, which upstream forbids under `defaults:`;
- the manager (Rust) parses the same file itself and would need a YAML reader;
- `lora.conf`, `routes.toml`, `[manager]` and `[manager:NAME]` have no upstream counterpart.
  Upstream's reader ignores top-level keys that start with `x-`, so radium-only data could live
  under `x-radium-*`.

## Order

1. **Two renames with the old names kept as aliases**: `gpu-headroom-mib` (aliases
   `vram-reserve-mib`, `gpu-headroom`) and `host-headroom-mib` (alias `mem-host-reserve-mib`).
   Touches the engine parser (an alias table outside the option table, the two entries leave the
   removed list), the defaults file, the manager where it reads the resolved row, the tests, the
   docs. A reload restarts every worker once, because the fingerprint's row names change. The
   manager protocol's flag name stays (the alias is accepted) until a protocol bump.
2. **Defaults that differ**, each a behaviour change: admission (radium waits, upstream answers 429),
   the VRAM reserve (256 against 96), the hold timeout, and radium-only options whose default is
   not "off" (`loop-guard`, `tool-strict-level`, `lora-fast`, `resize-fma`).
3. **Meanings that need a decision**: `kv-cache-dtype` (production runs radium's fp8),
   `attn-prefill-fp8`, `host-pool-mib`, the served name against a map key.
4. **YAML**, last: vendor the parser, port the reader, map `[global]` to `server` / `memory` /
   `defaults`, give the manager a YAML reader, and update AGENTS.md, which names `radiance.conf` as
   the only configuration file.
