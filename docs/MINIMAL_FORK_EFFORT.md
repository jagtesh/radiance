# A minimally divergent fork of upstream that keeps every radium feature: effort

2026-11-29. A read-only study, the companion of [UPSTREAM_PLUGIN_FEASIBILITY.md](UPSTREAM_PLUGIN_FEASIBILITY.md),
for one option: rebuild radium as a fork of current upstream Radiance that adopts upstream's
implementation wherever upstream has the same capability, carries radium's code only for what
upstream lacks, and **drops nothing but MXFP4 / M2XFP4**. Nothing was ported, built or run. Sizes
and time figures are estimates from reading; measurements of upstream's churn are from git.

## Verdict

Doable, and not small. Kept literally, "every feature" includes per-process crash isolation,
manager-owned VRAM blocks and RAM copies of parked layers, which is upstream's own rejected design
(one process a model, MULTIMODEL §3.1) carried on top of its engine.

| | one-time | ongoing |
|---|---|---|
| **Every feature kept** (this option) | about 6-10 engineer-months | about 3-8 engineer-days per upstream release |
| Adopt upstream's fleet (drops crash isolation, VRAM blocks, RAM copies) | about 4-7 months | about 2-5 days per release |
| Today's hard fork | none | none to sync; every upstream feature wanted is a hand port, and that grows |

Upstream released 1, 4 and 7 days apart (2.1.0 on 11-15, 2.2.0 on 11-19, 2.3.0 on 11-26), so 3-8
days a release is about 0.6 to 1.2 of an engineer, permanently. What is carried: about 20-25k lines
of C++ against upstream internals, the 14k-line Rust manager, and every production model but the
three ESRGAN upscalers re-converted.

## Where the features land

Carried as: **a** an out-of-tree plugin; **b** an out-of-tree process (the manager); **c** new files
in core with small hooks; **d** edits inside upstream's core files.

| Feature | Upstream has it? | Carried as | One-time | Ongoing |
|---|---|---|---|---|
| Manager front: keys file, route presets, LiteLLM, MCP, logs, supervision | partly (one key, aliases, load holds) | b | 1-2 weeks | low |
| Crash isolation: a process a model, rolling restart | no; rejected by design | b + d | (the three rows below) | high |
| Worker contract with the manager | no | c | 1-2 weeks | medium |
| Cross-process VRAM claims, park orders, pressure | in-process only (`VramBroker`) | d | several weeks | **high** |
| KV survives a park | no; listed as not done | d | days | low; upstreamable |
| Hot cache: KV across a restart | no; disk tier removed | c + d | 1-2 weeks | medium |
| RAM copies of parked layers | **yes** in effect: a background host fill after the park, then copy-back restores (measured 2026-11-29, `experiments/upstream-port`) | adopt upstream's | none | none |
| Manager-owned VRAM blocks (live in production) | no; against its design | d | several weeks | **high** |
| Image stack: remote encoder / VAE, staged resolution, variations, dual sampler | no | c | days to 2 weeks each | low |
| ESRGAN upscalers | no | a + c | 1-2 weeks | low to medium |
| Krea2 identity edit | mostly (its own edit path) | b + small d | days to 2 weeks | low to medium |
| Krea2 Lab (engine side) | no | b + c | weeks | medium |
| LoRA profiles and stacks | per-request LoRAs only | b (manager expands them) | days | low |
| Exact LoKr, tap-projector LoRA | truncated LoKr | c | 1-2 weeks | medium to high |
| `lora-fast` | no; its fp8 and FP4 rows are gone | rewrite or drop | weeks | medium |
| Loop guard, thinking wrap-up, strict tool grammar | no / partly | c | days to 2 weeks | medium to high |
| Turn-snapshot ring, n-gram before a tree drafter | partly | d | 1-2 weeks | high |
| Fair admission, critic lane | no | c + d | 1-2 weeks | medium to high |
| Layout cache | no | c + d | 1-2 weeks | high |
| GGUF kernels (q4_K, q5_K, q6_K, q8_0, iq4_xs served as stored) | imports every type; serves two as stored | a | 1-2 weeks | low to medium |
| Inkling 2 Mini with its DSpark drafter and tree | has Inkling with another drafter; refuses DSpark here | a, if it measures faster | several weeks | medium |
| GPTQ factor on the GPU, unresolved-op fix | no | c / d | days | low; upstreamable |
| MOSS-Image, Muse Glimmer, draft trees on Qwen, reasoning effort, checkpoint slots, text LoRA | **yes** | adopt upstream | re-convert | none |
| Forest sampling, FLUX.2 contract | not live in radium | drop | none | none |
| MXFP4 / M2XFP4 | removed | dropped | - | - |

## What dropping the FP4 formats drags with it

- **Upstream refuses block FP8 too**, not only FP4, and removed `attn-prefill-fp8` (+20% prefill on
  Swift at long context) with its interface field.
- **Every production model except the three upscalers is re-converted**: Swift, qwen-amd (AMD's own
  calibration cannot be reproduced; it becomes a plain Qwen3.8-27B), Glimmer, both Inkling entries
  (the merged LoRA redone on bf16), and the image generators krea2, kroma, kroma-031, qwen-image
  and moss, which are Quark MXFP4 or M2XFP4 today.
- **Eight-bit image models are about twice the four-bit weights.** That likely breaks today's
  co-residency of models on the card and the manager's pool sizing; every `mem-*` setting and image
  timing is re-tuned.
- Two fast LoRA paths go with the formats they were written for.

## Ongoing maintenance, measured

Upstream's changes since the split to the files the carried patches would touch (commits / lines
changed):

| File | commits | lines |
|---|---|---|
| `core/engine_bringup.cpp` | 23 | 2,628 |
| `core/engine.cpp` | 23 | 1,477 |
| `core/sched/scheduler.cpp` | 24 | 1,304 |
| `core/config.cpp` | 17 | 676 |
| `core/rad_core.h` | 22 | 313 |
| `core/server/oai.cpp` | 9 | 781 |
| `core/engine_lora.cpp` | 4 | 419 |
| `arch/common/*` (what architecture plugins include) | 54 | 10,353 |
| low-churn: `mem/prefix.cpp` 4, `mem/kvtier.cpp` 4, `device/paging.cpp` 3, `fleet/broker.h` 1, `gen/driver.cpp` 4 | | |

The plugin interface was bumped eight times in seventeen days (37 at the split, 45 now; radium is
at 40). Apart from 2.0.0's, the bumps are additive: a rebuild, not a source change, in almost every
release.

Per upstream release: conflicts 1-3 days, rebuilding plugins and fixing helper breaks 0.5-1,
tests 0.5, GPU re-qualification of about ten models 1-2, and every few releases a redesign when
upstream restructures the scheduler or loader. Syncing less often does not save work: deferred
conflicts compound.

**Recurring pain, in order**: the cross-process memory and VRAM-block patches; scheduler-side text
features; LoRA; the layout cache; architecture plugins built on `arch/common`. The image stack and
the GGUF kernels are cheap to carry, because upstream barely touches those files.

**What could be upstreamed, so it stops being carried**: KV surviving a park, the GPU factor, the
unresolved-op fix, the GGUF exact-code kernels, ESRGAN as a generator kind, the loop guard, the
wrap-up reminder, staged resolution. **Unlikely**: a process a model, cross-process arbitration,
VRAM blocks, RAM copies (all contrary to upstream's design), and the niche pieces (remote
auxiliaries, the Lab).

## Order of work, if this option is chosen

1. Re-convert Swift to an upstream format and serve it under the existing manager (one YAML a
   worker, upstream's admin routes, no hot cache yet).
2. Move the manager-side features: keys, presets, MCP, LiteLLM, LoRA profiles.
3. KV surviving a park, the hot cache, then the cross-process broker. Only then decide whether the
   VRAM blocks and RAM copies are needed, by measuring upstream's restore latency.
4. Images in IQ8R on the card; then the remote auxiliaries, staged resolution, ESRGAN, exact LoKr.
5. Text features: loop guard, wrap-up, admission, turn ring.
6. Kernel and architecture plugins: GGUF, then Inkling's DSpark path if it beats upstream's.

## Not determined

- Whether upstream's park returns VRAM to the driver so another process can claim it (the
  cross-process route depends on it), and its restore latency on this host.
- Whether upstream binds a text LoRA over an integer trunk, and re-attaches the drafters for Swift
  and Glimmer; whether the bf16 sources of kroma and the abliterated Swift exist.
- The VRAM sizes of IQ8R image containers.
- Upstream's Inkling speed against radium's 119.8 tok/s with DSpark and the tree.
- Whether upstream would accept any of the upstreamable items.
