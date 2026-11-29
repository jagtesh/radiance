# Trial port: radium's memory features on upstream's single process

Started 2026-11-29. Branch `radium-on-upstream` (worktree `.claude/worktrees/upstream`), off
upstream Radiance 2.3.0. The question: how much of radium's memory behaviour does upstream's
one-process fleet lack, and what does adding it take? Written up as part 2 of the blog (`blog/part-2`).

## 1. RAM copies of parked weights: upstream already has them

The premise going in (from reading upstream's design document) was that upstream never keeps a
copy of a parked model's weights and re-reads the container at every restore. Measured, that is
true only for the first seconds after a model's first park.

`swap_bench.sh`: one model in the fleet, parked by the admin route and restored by a 1-token
request, five rounds. Qwen3.5-4B int8 (`q35-4b-w8a8.rad`), 6.88 GiB on the card of which 4.61 GiB
are weights; one R9700; `memory.host-mib: 24000`.

| | first park | restore straight after it | later parks | later restores |
|---|---|---|---|---|
| upstream 2.3.0 as shipped | 0.02 s, weights dropped | 2.11 s, read from the container | 0.04 s | 0.18 s |
| `--park-weights ram` (this branch, one line) | 0.74 s, 4.75 GiB copied to host memory | 0.22 s | 0.05 s | 0.17-0.26 s |

What upstream does: a park drops the weights (its container is their copy), and then a background
**host fill** reads them from the container into pinned host memory, laid out, at the chunks' own
addresses (4.61 GiB in 2.7 s here). From then on the copies are kept across parks ("4.61 GiB
against earlier copies") and a restore is a copy-back: 6.88 GiB in 0.17 s, about 40 GiB/s, the
rate radium's RAM layer copies were measured at. The budget is the user's: `memory.host-mib`.

One more thing the stock run shows: a model restored before its host fill finished took 2.1 s to
come back, longer than its 1.6 s load, so the fleet's rule unloads it at the next park instead of
parking it. On a small model a park is not worth keeping until the copies exist.

So the patch is one condition in `Engine::seal_base_weights` and an option, and its value is
narrow: it moves the cost from "a slow restore if the model is wanted again within a few seconds
of its first park" to "a slower first park". It is kept on the branch; it is not the feature we
thought was missing.

## 2. Conversations surviving a park: not started

This is what upstream does lack. `Engine::park` resets the prefix cache
(`core/engine.cpp`, `sched_.reset_prefix_cache()`), so a parked model's next turn prefills its
whole conversation again. The pieces to keep them appear to exist: the KV tier writes idle entries
to a host tier, and an eviction from VRAM does not forget an entry the tier holds
(`core/sched/scheduler.cpp`, `core/mem/kvtier.h`). The port would write resident entries back
before the park and evict rather than reset. Not written or measured yet.

## Files

- `swap_bench.sh`: the park / restore timing; `WAIT_S` sets the pause between a park and the
  restore, which decides whether upstream's background fill has finished.
- `results/swap-*.json`, `results/swap-*.server.log`.
