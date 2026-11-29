# Part 2 (draft): We went to port a feature and found it already there

*Working draft, written as the experiment runs. Numbers are from `experiments/upstream-port`.*

## Where part 1 left off

Part 1 compared radium, our fork, with upstream Radiance and leaned toward moving back onto
upstream. It left two things unmeasured, and one of them carried most of the argument for keeping
our own memory management: model swap speed. Radium keeps copies of a parked model's weights in
RAM and copies them back at about 40 GiB/s. Upstream's design document says, in bold, that weights
"come back from the container, never from a copy". A file read on this machine runs at 3 to 4.5
GiB/s. On paper that is a tenfold difference every time a model is swapped back in.

So the plan for part 2 was a trial port. Take upstream 2.3.0 as it is, one process holding every
model, and add the one thing we were sure it lacked.

## The port took one line

Upstream's paging layer already knows how to keep a host copy of anything a park takes off the
card. It deliberately excludes one allocation: a model's weights pool is marked as "refilled by its
owner", so a park drops it and a restore has the engine read the container again.

The mark is one line in `Engine::seal_base_weights`. We put an option in front of it,
`park-weights: ram`, and built it. It worked the first time: the first park copied 4.75 GiB to
host memory in 0.74 s, and the restore copied it back in 0.22 s.

## Then we measured upstream without the patch

| Qwen3.5-4B int8: 6.88 GiB on the card, 4.61 GiB of it weights | first park | restore straight after | later parks | later restores |
|---|---|---|---|---|
| upstream 2.3.0 as shipped | 0.02 s | 2.11 s | 0.04 s | 0.18 s |
| with `park-weights: ram` | 0.74 s | 0.22 s | 0.05 s | 0.17-0.26 s |

The right-hand columns are the same. Stock upstream restores 6.88 GiB in 0.18 s, which is about
40 GiB/s, which is our number.

The design document is accurate and we misread what it implied. A park does drop the weights. But
a few lines further down the same document describes a **host fill**: after the park, in the
background, the fleet reads the parked weights from the container into pinned host memory, already
laid out for the kernels, at the addresses they will be needed. Here that took 2.7 s. From then on
the copies are kept from one park to the next, and a restore is a copy-back. The amount of RAM it
may use is the user's to set (`memory.host-mib`).

Upstream's version is arguably the better design. Our patch pays 0.7 s at the first park, while a
request may be waiting for the card. Upstream's park is instant and the copying happens when
nobody is waiting.

The only case the patch wins is a model that is wanted again within a few seconds of its first
park, before the fill has finished: 0.22 s against 2.11 s. There is a wrinkle in that case worth
knowing about. A restore that took longer than the model's own load (2.1 s against 1.6 s) makes
the fleet decide a park is not worth it, and at the next park it unloads the model instead.

## What this does to part 1

- Part 1 listed "fast model swaps from RAM copies of weights" as something radium has and upstream
  does not. That is wrong. Upstream has it.
- Part 1 listed swap latency as the first thing to measure before deciding. It is measured, and it
  does not argue for keeping radium's memory management.
- The cost table for "a fork on upstream's architecture" gets shorter by its largest memory item.

## What is still missing upstream

Conversations. When upstream parks a model it resets that model's prefix cache, so the next turn
of every conversation it was holding starts from an empty cache and prefills the whole history
again. Radium keeps them through a park and through a restart. That is the next thing to port, and
unlike the weights it is not already there: the code says so (`sched_.reset_prefix_cache()` in
`Engine::park`), and so does upstream's own list of what is not done.

*Next: keep the prefix cache through a park, and measure what a returning conversation costs with
and without it.*
