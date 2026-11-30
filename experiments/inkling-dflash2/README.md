# Inkling 2 Mini: upstream's DFlash2 drafter against radium's DSpark tree, one R9700

2026-11-29. E0 and E1 of `docs/INKLING_STACKING.md`. Eight fixed prompts, 256 tokens each
(`experiments/inkling-kernels/measure_steps.py`), temperature 1 at seeds 1-3 and greedy at seed 1,
one stream, production workers stopped, one warm-up pass before each measurement.

- radium: production build and served config (`inkling-2-mini`, M2XFP4 experts, DSpark drafter on
  int4), hand-started (`ink-rad.sh`).
- upstream Radiance 2.3.0: its build in `.claude/worktrees/upstream`, its published container
  `StillDeadcode/inkling-2-mini-iq4r-v4` (IQ4R-V4 experts, DFlash2 drafter), one card (`ink-up.sh`).

| engine, drafter | temperature 1: tokens a step | ms a step | tok/s | greedy: tokens a step | ms a step | tok/s |
|---|---|---|---|---|---|---|
| radium, DSpark tree of 7 with floor (production) | 2.044 | 16.19 | 126.2 | 3.419 | 17.72 | 192.9 |
| radium, DSpark chain of 7 | 1.930 | 21.06 | 91.7 | 3.261 | 21.08 | 154.7 |
| radium, no drafter | 1.004 | 10.63 | 94.4 | 1.004 | 10.50 | 95.7 |
| upstream, DFlash2 chain of 7 | 2.517 | 19.82 | 127.0 | 3.923 | 19.71 | 199.1 |
| upstream, DFlash2, `draft-window: adaptive` | 2.177 | 15.47 | 140.8 | 3.287 | 16.60 | 198.0 |
| upstream, no drafter | 1.004 | 10.34 | 97.1 | 1.004 | 10.24 | 98.0 |

## Reading

- **The drafter is better.** Chain against chain, DFlash2 accepts 1.30 times DSpark's tokens a
  step at temperature 1 (2.517 against 1.930) and 1.20 times greedy. That passes the study's
  go threshold of 1.25.
- **Upstream's best one-card figure is 140.8 tok/s at temperature 1, 11.6% over radium's
  production 126.2.** Greedy the two are within 3%.
- **The trunks cost the same.** Without a drafter: 10.34 against 10.63 ms a step (different expert
  formats, upstream 3% ahead).
- **Radium's tree is worth 38% on its own drafter** (91.7 to 126.2 tok/s), mostly by making the
  step cheaper (21.06 to 16.19 ms) and a little by tokens a step (+6%). Upstream cannot run a tree
  on this drafter.
- **Not measured, estimated:** DFlash2 under radium's tree. If the tree does for DFlash2 what it
  does for DSpark (step near 16 ms, tokens a step +6% over the chain), temperature 1 lands near
  165 tok/s, about 30% over production. The tree's gain may not carry over one for one: DFlash2
  proposes through a candidate selector over the target's head, not through DSpark's recurrent
  head, so the tree's branching would need its own scoring.

## What the port needs

- The drafter is separate from the trunk's weight format: DFlash2 reads the target's hidden streams
  and its head, so it can sit on radium's current M2XFP4 trunk. Its acceptance there is not
  measured (it was trained against the unquantised model; upstream runs it on IQ4R-V4).
- Source: `incoai/Inkling-2-Mini-DFlash2` (`model.safetensors`, 990 MB), converted with
  `rad-convert --draft-model`. Upstream's plugin code is `arch/inkling2/inkling2_dflash2.h` (284
  lines) beside its trunk; radium's is `arch/inkling2loop/dspark.h` (332 lines).
- Upstream quantises the drafter's linears as IQR four-bit trellis and its down projection as
  rotated int8, and reads the target's int8 head. Radium's head is 8-bit already; which of those
  rows radium has was not checked.

## DFlash2 inside radium (2026-11-30)

The drafter now runs in radium's own Inkling plugin, on the current M2XFP4 trunk, as a chain or
under radium's tree. Same prompts and method as above; the bench build
(`.claude/worktrees/qbench`), the served config, prompt lookup off in the requests.

| radium, drafter | temperature 1: tokens a step | ms a step | tok/s | greedy: tokens a step | ms a step | tok/s |
|---|---|---|---|---|---|---|
| DSpark tree, floor 0.2 (production today) | 2.044 | 16.19 | 126.2 | 3.419 | 17.72 | 192.9 |
| DSpark chain of 7 | 1.930 | 21.06 | 91.7 | 3.261 | 21.08 | 154.7 |
| **DFlash2 chain of 7** | 2.393 | 20.34 | 117.6 | 4.443 | 20.35 | 218.3 |
| DFlash2 tree of 7, no floor | 2.738 | 20.18 | 135.7 | 4.708 | 20.39 | 230.9 |
| DFlash2 tree of 7, floor 0.2 | 2.643 | 18.16 | 145.5 | 4.602 | 19.31 | 238.3 |
| **DFlash2 tree of 7, floor 0.3** | 2.437 | 16.53 | **147.5** | 4.404 | 18.38 | **239.6** |
| DFlash2 tree of 7, floor 0.4 | 2.320 | 15.75 | 147.3 | 4.249 | 17.53 | 242.4 |
| DFlash2 tree of 7, floor 0.5 | 2.202 | 15.15 | 145.3 | 4.088 | 17.07 | 239.5 |
| upstream, DFlash2 adaptive (its best, IQ4R-V4 trunk) | 2.177 | 15.47 | 140.8 | 3.287 | 16.60 | 198.0 |

- Against production: **+17% at temperature 1 and +24% greedy** (147.5 against 126.2, 239.6
  against 192.9). Against upstream's best on this card: +5% and +21%.
- Correctness: the DFlash2 chain's outputs are byte-identical to the DSpark chain's at both
  temperatures (hashes `7f8d6f46ac5e` greedy, `178096857e06` at temperature 1), as they must be
  when only the proposer changes. A tree's bytes differ from a chain's, as they already do with
  DSpark.
- `benchmarks/usecase-bench` on the served settings with prompt lookup on (tree, floor 0.3):
  26 of 26 at temperature 0 and at 1, as production; 194 and 145 tok/s aggregate against 165 and
  132 (`usecase-*.json`).
- Swift (the shared DFlash2 block and tree kernel changed): the production build and the bench
  build give the same bytes, acceptance and speed on the same prompts.

### How wide a tree: 7, not 14

A verify row costs about 0.7 ms on this card on top of a 10.6 ms one-row step, so a node pays only
when it is likely to be accepted. With no floor, wider trees lose: 7 nodes 138 tok/s, 10 nodes
126, 14 nodes 118.5 at temperature 1. With the floor at 0.3 the proposals of a 10- or 14-node tree
are the 7-node tree's (2.439 and 2.453 tokens a step against 2.438): the floor ends nearly every
proposal before the eighth node. Narrower trees lose tokens (4 nodes: 2.252). The floor sizes the
tree each step, 3.4 nodes on average at 0.3; 7 is the ceiling it needs. (The rows above 7 and
below it were run with the floor applied in the kernel only, so their step times do not show the
floor's saving and are not listed.)

Chain, tree, floor and upstream's adaptive window are one lever, which proposals to verify, so
they do not add up: the tree with a floor is the best of them. What still multiplies with it is
the cost side (upstream's no-acquire chained packets, a cheaper drafter pass).

### What changed

- `arch/inkling2loop/dflash2.h` (new) and `inkling2loop.cpp`: the wiring; the drafter is chosen when
  the container carries one (`draft.architectures`), `--model-meta radiance.inkling.drafter=dspark`
  keeps DSpark.
- `arch/common/rad_block_dflash2.h`: a post-embedding op (Inkling norms its embedding), the target's
  own head in place of a draft-head copy, and the tree's floor and soft cap. All off unless set.
- `libr4d`: upstream's f32 `row_topk` (any N), and `dflash_tree` takes an optional `floor` and `cap`.
- `core/engine_bringup.cpp`: the Inkling trunk's tree beside prompt lookup is allowed for this
  drafter too.
- `data/recipes/inkling-2-mini-m2xfp4-df2.recipe`: the drafter's linears at MXFP4.

### Reproduce

```sh
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir models/inkling-2-mini/dflash2
rad-convert --gpus 0 --kernels libr4d --recipe data/recipes/inkling-2-mini-m2xfp4-df2.recipe \
    --chat-template deploy/chat-templates/inkling-2-mini.jinja \
    --draft-model models/inkling-2-mini/dflash2 --max-spec 7 --max-seqs 1 --kv-cache-dtype bf16 \
    --max-ctx 16384 --reuse models/inkling-2-mini/inkling-2-mini-m2xfp4-head8.rad \
    models/inkling-2-mini/source -o OUT.rad      # 15 s: the trunk is copied, 16.7 GB written
```

### In production since 2026-11-30

Both served entries (`inkling-2-mini`, `inkling-2-mini-nofilter`) run the DFlash2 tree of 7 with
`draft-tree-floor = 0.3`; the containers are `inkling-2-mini-m2xfp4-df2.rad` and
`inkling-2-mini-unbound-v2-m2xfp4-df2.rad`, and the DSpark archives are deleted. The no-filter
archive's greedy chain output is byte-identical to the old no-filter archive's. `build/` was
rebuilt from main and the manager restarted. Through the manager, one chat request each at
temperature 1: 191 and 215 tok/s.

Before the rebuild the fast tests were run in a separate tree. They caught one real fault of this
work, fixed before the rollout: `dflash_tree`'s two new parameters were declared in libr4d only,
and the loader refuses a library whose schema for an op differs from the first one loaded.

### 8-bit experts where the release has them (2026-11-30)

The release publishes the experts of layers 20 to 23 at 8 bits (MXFP8) and the rest at 4 (NVFP4);
radium had re-encoded all of them as M2XFP4. Relative Frobenius error of those four layers'
experts against the release: M2XFP4 8.0%; block fp8 with the usual absmax scale 2.7%; block fp8 at
a fixed power-of-two scale 3e-6 (gate_up, 2^-10) and 2e-5 (down, 2^-8), since the codes are E4M3
either way. `data/recipes/inkling-2-mini-x8-df2.recipe`; the archive grows from 16.7 to 18.5 GB.

Same prompts: the step costs the same (16.45 against 16.48 ms at temperature 1, 18.46 against
18.27 greedy); tokens a step came out lower on this text (2.290 against 2.437, 4.231 against
4.404), so 139.2 against 147.9 tok/s and 229.3 against 241.0. The two archives generate different
text, so that difference is not like for like. usecase-bench: 26 of 26 at both temperatures,
186 and 148 tok/s aggregate against 194 and 145 (`usecase-x8-dflash2.json`). Both served entries
use it; the all-M2XFP4 archives are deleted.

### Not done

- Two emulator tests time out at 120 s (`r4d_emu_mla`, `halo_emu_paged`) and libavx's coverage
  check misses `leaky_relu` and `scale_add`; none touches this code, and whether they passed
  before was not checked.
- Above one stream the drafter's short block was not measured.
- A tree wider than 7 with the floor's row saving was not timed (the core ties prompt lookup to
  the block's own node count); its proposals are the 7-node tree's to under 1%.

## Aside: Swift in IQ4R-L, a first check (2026-11-30)

Upstream's stock Qwen3.8-27B IQ4R-L-V4 container (`StillDeadcode/qwen3.8-27b-iqr-v4`, 17.4 GiB),
served by radium's production build with Swift's settings, the same eight prompts:

| | greedy: ms a step | tok/s | temperature 1: ms a step | tok/s |
|---|---|---|---|---|
| Swift 1.5 abliterated, MXFP4 (production) | 34.56 | 135.3 | 34.88 | 116.0 |
| stock Qwen3.8-27B, IQ4R-L-V4, DFlash2 tree | 36.99 | 109.4 | 37.32 | 107.8 |

Different models, so tokens a step are not comparable; the step is 7% slower. It loads and drafts
with the tree. It does not start with the Swift Pi adapter: a runtime LoRA cannot attach to a
weight stored in the fwht128 basis. Weights 16.94 GiB against 15.70.
