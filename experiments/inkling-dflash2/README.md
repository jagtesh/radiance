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
