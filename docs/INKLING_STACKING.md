# Inkling 2 Mini: do radium's tree techniques and upstream's drafter techniques stack?

2026-11-29. A read-only study (nothing built, run or downloaded). The question: radium serves
Inkling 2 Mini with the release's DSpark drafter as a seven-node tree; upstream serves it with a
DFlash2 drafter as a chain. Would combining them be faster than either?

## Verdict

Stacking is weaker than hoped on the tokens-per-pass side and modest on the cost-per-pass side.

- **Most of upstream's newer speculative controls do not apply to this model.** Adaptive depth,
  suffix drafting and block / traversal verification are built for serial MTP chains and are
  refused on block drafters and trees. Hybrid lookup, the adaptive window and the acceptance gates
  duplicate what radium has (`draft-ngram-first` with its gain gate, `draft-tree-floor`) or matter
  only with several streams.
- **Chained launches are already in radium's Inkling verify pass** (2,430 of 2,553 dispatches).
  What upstream adds is the no-acquire packet path: an estimated +1 to 6%.
- **The one candidate with a large ceiling is the drafter itself**: DFlash2 under radium's tree,
  floor and lookup. Unproven: upstream's only prose figure (2.61 tokens a step on essays, two
  cards) is no leap over DSpark's 2 to 2.5 on prose.
- **The cheapest decisive experiment needs no code**: upstream's existing build with its published
  Inkling container on this card, against radium on the same eight prompts.

## Is radium's drafter "based on MTP"?

Only by name. It is the model release's own draft head, shipped as `mtp.safetensors` and configured
under `mtp_config`, and radium did not train or adapt it (only requantised it to int4). By
architecture it is a block drafter of the DFlash / DSpark family: one forward over the anchor and
seven masked positions, then a recurrent head that restores dependence between positions. In both
trees' terms MTP means a *serial* head (depth d costs d chained forwards); DFlash, DSpark and
DFlash2 are *block* drafters (one forward for the block). That distinction is why upstream's
serial-chain machinery does not transfer. Upstream implemented this same DSpark on 2026-11-24 and
removed it in 2.3.0 in favour of DFlash2; the reason is not recorded.

## What each side does

| | radium (`arch/inkling2loop`) | upstream 2.3.0 (`arch/inkling2`) |
|---|---|---|
| Drafter | the release's DSpark: 3 dense layers and a recurrent low-rank head | incoai's DFlash2: 5 conv layers, a candidate selector over the target's own head |
| Proposal | one forward over 8 rows, then a best-first tree of 7 nodes with a path-probability floor | one forward over 8 rows, then a greedy chain of 7; tree and coupling refused |
| Verify | one pass of up to 8 rows, each attending only to its ancestors; the accepted path compacted | a multi-row chain decode |
| Lookup | prompt lookup ahead of the tree, gated on expected gain | lookup only fills where a head declines, which a block drafter never does |
| Target weights | M2XFP4 experts, 17.4 GB | IQ4R-V4 experts, 14.4 GiB |

Measured, radium on one R9700 (`experiments/inkling-kernels/HANDOFF.md`, `TASKS.md`): at
temperature 1 on eight fixed prompts, 16.0 ms a step at 2.04 tokens a step, 127.6 tok/s; greedy
193.4 tok/s at about 3.4. Upstream's published figures are on **two cards**: essays 14.98 ms a
step, 2.61 tokens a step, 172 tok/s. Tokens a step are roughly comparable across the two; tok/s
and ms a step are not (card count, weight format, prompts).

## Where the megacapybara learnings landed

| Learning | radium | upstream |
|---|---|---|
| Tree verify through recurrent layers | yes (the tree GDN and attention ops; Swift's default) | has its own |
| Best-first tree over the drafter's scores | yes; for Inkling a bespoke recurrent tree | the shared tree core predates the split |
| Only the accepted path feeds the drafter's cache | yes | not checked |
| Lookup ahead of a tree, with a gain gate | yes | no: its hybrid lookup is chain-only |
| A confidence floor on tree nodes | yes for Inkling (+6.6% greedy, +2% at temperature 1) | not for trees |
| Loop guard | yes | no |
| Sampled sibling drafts with rejection sampling | not built | has the verify side, no producer |
| Lookup branches merged inside the tree | not built | no |

## Candidates

| | compatible? | effect | estimate |
|---|---|---|---|
| **DFlash2 under radium's tree** | yes: the tree verify is keyed on parents, not on the drafter, and the target taps are identical | replaces DSpark; multiplies with the tree, floor, lookup and all cost-side work | -5% to +40% tokens a step, centre +10 to 15%; unknown until measured |
| Adaptive depth / window | serial heads only, or already in radium | overlaps the floor | about 0 |
| Probe, minimum-accept, lane gates | applicable | drafting always pays at one stream | about 0 |
| Suffix drafting | refused on a block drafter | overlaps lookup | 0 to 2% |
| Sampled siblings with traversal verify | partly; radium's tree would be the first producer | tokens a step at temperature 1 only | net 0 to 5%; weeks |
| **No-acquire chained packets** | chaining is on; the packet path is missing | **multiplies with everything** | +1 to 6% |
| Lookup branches inside the tree | new | overlaps lookup | about 3% |

Speed is tokens per pass over cost per pass: the drafter candidates overlap each other, the cost
candidates multiply with whichever drafter wins. Worked example: +12% tokens a step and -5% step
time takes temperature 1 from 127.6 to about 150 tok/s.

## Experiment plan, cheapest decisive first

- **E0, radium baselines** (no build, about 20 minutes on the card): the eight prompts at
  temperature 1 and greedy, for the production tree, a 7-chain, and no drafter.
- **E1, upstream with DFlash2 on this card** (no code; a 15.5 GB download to the RAM disk): the
  same prompts at a fixed depth of 7, the adaptive window, and no drafter. Go on if DFlash2's
  7-chain is at least 1.25 times DSpark's in tokens a step at temperature 1; drop it under 1.10.
- **E2, no-acquire chained packets in radium** (already on the kernel-convergence list).
- **E3, DFlash2 inside `inkling2loop` as a chain** (only if E1 says go): the clean drafter A/B on
  an identical target.
- **E4, the DFlash2 tree**: confirmed if the tree's gain holds on top of DFlash2 and temperature 1
  beats E0 by over 10%.

Disk: 9.4 GB free holds the drafter checkpoint (about 1 GB, estimated), not the 15.5 GB container
or a rebuilt 17.4 GB archive; the RAM disk holds one of those at a time, with both Inkling workers
stopped.

## Not determined

DFlash2's acceptance on Inkling on one card or at temperature 1; why upstream dropped DSpark;
whether the two plugins' taps match numerically; the checkpoint's real size.
