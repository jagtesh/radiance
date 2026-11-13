# Which DFlash coupling?

The word "coupling" refers to several different implementations in this tree.
It is independent of DF16, which means an anchor plus fifteen speculative tokens.

| Implementation | Selection | Status |
| --- | --- | --- |
| Historical local TP1 top-16 law | Automatic in the older `dflash2-production` bundle; before that, `RADIANCE_EXP_DFLASH_COUPLE=1` | Historical source and receipts retained. Superseded during the ABI37 rebase; old inferred performance claims remain excluded. |
| Current upstream coupled walk | `--draft-coupling on` | Current implementation under test. Used for both serial MTP and DFlash2, with DFlash2-specific proposal generation. |
| Draft trees (`--draft-tree`, 2026-11-13) | Automatic for Qwen3.8-27B with DFlash2 when `--draft-coupling` is off | **What Swift runs.** No coupling at all: the drafter proposes a 15-node tree, each node's row samples the target's own token, and a child is accepted when it is that token. Exact. `docs/research/tree-verify-plan.md`. |
| MC-protocol/RRS/block/forest prototypes | Retired experimental plugins and drivers (available in Git history) | Distinct experiments. Their old results are not a current production comparison or proof of recovered-code parity. |

The current DFlash2 walk considers the model's selector candidates (sixteen for
Swift), then stores a softmax over its best **eight** candidates in each proposal
state. Qwen's walk uses Q temperature 0.6. That is the proposal distribution's
temperature, separate from the request's target sampling temperature. The coupled
Qwen source sets 0.6 directly; historical `RADIANCE_DFLASH_Q_TEMP` instructions do
not describe a currently implemented override in this build. The coupled
target verifier accepts against this stated proposal law and otherwise draws from
the positive residual. The target distribution is preserved to the implementation's
numerical precision; positive-temperature fixed-seed continuations change.

Source: `arch/qwen35_fp8/qwen35_fp8.cpp`, `abi/rad_spechub.h`,
`plugin/spechub/spechub.hip`, `core/sample/sampler.cpp`. The probability state has
eight candidates and remains 152 bytes; the number of temporal proposal rounds is
a separate limit. DF16 needed the temporal limit raised from 8 to 16 to support its
fifteen rounds, with engine, architecture and kernel plugins rebuilt together.
This does not widen the eight-candidate probability state.

An earlier ABI37 coupled handoff smoke already ran the current mechanism at the
trained shorter block with CPU-first routing, confirmed device verification and
reached 512 output tokens. It did not establish a DF16 or long-context speedup:
`results/ngram-first/rebase/coupled-smoke.json`.

Current matched DF16 comparison and validation live under
`results/dflash-coupling16/`. It compares coupling off/on using the same new bundle,
with CPU-first disabled, fixed DF16, cached prefixes, greedy regression controls
and sampled requests. Historical automatic-coupling flags must not be inferred
from today's `--draft-coupling off` setting or mixed into this comparison.
