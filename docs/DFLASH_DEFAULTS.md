# Downloaded DFlash models: DF16 deployment default

Selected by the user on 2026-11-09 for every downloaded model with a DFlash drafter.
Every model runs the engine and plugins of `build/` (AGENTS.md: one binary, no frozen bundles);
the release bundle this page once named under `runtime/releases/` is gone.

| Router model | Local archive | Trained block | Operating block |
| --- | --- | ---: | ---: |
| radiance-swift | swift-1.5-abliterated-mxfp4-df2.rad | 8 | 16 |
| radiance-qwen-amd | qwen3.8-27b-mxfp4.rad | 8 | 16 |
| radiance-glimmer | glimmer-q5-m2xfp4-df2.rad | 16 | 16 |

DF16 explicitly selects `--num-speculative-tokens 15 --draft-ngram-first off
--draft-ngram-max 0 --draft-window fixed`: an anchor plus fifteen proposals.
Coupling is a separate choice; see [coupling implementations](DFLASH_COUPLING.md).
This does not change checkpoint metadata or promise higher throughput for every
context and sampling distribution. Swift and Qwen run beyond their trained block
length; Glimmer's native checkpoint is already block16.

The selection lives in each model's `[model:NAME]` section of `radiance.conf`
(`num-speculative-tokens = 15`, `draft-ngram-first = off`, `draft-ngram-max = 0`,
`draft-window = fixed`). The helper that rewrote llama-swap profiles for it
(`scripts/dflash-decode-default.py`) was removed with llama-swap on 2026-11-16; for Swift alone,
`scripts/swift-decode-mode.py` writes the section.

The removed PARO archive's disabled `radiance-qwen3.8` profile, rollback profiles,
historical benchmark fixtures, and Compose examples for undownloaded models are
excluded. No model download is needed or performed.

The section is read when a worker starts; `systemctl reload radiance-manager` restarts a worker
whose options changed, when it is idle. Swift already runs DF16; dormant Qwen AMD and Glimmer
use the new selection on their next ordinary load. Configuration and metadata
checks do not constitute new live GPU validation for those dormant models.
See [recorded validation](../TASKS.md#2026-11-09); inspect current processes
to establish live status.
