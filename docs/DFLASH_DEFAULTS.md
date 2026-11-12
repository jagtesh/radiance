# Downloaded DFlash models: DF16 deployment default

Selected by the user on 2026-11-09 for every downloaded model with a DFlash drafter.
The shared implementation is packaged at `runtime/releases/dflash-df16-abi37-20261109`:
matched engine, qwen35_fp8 and muse_glimmer architecture plugins, native kernel
libraries and registries. Never mix the new engine with an older plugin home.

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

Reapply to downloaded, enabled Radiance router profiles with:

```sh
python3 scripts/dflash-decode-default.py \
  --runtime runtime/releases/dflash-df16-abi37-20261109 --check
# Omit --check to save the selection.
```

The helper checks bundle hashes and reads archive metadata with rad-info. It
requires an embedded DFlash drafter and a supported architecture plugin, updates
static templates and all existing generated mode profiles, and saves before/after
receipts in `results/dflash-default/`. Context limits, concurrency, headroom,
sampling, templates and GPU policy remain intact. Future mode rendering inherits
the updated dynamic templates. It also updates Swift's standalone .conf.

The removed PARO archive's disabled `radiance-qwen3.8` profile, rollback profiles,
historical benchmark fixtures, and Compose examples for undownloaded models are
excluded. No model download is needed or performed.

Profiles are read on backend startup. Saving them does not restart the router or
discard resident contexts. Swift already runs DF16; dormant Qwen AMD and Glimmer
use the new selection on their next ordinary load. Configuration and metadata
checks do not constitute new live GPU validation for those dormant models.
See [recorded validation](../TASKS.md#2026-11-09); inspect current processes
to establish live status.
