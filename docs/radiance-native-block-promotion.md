# Native DFlash2 block path promotion

**Production update:** the user-authorized native-main release and llama-swap activation
are recorded in [the deployment receipt](radiance-native-production.md). Statements
below about staging without activation describe the earlier work.

2026-10-31. The repository's primary branch is `main`. The BF16 projection,
recovered conditional selector, and recovered block verifier from the successful
isolated bundle now build through the standard engine and libr4d CMake targets.
The adaptive forest plan is [separate](radiance-adaptive-forest-plan.md); this
promotion preserves the fast unbranched reference it will compete against.

## Build and configuration

```sh
scripts/build-native-r9700.sh
```

This produces `build/native-main/bin/radiance` and the matching
`build/native-main/radiance_home` plugin bundle with FFmpeg enabled, targeting
R9700/gfx1201. Engine and plugins use ABI 30; libr4d is version 0.6.0. Do not mix
plugins from an older ABI into this home. The checkpoint is unchanged.

The frozen ABI30 release uses `--dflash-mode mc-block --kernels libr4d,spechub,libref`. There is no
`mcblock.so`, experiment-directory loader, or `RADIANCE_MCPROTO_BASE_HOME`
dependency. In the subsequent working-tree consolidation, `linear` uses this
same native block chain and `mc-block` is an alias. Qwen 3.5's selector projection
uses BF16 storage; other architectures retain their prior projection setting.

The recovered arithmetic is in `libr4d/r4d_dflash_block_select.hip`,
`libr4d/r4d_dflash_block_verify.hip`, and the licensed shared bodies under
`libr4d/third_party/megacapybara/`. Block proposal Q keeps full conditional support;
the target sampler retains the request's temperature/top-k/top-p. The verifier
retains its per-position fallback for unsupported block states. See
[operation contracts](OPS.md#dflash2).

The source snapshot tests now include the prior forest ABI additions as well as
the new mode field. The three Qwen DFlash2 graph fingerprints change because of
the BF16 projection; unrelated architecture fingerprints remain unchanged.

## Verification

The 60-run sustained sweep completed: all six prompts, both sampling modes, five
repeats, and 4,096 output tokens per run. All 60 token streams match the proven
BF16/block bundle exactly, including sampled runs of the same algorithm. There
were no failed requests or early natural stops. Minimum observed GPU headroom was
6.021 GiB. The fast quorum case remains approximately 160.8 tok/s; the slowest
individual sampled scheduling run remains approximately 114.2 tok/s. This preserves
the baseline, not a claim that every category reaches 150.

Eight host test suites passed, including architecture and ABI layouts. The native
block GPU probe passed 76 cases / 2,432 sequences. Its initial standalone attempt
could not locate libamdhip64.so.7; the rerun supplied the ROCm library path. The
normal engine resolves that library through its existing runtime search path.
Initial architecture expectations were updated for the intended BF16 graph change
and the normal plus short-block selector declarations; the final full suite passed.
All initial and final receipts are retained.

- [Sustained summary](../experiments/megacapybara/results/20261031-native-main-sustained-v1/promotion-summary.json)
- [Exact migration parity](../experiments/megacapybara/results/20261031-native-main-sustained-v1/migration-parity.json)
- [Host and build receipts](../experiments/megacapybara/results/20261031-native-main-promotion-host/manifest.json)
- [GPU verifier receipt](../experiments/megacapybara/results/20261031-native-main-block-probe-v2/receipt.json)

The frozen release is `build/releases/swift-native-block-abi30-20261031`. Its
12-run 8K prompt regression screen passed with exact output identity against the
previous BF16/block bundle. These 1,024-token outputs are a regression screen,
not sustained-throughput evidence. The with-critic deployment profile now points
to this release, preserving the model, critic slot, and tested 6 GiB headroom.
[Release parity and manifest](../experiments/megacapybara/results/20261031-native-release-8k-v2/migration-parity.json). Completed-answer quality and the full
150-tok/s acceptance gates are not established by capped-prefix measurements.

## Rollback and activation

The original `build/dflash2-production` deployment and the proven isolated
`build/sustained-150/selector-bf16-ablation` bundle remain intact. No service
restart, model unload, or KV discard is part of this promotion. Profile changes
apply at a later ordinary backend load.

To revert the staged profile, restore its saved pre-promotion JSON as a whole,
including executable and `RADIANCE_HOME`; ABI versions must remain paired.
In the frozen release, `--dflash-mode linear` is the older comparison path.
In consolidated source it is the native block chain. Restore the whole saved
profile for rollback; changing a mode flag is not executable rollback.

Current adaptive implementation status is tracked in [the working status](radiance-adaptive-forest-status.md).
