# Native Swift production release

## Current decode selection — 2026-11-09

The user selected **neural DF16** as Swift's saved deployment default. The
matched ABI37 bundle is `build/releases/swift-df16-abi37-20261109`; standalone,
router templates and existing generated Swift profiles select fifteen proposals
and disable CPU-first routing. See [the switching guide](SWIFT_DECODE_MODES.md).
This applies on the next backend load; no router restart or resident KV discard
was performed. The earlier deployment/promotion account below is historical.

On 2026-10-31 the user authorized promotion and restarting llama-swap for real-world
testing. The active profile is `deploy/llama-swap/profiles/radiance-swift-with-critic.json`.
It selects `build/releases/swift-native-main-084bc574-20261031`, built from main
commit `084bc574`, with matched engine/architecture/kernel plugins.

The serving path uses the native block selector and verifier, BF16 selector
projection, eight target rows (anchor plus seven proposals), FP8 KV, and normal
issue-ahead. These implementations live in `arch/common/rad_block_dflash2.h`,
`arch/qwen35_fp8/qwen35_fp8.cpp`, `core/`, and `libr4d/`; neither the native CMake
build nor this runtime depends on `experiments/`. Historical experiment code and
receipts remain for reference. `linear` selects the consolidated native block
chain. Forest is available in main but remains disabled in production because
it has not demonstrated a serving improvement.

The model, sampling settings, 6272 MiB headroom, and reserved critic slot are
preserved. The router remains on port 8000, with model `radiance-swift` and alias
`swift-abliterated`; its existing authentication and other model configurations
are unchanged.

## Validation

All required native build targets were current. The exact release ran the fixed
2028-token schedule prompt with seed 44, temperature 1, top-k 20, top-p .95,
medium thinking, and 1024 output tokens. It measured 118.6915 committed tokens/s
and matched every output token of the chain control. This is one focused regression
check, not a repeated sustained suite or proof of 150 tok/s. The earlier promoted
chain's broader results remain in `radiance-native-block-promotion.md`.

Receipts, artifact hashes, the production smoke response, and loaded-process
verification are in `results/dflash/20261031-native-production-promotion/`.

## Reproduce and roll back

Build with `scripts/build-native-r9700.sh`. Freeze a new build without starting any
services using:

```sh
python3 scripts/package-native-swift.py --release build/releases/NEW_RELEASE
```

The helper copies the native engine, architecture, three kernel plugins, kernel
registries, and vectors into a new directory and writes a profile and SHA256
manifest. Validate that bundle before copying its profile into deployment.

The previous production profile is preserved as
`results/dflash/20261031-native-production-promotion/rollback-profile.json`.
Its release `build/releases/swift-native-block-abi30-20261031` remains intact.
Restore the entire profile, including executable, mode, and RADIANCE_HOME, for
rollback. Applying rollback to a loaded backend requires an explicitly authorized
service restart and loses its in-memory KV state. Do not substitute individual
plugins or change only the mode flag across releases.
