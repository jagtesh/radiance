# Swift DFlash2 coupling production promotion

Evidence correction, 2026-10-30: this remains a deployment-history record, not
proof of recovered MegaCapybara parity or an accepted performance gain. The
operator excluded the earlier documentation-derived E5 experiment's results from
current conclusions. Mark the recovered-code comparison **pending / not tested**;
do not reuse E5's percentages below. No installed software is reverted by this
documentation correction. See the [current status](../../../docs/megacapybara-experiment-plan.md).

Promoted at the operator's explicit request on 2026-10-30. The production Swift profiles use `build/dflash2-production/bin/radiance` and its own `radiance_home`. The old executable/plugin bundles are untouched for rollback.

TP1 Qwen DFlash2 now declares conditional proposal states normally. The engine recognizes the actual declared buffers and enables top-16 probability-based verification automatically. No `RADIANCE_EXP_DFLASH_COUPLE` or new feature flag is needed. Temperature-zero requests retain argmax/agreement behavior. Other drafter protocols and tensor-parallel paths retain their existing behavior. A real batched forest is **not** promoted: only a shadow feasibility experiment exists.

The existing `--draft-coupling` setting remains the separate serial-MTP option; its default `off` does not disable the automatic DFlash2 protocol. The completed device-verification log is the relevant live evidence.

The production kernel hierarchy is explicitly `libr4d,spechub,libref`, identical to the successful E5 experiments. The first default-discovery load failed because the optional AVX plugin declares `logit_softcap` with four parameters while the device/reference schemas have five. This pre-existing optional-plugin mismatch is not bypassed by relaxing schema validation or changing target math: AVX is excluded from this profile. The failed first attempt is retained with its error; the retry passes.

Validation evidence is under `experiments/megacapybara/results/20261030-production/`:

- All nine selected C++ regression suites pass (`ctest.log`).
- All eight native production GPU cases pass (`native/receipt.json`, `native/stdout.jsonl`). The rebuilt GPU kernel hashes are identical to the E5 tested kernels.
- The restarted service passes sampled and greedy natural-stop, string-stop, strict minimal-tool and continuation checks.
- A 1,024-token medium-thinking request reaches 82.79 tokens/s; a matched greedy code request reaches 84.42. These are deployment smoke measurements, not a new sustained benchmark. The greedy message matches the saved E5 control.
- `live-retry/receipt.json` records `checks_passed: true`; actual mapped executable/plugin hashes and graph/device routes are retained. `coupling-evidence.txt` confirms a completed DFlash2 coupled verify in the device domain, without an opt-in flag.

The main E5 counterbalanced comparison remains +10.66% sampled overall and +21.12% thinking on the fixed fixtures. Coupling uses FP64 normalization and 53-bit uniforms rather than the ordinary pick's FP32/24-bit arithmetic, so positive-temperature fixed-seed output identity and bit-identical numerical sampling laws are not claimed. Broader quality, long-context and continuous sustained testing remain separate work.

`build.json` records reproducible build options, targets and original rollback paths. To roll back, restore each profile's old executable and `RADIANCE_HOME` paths from that record and relaunch llama-swap. Existing service queues, critic reservation, context/headroom, model weights and reasoning settings were not changed.
