# E5: stochastic DFlash2 and forest shadow

Operator correction, 2026-10-30: archived documentation-inferred experiment only.
Its earlier results are inconclusive/excluded; recovered-code coupling and forest
comparison status is **pending / not tested against the recovered reference**.
Use the [current status](../../docs/megacapybara-experiment-plan.md), not the
historical controls or performance conclusions here, to resume the project.

Historical runbook: the original E5 binary manifests refer to the opt-in prototype. Current source enables TP1 Qwen DFlash2 coupling automatically; the experimental flag is no longer read. Do not rebuild a historical pinned artifact and assume its old A/B controls still work. Use the separate [production build and validation record](../../deploy/radiance-update/dflash2/README.md) for the promoted version.

The experiment follows the [direct DFlash2 comparison](../../docs/megacapybara-bandwidth-research.md#direct-dflash2-comparison-2026-10-30). MegaCapybara publishes documentation/binaries, not its engine: this implements the open upstream DFlash2 sampling contract and tests the documented forest idea, not verified source-level MegaCapybara parity.

## Experimental serving path

`RADIANCE_EXP_DFLASH_COUPLE=1` enables TP1 DFlash2 stochastic conditional proposals and target/proposal acceptance with positive-residual correction. The normal learned top-16 selector is retained. Each position publishes its actual Q together with request, seed, output-position and round identities. The target verifier uses the existing final sampler plane, after grammar and sampling filters. Greedy requests keep the original argmax/agreement behavior.

The original top-8 serial-MTP ABI is unchanged. A separate top-16 DFlash2 state, selector op and verification op avoid silently changing existing op schemas. State binding uses the scheduler's post-commit snapshot, not a possibly released request pointer. Issue-ahead remains enabled. Invalid sampled proposal states fail the experimental step.

`RADIANCE_DEBUG_DFLASH_STRICT_BIND=1` logs live proposal/binding coverage. Terminal issue-ahead passes can outlive the request that launched them: their sampler state is intentionally gone, their outputs are never committed, and they are reported separately as discarded. The audit still rejects any missing law on a live row.

Do not combine this with first-rejection capture. Keep selector width 16 and edge scale 1 for the primary comparison. All new controls are absent by default; production profiles/artifacts are not replaced.

## Gates and serial execution

Build only when no experimental server is using these artifacts:

```sh
cmake --build build/megacapybara-draft-diag \
  --target radiance qwen35_fp8 spechub libr4d sample_test \
  dflash_couple_test spechub_couple_test spechub_wiring_test -j 4
ctest --test-dir build/megacapybara-draft-diag \
  -R '^(dflash_couple_test|spechub_couple_test|spechub_wiring_test|sample_test)$' \
  --output-on-failure -j 4
python3 -m unittest discover -s experiments/megacapybara -p 'test_*.py'
```

Review SHA-256 identities before updating `logic-artifacts.json`. Old batches retain the exact identities they ran; do not overwrite their receipts. `logic_window.py` refuses changed artifacts and existing output directories. `logic-repeat` runs agreement/coupled/coupled/agreement, with 1,024-token code/prose/thinking/tool requests in both sampled and greedy modes. Coupled variants also check sampled and greedy stop, minimal tool schema and continuation behavior.

All GPU/API work holds `/tmp/radiance-gpu-experiments.lock`. The batch stops llama-swap once, runs children serially, then restores once with identity/static-graph/inference checks. Do not run other GPU tests or requests concurrently, and do not rebuild loaded plugins mid-batch. CPU tests use the configured host-only CTest environment. Native device gates use `native_serial.py` and the standalone `native_dflash_couple.cpp` fixture.

## Forest capture and replay

`RADIANCE_DEBUG_DFLASH_FOREST_DIR` adds deliberate synchronization and captures one seven-position, top-16 lattice per request. `RADIANCE_DEBUG_DFLASH_FOREST_AFTER` sets the minimum output length (default 64; the later-position study uses 512). It saves the exact native-token prefix ending at the query anchor, candidate IDs, all predecessor-dependent scores, runtime EOG IDs and original-path GPU/CPU Q error. Capture timings are not throughput results.

`forest_shadow.py` replays target probabilities from `/completion` for each node's actual prefix, serially. It never borrows a sibling's target logits or commits shadow branch state. The default priority policy keeps the complete seven-draft primary spine, then spends spare rows on alternatives ranked by products of conditional Q. Compare width-one/eight rows with width-two/eight, twelve and sixteen rows in both agreement and coupled modes. The later-position study also includes width-three/twelve and sixteen rows. Rows count target nodes, including the root; visited rows can be fewer.

The CPU reference admits each node before sampling its own primary. Coupling uses that exact law and independent verifier RNG. An emitted EOS ends the walk, and EOS-ended prefixes are never queried. The Swift profile uses terminal IDs 248044 and 248046, verified against source generation/tokenizer metadata; legacy captures lack runtime EOG metadata, so the replay also supplies these IDs explicitly. Later captures include the running vocabulary's EOG list as well.

Limits: sampled target P is reconstructed from rounded top-20 raw logprobs with mathematical top-p; prefill/decode arithmetic, float32 cutoffs, ties, fresh sampler state and original RNG can differ. Only unconstrained synthetic captures are eligible. Candidate features come from one noncausal DFlash block: alternate predecessors test that fixed block's selector, not a new branch-conditioned backbone pass. Original-path Q agreement does not independently validate every alternate-parent score. Source hashes, capture hashes, oracle request/responses, budgets and failures are retained.

A shadow yield gain is not a serving-speed gain. A real batched forest still needs parent-aware attention positions/visibility/KV, branch-correct GDN and convolution state, scheduler allocation, path commit and sampler lifecycle support. The existing linear recurrent replay layout is not made into a tree by changing an attention mask.
