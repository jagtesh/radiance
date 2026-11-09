# DF16 default for every downloaded DFlash model

User instruction: "move everything to use d f sixteen for speculative doc
decoding, as long as it has a d flash model available and downloaded."

Implemented 2026-11-09: Swift, Qwen AMD and Glimmer share the matched
`build/releases/dflash-df16-abi37-20261109` bundle. Frozen engine and all five
plugins were built from the current source in `build/rebased-gpu`; the bundle
contains qwen35_fp8 and muse_glimmer architectures plus libr4d/spechub/libref.
Manifest and archive metadata are retained in the timestamped selection directory.

Updated 20 router profiles: six static profiles (three Swift, two Qwen AMD, one
Glimmer), and fourteen existing generated shared/text profiles. Updated Swift's
standalone config, launcher fallback and model-local launcher. Mode rendering
continues to read the updated dynamic templates. Historical fixtures, rollback
profiles and undownloaded Compose examples are excluded. The disabled Qwen PARO
profile has no archive on disk and remains disabled and unchanged.

All eligible profiles explicitly pass 15 neural proposals, CPU-first off, n-gram
max zero, fixed draft window. Swift and Qwen checkpoints were trained at block8;
Glimmer at block16. No metadata was changed and no model was downloaded.

Validation:

- `python3 results/dflash-default/validate.py`: all 20 updated profiles resolve
  with the service wrapper, contain unique DF16 selectors and preserve all
  non-deployment fields. No sampling, context, admission, concurrency or GPU
  policy setting was changed. Resolved commands: `validation/resolved-profiles.json`.
- All frozen artifact SHA256 values checked before migration. The migration's
  `--check` path was run before applying changes.
- Plugin discovery loaded both architecture plugins and all three kernel plugins
  with the new runtime home (host-only discovery; no GPU execution).
- `glimmer_arch_test`: passed; includes probe depth15 and block16 declaration.
- Both deployed profile configuration tests passed.
- Python compilation, both shell syntax checks and authored diff whitespace checks
  passed.
- Router health remained OK. `validation/resident-swift-server-info.json` confirms
  the existing Swift process still has enabled DFlash2 depth15, cascade off.

No services were restarted, no active KV discarded, and no production inference
requests were submitted for this migration. The resident Swift process already
uses DF16 in the prior matched Swift bundle; its next ordinary start will use the
new common bundle. Qwen AMD and Glimmer are dormant and will use DF16 on their next
ordinary load. New live GPU execution of the common bundle with those two models
is pending; structural/profile/host tests are not a throughput or quality claim.

Use [the shared migration guide](../../docs/DFLASH_DEFAULTS.md) to reapply DF16.
Use the Swift mode helper only when deliberately changing Swift independently.
