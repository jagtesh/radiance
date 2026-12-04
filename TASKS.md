# Work history

Backfilled on 2026-11-10 from repository history, dated work records, and saved
validation receipts. Dates identify the recorded work, not a fresh deployment
check. Early upstream changes and local integration work are both included;
related commits are grouped rather than reproduced as a commit log. Completed
implementation does not imply deployment, GPU qualification, quality, or speed.

Current operation and API contracts live in [docs](docs/README.md). Open and
paused work is collected at the end of this file. Historical Markdown reports
and architecture narratives were removed after consolidation. Their complete
text remains in Git; `results/documentation-cleanup-20261110/removed.json` records
paths and recovery commits. Raw measurements, manifests, source and test logs
remain in place. Exclusion notices remain beside invalid/superseded artifacts.

## 2026-10-04

- Established the initial Radiance 1.0 releases and AMD inference server.
- Implemented four-rank Flash-Next expert-width splitting, uneven BF16 expert
  slices, fused gate rows, and exact in-place/small-message all-reduces. Added
  three-rank collective and vocabulary-edge handling. Representative commits:
  `7cf4c005`, `10f3d687`, `ee2ba240`, `b60e329d`.

## 2026-10-05

- Added pinned host embeddings, resident RAM n-gram tables, quantized grouped
  MoE GEMMs, and four-class expert routing. Added request logging and Grafana.
- Generalized tensor parallelism to uneven worlds: explicit zero shares,
  attention-free ranks, per-rank recurrent state, and equal usable KV tokens.
- Added adaptive draft windows and MoE prefill experiments. Some budget handling
  was reverted and corrected on subsequent days; individual commits are not all
  current defaults. Evidence: `bb4dddc4`, `bc2e6ba6`, `45963012`, `41c0d252`.

## 2026-10-06

- Added static YaRN with independent CPU/ROCm vectors, extended rotary support
  to Qwen4, and exposed serving-time rope scaling. Corrected uneven-rank budgets.
- Optimized router/top-k dispatch, HC prefill, quantized MoE decoding, and
  multi-row verification. Kept serial and block draft-window semantics distinct.
  Evidence: `2af7fa40`, `59d36ae9`, `33778b2b`, `1936bc88`.

## 2026-10-07

- Improved llama-server compatibility through `/props`, model detail, runtime
  context/capability metadata, and Hugging Face model fetching.
- Added ParoQuant MXFP4 imports, Givens rotation operations and Qwen execution;
  added acceptance-by-position metrics, card-clock diagnostics and three-rank
  collective tuning. Evidence: `7fd2cd7f`, `86128c2e`, `3402acf8`, `5681da47`.

## 2026-10-08

- Extended ParoQuant to asymmetric 4/5-bit weights and integer prefill. Replaced
  sequential rotate-and-quantize with precomposed dense transforms; checked
  pairing, layouts and zero points. Evidence: `e45bb596`, `60910399`, `c17f5fdc`.

## 2026-10-09

- Added busy-prefill chunking and corrected prefix reuse for windowed trunks.
- Implemented Gemma 4 BF16/CT-INT4 support, proportional RoPE, embedding scaling,
  required attention kernels and host-only operation binding. Hardened container
  fetching. Evidence: `04405089`, `f1d9afad`, `3259b4a8`.

## 2026-10-10

- Corrected sliding-window KV retention, attention windows, proportional RoPE,
  Gemma post-norm collective order, EOS handling and tool/reasoning framing.
- Added Gemma's assistant-head serial drafter. Evidence: `921b02b6`, `b9229091`,
  `2c9ffc28`, `8bde9f9c`.

## 2026-10-11

- Added fused Gemma norm/quantization and projection joins, vision, MoE routing,
  DFlash integration, recipes, and host-emulated kernel checks.
- Fixed tool-string termination and Gemma stop tokens; extended adaptive draft
  windows to block drafters. Evidence: `0895588b`, `c2bd41fe`, `846e5214`.

## 2026-10-12

- Integrated Gemma and ParoQuant series into Radiance 1.4; added sliding-window
  snapshots so cached prefixes restore compatible state.
- Added two-lane prefill overlap and fused feed-forward joins. Evidence:
  `7c7f7559`, `f6a9467c`, `e35052ab`, `34ee08ea`.

## 2026-10-13 to 2026-10-14

- Recorded Radiance 1.5 and 1.6 releases (`b93b531f`, `b0681903`). The backfill
  does not infer additional validation from release subjects alone.

## 2026-10-16

- Added runtime LoRA loading/routing, adapter-specific prefix identities,
  per-request adapter holds, drain-aware unloads and KLD evaluation.
- Implemented tiled GPU LoRA operations and CPU/emulated/device checks; extended
  batch ABI for adapter slots. Evidence: `ba406ace`, `383544f0`, `91127395`.

## 2026-10-17

- Added rotated-int8 Qwen trunks, Hadamard activation paths and recipes; fixed
  decode launch shapes and fused normalization behavior. Evidence: `83856506`,
  `5d11c7c2`, `dffec0b7`.

## 2026-10-18

- Added host-headroom configuration, eight-rank collective tuning, GPTQ/LAPACK
  acceleration, TranslateGemma, and FP8/K6 KV formats.
- Revised dashboard decode-floor reporting after invalid/overinterpreted timing
  heuristics; figures describe measured windows rather than a performance verdict.
- Removed Heretic from the local catalog. Evidence: `f10c8521`, `c94a0e6c`,
  `a91a2837`, `1823ccd5`, `5dfa6137`, `e70cea54`.

## 2026-10-19

- Added GLM-5.3-Flash, Unlimited-OCR, expanded reply/tool formats, and calibrated
  memory accounting. Built reference-conditioned MiniMax video/audio paths.
- Diagnosed reference encoder parity errors: audio pre-block normalization and
  video shortcut input. Added endpoint keyframes and full-path parity diagnostics.
  Evidence: `fba4ee01`, `fad4ba7f`, `658f7b72`, `39602c1c`, `40e4e3c2`.

## 2026-10-20

- Enabled validated local RDNA4 optimizations and preserved DeepInfer-inspired
  experiments. Snapshot, proposal transport, sampler and projection candidates
  were measured separately; component improvements did not establish broad
  end-to-end gains. Later ordered investigations retained neutral/worse results.
  Evidence: `a8dfbabf`, `b4112675`, `06294308`; `experiments/deepinfer/results/`.
- Added Fish Audio drama-3, quantized MiniMax paths, control-vector configuration,
  checkpoint imports, dashboard fixes and request-history metrics. WebM output
  was introduced experimentally and removed on October 22; it is not a current
  API promise. Evidence: `a01d1c1c`, `cbbab031`, `6f26cdb5`, `6131e596`.

## 2026-10-21

- Added voice cloning/reference audio and GLM vision, distributed sparse-index
  work, safer KV-tier restoration, and reference-video diagnostic instrumentation.
- Recorded the local M2XFP4 quantizer, GPU/host paths, DFlash wiring, packer and
  AQL stability work. The earlier fine-tuning resume runbook became obsolete
  after later completed checkpoints. Evidence: `871aa7dd`, `2387a23e`,
  `4be0a347`, `7ffc28c3`.

## 2026-10-22

- Added coupled MTP verification, FP16 GDN state, interval window checkpoints,
  two-lane prefill refinements and model-specific attention corrections.
- Investigated the MiniMax “fried” output. Initial gate-half attribution was
  reversed after a failed conversion; the later mapping/modulation-table fixes
  supersede that diagnosis. Evidence: `d912c694`, `4d68a01a`, `192fe102`,
  `f7cc1b3a`, `2477456b`, `4ca02f18`.

## 2026-10-23

- Added load-dependent short block drafting; extended small Gemma/Nemotron
  variants, per-layer embeddings and vision handling.
- Verified ParoQuant packer planes and fused row joins. Recorded fine-tuned
  SEED1 quality (KL 0.02107; GSM8K 94.0%) in that historical evaluation; these
  are not current serving measurements. Evidence: `877e8e44`, `eeeeea3c`,
  `386228c5`.

## 2026-10-24

- Established config-driven model services behind pinned llama-swap, cancellation,
  exclusive model swapping, reversible host deployment and full Swift context.
- Migrated the image catalog onto shared Python service infrastructure and
  reusable model engines: Krea, Qwen, Flux, Moss, camera edits, upscale and
  two-stage LTX. Added lazy stage loading, release-before-decode, OOM containment
  and Comfy DynamicVRAM setup. Historical workflow smokes do not prove today's
  weights/dependencies still work. Evidence: `b2167179`, `1d63b5c9`, `46f463f4`,
  `942c9e2c`, `2b21e941`, `b30c8908`.
- Enabled limited LLM/light-image coexistence, telemetry and legacy-client MCP
  endpoints. Preserved separate router, workflow and native KV queue ownership.
  Evidence: `05f6be27`, `7cf7e0b1`, `d1642b53`.
- Paused LTX Mac encoder migration after disk-space and MPS integer-operation
  blockers. No permission to resume is implied by this backfill (`f1073384`).
- Added host-authoritative KV streaming and its tests/harness, with explicit
  model/layout limitations; also added ComfyUI's remote MiniMax node.
  Evidence: `a9e627b7`, `c2219fcc`, `5b415b2e`, `1438aad2`.

## 2026-10-25

- Rebased local production work onto Radiance 1.12/M2XFP4 while keeping old
  experiments out of default builds and preserving rollback histories. Staged
  profiles before authorized activation. Evidence: `ffb26f7e`, `fd782c03`,
  `25df58be`, `1caaa0d1`.
- Built native Glimmer text/DFlash imports, graph, recipient/tool framing,
  rotary fixes and independent tokenizer checks. Activated only after isolated
  GPU checks; vision remained separately staged. Downloaded/activated the
  alternative Qwen archive, subsequently retired. Evidence: `2ff4dcc9`,
  `121d6192`, `d2dbd25e`, `148193d8`, `94c31943`.
- Added API-driven router metadata discovery and disabled request/response
  captures. Continued HYV3, M2XFP4, Gemma audio, keyframe and streaming correctness
  work. Evidence: `4f2ea1ad`, `6c9a1fa7`, `e3eab050`, `a323b76b`.

## 2026-10-26

- Applied the authorized router restart for metadata discovery (`f4aa1737`).
- Improved conversion/import diagnostics, typed tool arguments, chat parsing,
  host narrowing semantics and expert-statistics instrumentation. Evidence:
  `731a23a6`, `d947d713`, `72a58d0c`.

## 2026-10-27

- Added schema-constrained tool calls and staged tested profiles; public strict
  decoding is configurable, with schema/grammar limitations documented in the
  current tool guide. Evidence: `0c326e5e`, `dd8b5e06`.
- Added/optimized DFlash coupling, shared-prefix snapshots, W4A8 tail checks,
  ISA analysis and scored/decision request paths. Evidence: `cb0abe9a`,
  `74e701ea`, `9d37941a`, `82c114e8`.
- Developed preview-guided generation and a Mac-hosted critic. Image-review
  tooling was experimental; anatomy detection misses and unassessed cases
  prevent treating it as a production quality gate. Evidence:
  retired experiment available in Git history, later critic-lane integration `64ac8969`.

## 2026-10-28

- Added Clef/Laya decision plugins, DeepSeek direct conversion, RDNA3 kernel
  support and additional GLM/attention/cache work. Evidence: `a96bfe82`,
  `9c605a10`, `73bee2dc`, `6cb98269`.
- Strix Halo record: ported/tuned gfx1151 operations against shared layouts and
  reference arithmetic, profiled real rows, and built an offline toolchain.
  Preserve original task scope: node2/node3 only; node1 untouched. Undated early
  port rounds are grouped here rather than assigned invented completion dates.

## 2026-10-29

- Added the isolated resident visual-critic lane (`64ac8969`), plus Mica and
  request validation, memory and scheduler safeguards.
- Strix Halo: ran Flash-Next end to end and tuned expert prefill, int8 GEMV,
  HC decode and QSA page-union prefill. Earlier zero-stub/full-selftest records
  cover their tested revision, not all subsequent tuning patches.
- Started MegaCapybara baseline/route audits. Later recovered-code corrections
  supersede documentation-derived experimental winner claims. Raw reports stay
  in Git history; invalid evidence remains excluded.

## 2026-10-30

- Recovered/called MegaCapybara selectors and built matched DFlash yardsticks,
  reconstructed sampling and block verification. Reset documentation-inferred
  E1–E5 verdicts to pending instead of reusing unsupported forecasts.
  Evidence: `52aeeced`, `43c02f69`, `050af294`, `6cada62e`.
- Strix Halo: recorded EmbeddingGemma, OCR and Qwen Image model gates and upstream
  1.14 integration. The final six-lane kernel pass was recorded as merged outside
  this checkout but unverified; do not mistake earlier success for its completion.
- Added Spark support and further scheduler, transport/authentication and expert
  placement hardening upstream. Evidence: `e56d9488`, `ec53bce5`, `9efdd00c`.

## 2026-10-31

- Preserved native HIP/PTX recovery, original-host translator controls, FP6 and
  target/DFlash/forest component experiments. Native versus reconstructed versus
  original-code evidence remains distinct. Bounded arithmetic, launch or short
  inference success does not establish complete-engine parity.
- Added native eight-row greedy forest and sampled adaptive experiments,
  selected-path commit, cancellation/state ownership checks and sustained
  benchmark tooling. Identity-copy elimination improved one bounded screen;
  broader forest results did not qualify it for production. Evidence:
  `a740f001`, `cedb4869`, `00af79a1`, `a00c73ed`, `582384ce`, `fd03e8c8`.
- Studied genuine 4,096-token successful runs: five greedy `reason-quorum`
  repeats had median 160.721 tok/s, but other tasks/modes did not meet the full
  sustained target. Fixed-leaf branching sacrificed primary-chain yield; this
  failure does not disprove adaptive trees. Evidence: `c90ba492` and
  the historical experiment receipt in Git.
- Promoted proven native block kernels and deployed the native main Swift chain;
  experimental forest throughput was not promoted. Evidence: `232a19ac`,
  `b4ffc325`. Added further RDNA3, Ling and Nemotron work upstream.

## 2026-11-01

- Updated deployed models, migrated Krea conditioning/VAE to Mac auxiliaries,
  and configured ordered LoRA stacks. Krea-edit/Swift bounded coexistence passed;
  full-context concurrent prefill was not established by that check.
- Corrected shared-VRAM startup accounting to deduplicate live DRM clients and
  count private resident bytes, excluding retired allocations. Added host-RAM
  pre-load refusal. Initial apparent load-order success had overgrown KV and
  caused extra Krea offloading; corrected tests supersede it.
  Evidence: `b3707983`, `94443209`, `fe1bd0ee`; `results/runtime-budget/`.
- Continued Spark IQ8R/DSpark, Gemma, dashboard and memory correctness work.

## 2026-11-02

- Reused named LoRA stacks across workflows/MCP and applied an authorized reload.
  Evidence: `4eb18e2c`, `f8275bfe`, `4d0c2a4c`, `087b51f0`.
- Implemented/refined dynamic shared KV budgets, model/profile/resolution image
  envelopes and LoRA allowances. Final representative 12-agent qualification
  used busy prefill 256/interleave 16; image-overlap stream floors passed the
  tested cases with maximum TTFT around 51–56 seconds. Earlier interleave 1/4/8
  failures remain failures, not final qualification. Recorded on this date and
  checkpointed November 9 in `fe1bd0ee`.
- Baseline samples (GiB peak → calculated reservation): Qwen Image 512²
  2.33→3.83, Qwen Image 1536² 4.06→5.56, Qwen Edit 3.11→4.61,
  Moss 1536² 6.93→8.43. These bounded-policy samples are not minimum memory
  requirements; Moss required a 7.5 GiB allocator cap. Z-Image failed for its
  missing Qwen3 encoder. Evidence: `results/image-budget-v2/`,
  `results/runtime-budget/` and `deploy/llama-swap/gpu-policy.json`.

## 2026-11-03 to 2026-11-05

- Integrated upstream dashboard/device checks, Radiance 1.17, geometry-keyed
  recordings, RDNA3 operation coverage and scheduler fairness fixes.
- Added measured automatic prefill interleaving and burst simulation. Explicit
  deployment overrides remain separate from upstream defaults. Evidence:
  `19d4e8fe`, `7f5218ee`, `87c60437`, `f87d03d3`, `a5830463`.

## 2026-11-09

- Added opt-in CPU n-gram-first drafting, preserved context on fallback, rebased
  onto ABI37, and ran host/integration/GPU screens. GPU parity caveats remained
  explicit. Evidence: `d681e044`, `7f713d21`, `65b63f26`, `2dbf4819`.
- Ran matched prompt sweeps, request-scoped cached decode profiles and natural-stop
  confirmation with blinded quality review. CPU drafting strongly helped literal
  copying but gave no universal code/reasoning improvement; copying often ran
  past the requested repetition count. DF32/CPU32 were rejected on safety/output
  grounds. Evidence: `e2edeb83`, `931b00f2`, `a38d493e`;
  `results/ngram-first/decode-profiles/` and `results/ngram-first/prompt-sweep/`.
- Selected neural DF16 for downloaded DFlash models and verified four concurrent
  Swift streams. This is a user-selected operating block, not retraining of the
  eight-row Swift/Qwen drafter. Evidence: `c441ebc2`, `772d06f6`, `72c6c73b`.
- Diagnosed long-context decode and tested current upstream coupling after
  extending temporal round capacity for DF16. Kept production coupling off:
  sampled 70K cases regressed in the bounded screen; greedy paired tokens matched.
  Evidence: `0ee03372`, `5a8a8a3f`, `e370dea9`;
  `results/opencode-decode-diagnosis/`, `results/dflash-coupling16/`.

## 2026-11-10

- Removed forced output/reasoning cutoffs and added optional recurring reasoning
  guidance. Audited engine/client/pipeline limits. Guidance quality remains
  unqualified; it is not a forced stopping mechanism. Evidence: `7c62c3b5`,
  `fa7b633d`, `450fcde8`; `results/unbounded-reasoning-20261110/`.
- Required media-enabled runtime bundles and restored Swift/AMD Qwen image/video
  chat input. Verified public base64-image inference; paused native Glimmer
  vision, retaining `image=false`, and dropped the untrained audio bridge.
  Evidence: `2eb8be98`, `3bc2db2e`, `e8e4d61c`, `5ce457e1`;
  `results/swift-vision-20261110/`.
- Audited integration history on main. Deleted no branches because the six
  historical tips retained non-equivalent/unmerged patches. No backup history
  was force-deleted. Evidence: `4122a05d`;
  `results/branch-cleanup-20261110/inventory.json`.
- Implemented ordered repeated/JSON edit references, native/router/workflow
  capacity waiting and cancellation. Corrected JSON router handling and automatic
  output reservations after queued context resize. Public probes demonstrated
  parking, spare-capacity overlap, multi-reference edits and resize recovery.
  Six to eight simultaneously running LLM calls beside an image remain unqualified.
  Evidence: `8f41c2ee`, `7e1a2b8c`, `276bf0b0`, `20a41e3c`, `a5e8f3a1`;
  `results/api-references-waiting-20261110/`.
- Added explicit Qwen/FireRed edit canvases and aspect-preserving black letterboxes;
  fixed repeated-request shape reuse and Flux2 reference preparation. Recorded
  successful consecutive requested-size edits and restored Swift.
  Evidence: `fde00cd3`, `485139b5`, `66def87e`;
  `results/edit-output-size-20261110/`.
- Staged native Qwen C++ HTTP adapters and the persistent Mac auxiliary app.
  Production Qwen still uses Python workflows; native full-path and concurrent
  Mac runtime qualification remain pending. Evidence: `f390e6e7`;
  [current migration gates](docs/OPEN_WORK.md).
- Audited the client's ten pipeline reports, recorded existing fixes and remaining
  gaps, and added a source-derived parameter reference. Found the missing Z-Image
  encoder in the saved traceback and current inventory. No new GPU qualification
  was performed for that audit. See [pipeline feedback](docs/PIPELINE_API_FEEDBACK.md).
- Consolidated historical documentation into this file, deleted obsolete Markdown,
  trimmed overlapping operating guides, and repaired surviving links/corpus scripts.
  This documentation cleanup changes no service, model, runtime or residency.

## 2026-11-16

- Removed the separate Python MCP service, adapter source/configuration, setup script,
  virtual environment and tests. Old MCP media was moved to
  `/root/radiance-mcp-images-backup-20261116T044541Z` (338 files, 409,102,582 bytes);
  obsolete job records, caches, credentials and workflow files were deleted.
- Implemented `radiance-mcp` as a Rust library hosted in `radiance-manager` at `/mcp`.
  Tool model enums come from current manager routes/capabilities. Generation/editing
  share native HTTP routing/admission; direct uploads, artifact reuse, durable job
  recovery and idempotent retry keys are covered by CPU/fake-worker tests.
  See [MCP](docs/MCP.md). The user authorized the manager restart; port 8000 `/mcp`
  is live and LAN handshake/uploads passed. Whole-tree build and 89 Rust tests passed;
  the pre-existing Qwen image graph-fingerprint test still fails. No live GPU image
  generation or quality qualification was claimed.

- Memory pressure manager and radiance manager (docs/MANAGER.md, docs/MEMORY_PRESSURE.md):
  llama-swap retired; its router tests ported to the manager (`manager/tests/router_ported.rs`).
  The /dev/shm board, the engine-side arbiter and ladder, GpuLease, `/admin/memory` and the
  lease flags are deleted; the arbiter's 19 thresholds are `[manager]` keys; a hand-started
  engine runs alone (`--manager-link`). Contract (protocol 10) golden-tested from both sides.
  Fixed test-first (audit `docs/audits/2026-11-16-audit.md`): double-SIGTERM exit save (C32),
  3e ledger key (E54, proven live; Swift back on manager VRAM blocks), failed VRAM flush,
  pool reclaim order and safe defaults, VRAM accounting (-15 GiB), dead manager link, KV save
  identity, `/admin` bypass in the manager, six unread options, arch_test, CPU test budget,
  test ports overlapping production (the 18608 bind failure), avx_check exemptions, turn
  snapshots in a ring (A8), metrics (`rad_mem_*`, manager `/metrics`), S7/S9 scenarios, FSM
  property test. Deployed 12:56 UTC; serial fast tier 178/178; Swift identity unchanged.
- Git history rewritten (experiment results removed, 100 MB limit) and pushed to the private
  GitHub fork `jagtesh/radiance`; backup `/opt/radiance-backup-pre-rewrite-20261116.git`.

## 2026-11-17

- Timed one native Swift steer-style abort/replacement pair: the old request reported abort
  after 24.932 ms; the replacement's first token arrived 537.898 ms after cancellation. This
  synthetic pair shared system context but reused zero cached tokens and re-prefilled 1463
  tokens. Same model stayed loaded; a single measurement, not a universal latency guarantee.
  Private receipt retained locally under runtime/audits/2026-11-17/.
- Improved image cancellation: host-only driver maintenance retires cancelled jobs while GPU
  memory is parked; remote HTTP waits are interrupted instead of draining the entire response.
  Image HTTP cancellation polling is 20 ms; provider cancellation/mutex polling is 10 ms.
- Whole build and generator/image/Qwen pipeline tests passed. The blocked-provider cancellation
  test completed in 5.642 ms and reused its client before the old handler finished. Production
  workers were rolled to the final build and running executable hashes were verified.
- Three short native probes confirmed fresh image-idle status in 0.690–1.037 s; the next Swift
  token arrived in 0.365–4.759 s. A 100-step/four-variation/no-adapter request cancelled after
  4.06 s and the next LLM token arrived 365 ms later. The slow case included 4327 ms of memory
  arbitration and 365 ms of weight restore. These are observations, not universal maxima.
  Per-layer GPU preemption and remote server-side compute cancellation are not claimed.
  [Report and sanitized measurement summary](docs/audits/2026-11-17-cancellation-latency.md).

## Open and paused work

These are remaining tasks, not previously completed work or permission to restart
services. Detailed current constraints are in [OPEN_WORK.md](docs/OPEN_WORK.md).

- [ ] Qualify 6–8 concurrent LLM calls while an image model is resident; preserve
  safe waiting and existing contexts. Qualify draft + refine + LLM residency
  before expanding routing permissions.
- [ ] Reproduce Kreation seed behavior across identical warm and cold requests;
  test vision prefix reuse/throughput and public capacity/header propagation.
- [ ] Restore a compatible Z-Image text encoder and qualify real generation.
- [ ] Complete native Qwen adapters/driver integration and full API parity, plus
  real concurrent Mac MLX/MPS qualification.
- [ ] Replace all local Python image inference/generation with Radiance C++;
  keep Mac text/vision and VAE auxiliaries over HTTP. Migration contract and
  current catalog: [manager runbook](deploy/manager/README.md).
  - [ ] Verify the consolidated Mac Pro port 8000, Bearer authentication and
    model selection for every text encoder and VAE after the service move. Route
    configuration is staged for the public router at 192.168.2.191:8000, whose
    health endpoint responded; native authenticated encode and decode passed
    at 64×64 for all five configured VAE fingerprints. Authenticated `/encode`
    returned 404; public encoder routing and real end-to-end calls remain pending.
  - [x] Implement native reading of the deployed Quark diffusion manifests and
    `_mxfp4_scale` planes. Read-only source checks passed for Qwen/Krea/Kroma:
    912 packed weights, 2,736 sampled code/exponent rows; no GPU parity claim.
  - [x] Implement standalone C++ Qwen auxiliary configuration, reference/canvas
    preparation, HTTP conditioning/VAE orchestration and decoded-pixel conversion.
    Component tests pass; these stages are not yet connected to serving/denoising.
  - [ ] Wire explicit native adapter configuration, reference/canvas preparation,
    remote conditioning/reference latents, denoising and remote decoding into
    the Qwen generator; omit unused local encoder/VAE weights, with no fallback.
    Initial driver and architecture wiring passes host tests; GPU generation,
    real reference conditioning and end-to-end serving are not yet qualified.
  - [ ] Qualify the exact Qwen Image 2.1 Quark MXFP4 checkpoint and preserve
    generation/edit defaults, ordered references, seed, scheduler and LoRAs.
  - [ ] Implement native Krea/Kroma variants (`kreation`, `kreation-full`,
    `spaceship`, `krea2-edit`, `kroma`, `kroma-031`, `kroma-enhance`), including
    remote taps/VAE, configured LoRA stacks, style controls and denoise 0.25.
    Native Krea text-to-image driver, twelve-tap conditioning, rebalance presets
    and VAE patch layouts pass host checks; its VAE passed a small live HTTP
    encode/decode. Public encoder routing, real GPU generation, model parity,
    edit variants and configured LoRA stacks remain pending.
  - [ ] Implement native `krea2-anygles` and `krea2-anygles-loras` geometry,
    camera parameters, spatial conditioning and adapter composition.
  - [ ] Implement exact native FLUX.2 Klein Q4_K_M generation/reference editing;
    bundled FLUX.3 is not a replacement.
  - [ ] Implement exact native FireRed INT8 ConvRot/Lightning LoRA editing,
    MOSS INT8 ConvRot/skip-layer guidance, and Z-Image INT8 ConvRot/encoder/AE.
  - [ ] Implement native ESRGAN checkpoint loading, tiled 4x inference and
    alpha preservation without sampling-step or canvas overrides.
  - [ ] Replace Python HTTP workers and local inference launch/supervision paths
    with native serving and GPU admission, preserving aliases and queue ownership.
  - [ ] Validate source tensors/components and full public llama-swap requests:
    reference order, auto/explicit sizes, defaults/overrides, LoRAs, warm/cold
    seed reproducibility, disconnect/cancellation, admission and failure recovery.
  - [ ] Measure VRAM and LLM coexistence for every replacement before changing
    residency rules; qualify concurrent Mac MLX/MPS state independently.
  - [ ] Switch each qualified workflow only with live-switch authorization;
    remove its Python inference dependency and prove no hidden Python fallback.
    Track `/v1/videos` separately; do not resume paused LTX Mac encoder work.
- [ ] Glimmer native vision: paused by user. LTX Mac encoders: paused by user.
- [ ] Forest research: no broadly qualified sustained 150 tok/s claim. Revalidate
  old components against the current ABI before further integration or promotion.
- [ ] Strix Halo: reconcile final external tuning patches with this tree and
  requalify the relevant revision; preserve node2/node3-only scope.

### Memory manager and radiance manager (tracked from 2026-11-16)

- 2026-12-02 Swift formats (results/swift-iq4r-l/README.md, results/paroquant-vs-iq4r-l/README.md):
  IQ4R-L and ParoQuant int4 containers of the abliterated Swift built on the card (fp8 calibration
  and fp8 KL reference). KL vs fp8: MXFP4 0.0686, ParoQuant 0.0344, IQ4R-L 0.0101. With the Pi
  adapter, temp 1: 106.0 / 39.8 / 97.2 tok/s. Production serves IQ4R-L since 2026-12-02
  (d3a06447; `chain-launches`, `draft-tree-temp` are conf options); the MXFP4 and ParoQuant
  containers and the source are deleted. Method: docs/QUANT_PLAYBOOK.md. Not yet seen in
  production: a park and restore of the IQ4R-L weights under the manager. Open: ParoQuant's adapter path costs +62 ms a step; drafter acceptance is lower on both
  calibrated trunks (25.1% -> ~22.7%), cause unknown; the dense file-tier reader (207774e7) was
  never run on the card with a real model; fp8 calibration conversion still runs on the host.
- 2026-12-02 ParoQuant, AutoRound and `rtn rule=search` have card paths (`--gpus`); text LoRA
  attaches to ParoQuant-rotated linears. Krea 2 serves MXFP4 with IQ8R as the MCP high-quality
  variant; its IQ4R-L container was deleted (pixel-scale speckle, cause not chased).

- **2026-12-01 production rollout of main (3da0aecf).** build/ rebuilt whole and rolled out with
  /manager/restart: the fused GDN tree kernel and vector-cache waits (Swift 34.0 -> 33.4 ms a
  step), the rotated-int8 paths of krea2 and mossimage, LoRA/LoKr on rotated weights with the int8
  fast paths, the 16 upstream 2.4.1 fixes (docs/UPSTREAM_SYNC.md; MOSS's schedule ends at the
  reference's last sigma now, plugin ABI 41). MOSS serves `moss-image-sft-iq8r256.rad`; its
  M2XFP4, bf16 and uncalibrated IQR containers are deleted, the calibrated IQ4R-L one is kept.
- **Open, image formats.** Krea 2 on IQ4R-L (calibrated, adapters on fast paths) against MXFP4 and
  IQ8R: in progress (results/krea2-iq4r-l when done). A high-quality variant of a model reached by
  a request's `quality` field / the MCP tools, unlisted: in progress (branch hq-variant).
  Qwen-Image: still Quark MXFP4; its plugin has no rotated-int8 linears yet (upstream's does, and
  an IQ8R recipe); the same three-way test as MOSS is the next step if wanted.
- **Open, converter.** `rad-convert` crashes on a trellis rule with `tcq_order=1` and no `calib=`
  (libquant/lq_registry.cpp:169); the f32 Gram can go indefinite on wide inputs (MOSS
  blk.0.ffn_down needed damping 0.05); round-to-nearest with a scale search has no GPU path.
- **Study.** docs/UPSTREAM_REBASE_STUDY.md: the manager in front of one patched-upstream process a
  model, through upstream's VramBroker; about 1.7k lines of patch for the minimum, about 35
  agent-days for a minimum cut; decision open.

- [x] Inkling 2 Mini serves incoai's DFlash2 drafter under the tree (2026-11-30): 7 nodes, floor
  0.3, on the current M2XFP4 trunk; 147.5 tok/s at temperature 1 and 239.6 greedy against 126.2
  and 192.9 for DSpark; both served entries switched, `build/` rebuilt, DSpark archives deleted
  (`experiments/inkling-dflash2/README.md`).
- [ ] Inkling follow-ups: upstream's no-acquire chained packets on the verify pass (estimated +1
  to 6%); the drafter's short block above one stream is unmeasured; `r4d_emu_mla` and
  `halo_emu_paged` time out at 120 s and libavx lacks `leaky_relu` and `scale_add` (fast tests).
- [ ] Kernel convergence with upstream (`docs/KERNEL_CONVERGENCE.md`): the chained-wait and flush
  fix (upstream 8f2e511f) first, then K-parallel int8, IQR, chain-always, IQ8R-256, the turn
  snapshot's cost (`experiments/kernel-convergence/README.md`).

Owner: the coordinating Claude session; subagents run on Opus. Update this list whenever a task
starts, finishes or changes, and record the commit when one closes. Open items are in priority
order within each group.

In progress
- [ ] Deploy and live-test the Swift KV parking deadline fix. On 2026-11-26, the worker
  stalled in scheduler KV parking for roughly six minutes before resuming without a restart.
  Exercise an unanswered host claim with two streaming requests and verify that decode resumes
  within the configured budget, with earlier host copies preserved and no active KV dropped.
  The code, incident timeline, and settings are in [memory pressure](docs/MEMORY_PRESSURE.md#scheduler-stalls-during-host-allocation).
- [ ] Implement [live worker handoff](docs/LIVE_WORKER_HANDOFF.md) in a separate commit.
  Verify uninterrupted manager-owned client streams while a replacement worker restores active
  text requests from bounded RAM or disk. The plan covers token replay, compatible KV and
  recurrent checkpoints, and qualification with Swift Pi.
- [ ] Inkling 2 Mini decode step time (2026-11-21). Measured on the live worker, eight rows, neural
  tree: 33.0 ms a step at 11.5k context (101 tok/s at 3.39 tokens a step), 32-36 ms at short
  context. Per-op profile (profiled steps are about 50 ms; per-call times of small kernels include
  the profiler's synchronisation): expert projections 14.4 ms (96 calls), two logits_gemm passes
  over the 0.92 GB bf16 unembed 6.3 ms, inkling_markov 1.4 ms, attention projections (gemm_nt_q,
  288 calls) up to 4.9 ms, about 2,150 other small launches.
  Finding: launch count is not the cost. Fusing each input norm with its quantiser (2e6da85b,
  byte-identical output, about 144 fewer launches) and a three-launch controller chain (488 fewer
  launches, 2,637 to 2,149 a step) left the unprofiled step at 33.0-33.2 ms. The controller
  fusion also changed greedy output at rounding level, so it was reverted and not committed. A
  one-block-a-row kernel is slower than the chain it replaces (42 and 38 ms a step): it reaches
  only as many compute units as rows.
  Vocabulary head at 8 bits (E4M3, 128x128 tiles), measured 2026-11-21: the two logits_gemm
  passes went from 6.31 to 1.55 ms profiled. Eight neural-only greedy prompts, 256 tokens each:
  28.4 ms a step and 112.6 tok/s against 32.2 ms and 98.1 tok/s with the bf16 head; accepted
  drafts 31.8% against 31.3%, 3.20 against 3.16 tokens a step, five of eight outputs identical.
  The arch reads either head (the stored codes pick the kernel). Both archives are on disk
  (models/inkling-2-mini/inkling-2-mini-m2xfp4-head8.rad is the 8-bit one; the checkpoint is
  back under source/). radiance.conf serves the 8-bit one since 2026-11-21 and the recipe
  writes it; the user's worry about fewer accepted drafts did not show in the measurement.
  Next: rows a verification (each extra row costs about 1.06 ms of expert reads, and half the
  seven drafted rows are rejected); whether moe_gemm_q reads each active expert once across the
  rows; a draft vocabulary shortlist (the draft's own vocabulary pass and inkling_markov, about
  2.2 ms). Accepted tokens a step (3.2-3.4, Swift 6.65) is separate drafter work; ideas from
  github.com/ShinMegamiBoson/lookatmyquant (MIT, serves this model on Metal): train the drafter
  on the target's own greedy output, pause drafting below break-even acceptance.
- [ ] Inkling accepted tokens a step (2026-11-21, the user's first priority). Measured, eight
  prompts, 256 tokens, neural drafts only: greedy 3.2 a step (code about 5 of the block's 8,
  prose 2-2.5); temperature 1 with the seven-node tree 2.61 a step, 28.0 ms, 93.2 tok/s.
  Coupled chain (draft-coupling = on, draft-tree = off, kernels = libr4d,spechub; inkling_markov
  draws each position from the softmax of the best eight scores and records the law): 2.74 a
  step, 29.6 ms, 92.6 tok/s -- no gain in speed, and seed-to-seed spread on one prompt is as
  large as the difference. Left off in radiance.conf. Not done: a statistical check that the
  coupled output follows the target's distribution; where the extra 1.6 ms a step goes.
  Reading: the limit is the published drafter's accuracy (first drafted token right in about
  73% of greedy rounds), not the verification rule. Quantisation was ruled out by the user
  (Swift's drafter was not trained on Swift's weights) and the 8-bit head left acceptance
  unchanged. Open: adaptive node budget (agent patch in a worktree, unbuilt), tree with
  several coupled draws a node, a drafter trained on the target's own output.
  Confidence gate (draft-tree-floor, 2026-11-21): tree nodes past the first are proposed only
  at path probability >= P under the drafter's full softmax, so unsure steps verify fewer
  rows. Eight prompts, neural drafts only, tok/s greedy / temperature 1 (a repeated baseline
  reproduced to 0.2%): off 112.4 / 93.0; 0.05 112.9 / 93.8; 0.1 111.9 / 91.4; 0.2 119.8 / 94.9;
  0.3 119.7 / 91.5; 0.4 118.9 / 91.4; 0.5 118.0 / 92.5; 15-node ceiling 0.1 106.7 / 89.4 and
  0.3 117.9 / 90.3. Serving at 0.2. It trades tokens a step (3.20 to 3.10 greedy) for step
  time (28.4 to 25.9 ms). Not done: the per-step adaptive floor from measured step cost.
  The slow emulator case r4d_emu_inkling_tree_floor passes in-tree (221 s, 2026-11-22).
- [ ] Inkling fixed cost a step (2026-11-22). Step time fits 20.3 ms + 1.15 ms a drafted row
  across the whole floor sweep (1.5 drafted rows still cost 21.5 ms; the worker's host threads
  use about 3% of a core), so the fixed part, not acceptance, is where the time is.
  RADIANCE_AQL_STAMP on a hand-started worker (scripts/stampgaps.py) shows the verify pass:
  2,553 dispatches, 1,811 ordered. Its 3.3 us gap an ordered dispatch is inflated by the stamps'
  completion signals: removing the gaps saved 0.8 ms unstamped, not the 6 ms the stamps showed.
  Done: chained launches for Inkling (RadArchProbe::chain_pays with a drafter). Chained forms
  for its own kernels (R4dKernel in r4d_chain.h: one __device__ body, plain and r4dchain
  kernels) and for the shared rows of its visit (add, mul, sigmoid, kv_store, rmsnorm_quant_fp8,
  gemm_m2xfp4a8_decode, gemm_nt_f32, router_sigmoid_topk, moe_scatter, moe_gather,
  moe_gemm_m2xfp4): 2,430 of 2,553 dispatches chain. Eight greedy prompts, same bytes: 25.9 to
  25.1 ms a step, 119.8 to 123.7 tok/s; temperature 1 94.9 to 98.2. Swift and radiance-qwen-amd
  do not chain (checked at startup), so they run the unchanged plain forms; the Gemma 4 and
  Flash-Next deployments that do chain now also chain those shared rows, unmeasured here.
  Where a full eight-row verify pass goes with the gaps gone (ms, stamped, 22.5 total): experts
  9.9 (96 launches, bandwidth), m2xfp4 attention projections 3.0 (288 at 10.3 us; they
  overlapped before chaining and took 2.2), inkling_mix 2.4 (248 at 9.7 us against a 2.3 us
  floor for kernels this small), conv_tree 1.2 (192 at 6.2 us), about 1,500 floor-cost
  launches 3.5, attention and merge 0.9, lm head 0.8. The draft pass is another 3.0 ms (drafter
  GEMMs 1.2, tree score 0.9, lm head 0.8).
  Done: inkling_mix waited one memory round trip a column (eighteen in a row a lane); it now
  issues a lane's loads a batch at a time and is specialised on the entry count. Same bytes;
  9.7 to 3.5 us a call on the card (standalone: 11.5-18.4 to 4.8-6.0 us against a 4.1 us
  launch). With chaining: 23.4 ms a step, 132.4 tok/s greedy, 105.8 at temperature 1.
  Tried and reverted: conv_tree with every row's inputs loaded first (6.2 to 12.1 us a call;
  indexing the loaded rows by parent puts them in scratch memory, as slow as the cache reads).
  2026-11-22, further (all the same bytes on the eight greedy prompts; tok/s greedy / temp 1):
  chained dispatches the overlap analysis lets start early now wait only for what precedes the
  last ordered packet (core/device/aql.cpp; they had been serialised by chaining) 140.7 / 112.9;
  a visit's K/V path on the second lane (the card takes launches from two queues at once:
  standalone 4.1 us a launch on one stream, 2.0 us overall on two, worse on four) 144.7;
  the DSpark tree scores a shortlist of 4,096 tokens a depth instead of the whole 103 MB
  folded table for every node (tree_short; 1402 against 1409 accepted of 2048) 148.6 / 119.1;
  merge_attention's loads in batches 149.9 / 120.4. Step 20.7 ms at 4.6 drafted rows; it fits
  about 15 ms + 1.4 ms a drafted row, and the floor sweep is flat from 0.2 to 0.5.
  Checked and dropped: (a) the host is not in the way: phase timers give collect 19.3,
  draft 3.3, everything else 0.3 ms, and issuing the next step ahead (draft-ngram-first off)
  gains nothing; (b) quantisation is not costing acceptance: SGLang's own figures assume 3.5
  tokens a step for this drafter, ours is 3.1-3.4; (c) more overlap among small launches gains
  nothing (1,070 against 742 unordered: the per-dispatch cost, about 2.2 us, is serial a
  queue); (d) the expert kernel is at bandwidth (about 20 unique experts at 2.5 rows, 30 at
  5.6; its 4,644 mostly empty blocks cost 2.6 us a launch); (e) a global layer's attention at
  11.5k keys is at bandwidth (about 105 us for 47 MB), and 128 stripes instead of 32 did not
  help.
  Long context (the 11.5k-token coding prompt, production settings with prompt lookup):
  greedy 190-270 tok/s (lookup lands 5.9-7.2 tokens a step); temperature 1 97-129 tok/s at
  23.6-25.7 ms a step (2.8-4.0 tokens a step, lookup almost never selected).
  Where a verify pass goes now (ms, stamped, 19.4 at the serving floor): experts 9.9
  (bandwidth), attention projections 1.5, conv_tree 1.0, controller GEMMs 1.0, attention 0.8,
  lm head 0.7, about 2,300 other launches 4.5. The draft pass is about 2.2 ms (drafter layers
  1.05 at bf16 bandwidth, lm head 0.78).
  Long context under the manager (2026-11-22): decode stalled 0.3-0.5 s at a time parking idle
  KV to host for the scheduler's reserve; all but about 6 ms of each park was pinning a
  host-store segment on the fly (core/mempress/x_kv.cpp notes 0.1-0.4 s a 64 MiB segment on a
  host short of free memory). A hand-started worker ran the handoff's coding benchmark at
  25.0 ms a step, the managed one at 30.6. mem-host-store-pool = on for Inkling (Swift had it):
  parks take 11-25 ms. The handoff's benchmarks on the managed worker, 512 tokens, chat,
  cached prefix (tok/s, tokens a step): coding 11.5k prompt, greedy, no reasoning, neural
  drafts only 167.3, 3.84 (handoff 103.3, 3.45; before the pool 125.6); the same at the served
  defaults (temperature 1, high reasoning, lookup on) 116.1, 2.45; reasoning 10.9k prompt
  greedy 112.8, 2.29 (handoff 72.5, 2.82); defaults 105.8, 2.16.
  Next, in order: fuse runs of small launches on the critical path after the attention (merge,
  gate, quantise; conv, add, mix, norm; situ, quantise; gather, copy, conv, add) and the
  controller chain, each worth about 0.3 ms; conv_tree's parent walk (a per-pass ancestor
  table; 0.5 ms); the drafter's MLP weights at 8 bits (gemm_fp8a16_nt_m1 reads bf16 rows at
  M <= 8; 0.4 ms); the engine's aql_copy16 blits still break the chain.
  2026-11-22, later (eight greedy prompts, same bytes throughout; ms a step, tok/s). What a
  launch costs is the packet processor, not the kernel: a queue takes about one launch every
  3.6 us however small (three in a burst, then a pause), two queues about 1.8 us between them,
  and a chained kernel hands on to the next in 2-3 us. A feedback visit was 68 launches and
  about 225 us outside the experts' 220. Done: small copies within the card chain
  (r4dchain_aql_copy16/2d16; the routing histogram's blit had kept its barrier bit and put one
  on the kernel behind it) 20.91 to 20.60; situ and its quantiser in one launch
  (situ_quant_fp8; situ had taken the plain form over the routed rows) 20.45; the input sites'
  runs as one op (inkling_front: mix, the cross-pass controller, the norm and quantiser; one
  launch a site without the controller, four with it, the key and value sites together;
  2,553 to 2,014 dispatches a pass) 19.92, 155.5. A first inkling_front ran a site's whole
  run in one block a row and took 20 us: a row then pays for a whole WMMA tile on the two
  SIMDs of its compute unit, so the controller's projections stay tiles over all the rows.
  Where a feedback visit goes now (stamped, us): the tail after the experts (gather, copy,
  conv, add) 18; the lane join before the key/value path 5 and the one before the attention
  9; inkling_front 17 a lane; the five m2xfp4 projections 25-30 (bandwidth) and the out
  projection 12 alone (its latency, not bandwidth: worth a look); the run from the attention
  to the experts 53 in 16 launches; experts 216.
  Tried, not landed: the lane joins as a chained kernel on the waiting queue instead of an
  event's two barrier packets (experiments/inkling-kernels/chain-join.patch, about 5 us a
  join to gain). It deadlocks the card. With the join in a kernel the waiting lane's kernels
  are launched at once and wait on the card, a few blocks on every compute unit, for the
  other lane's whole stretch; a 1024-thread workgroup needs a compute unit to itself and is
  never placed (a 3-row verify pass stopped with the next layer's input norm unlaunched).
  The dispatch behind the join must keep its barrier bit; that version is in the patch,
  unmeasured, because killing the hung workers left the card not scheduling any new queue
  (a fresh process's first barrier packet is never consumed; standalone HIP programs hang
  too) and it needs a reset from the host. Do not kill a worker whose kernels spin on the
  card and start another: stop, and have the card reset.
  2026-11-22, after the card's reset (same eight prompts, same bytes; unstamped ms a step,
  tok/s): 19.70, 157.3 to 18.82, 164.6; the managed worker 18.89, 164.0; 2,014 to 1,494
  launches a pass. Done: a pass of up to 16 rows on ONE lane (RADIANCE_INKLING_LANES), its
  independent launches issued adjacent so the overlap analysis lets them run together (fronts,
  then the key, value, query, relative and gate projections, then the convolutions and clips);
  the query's and relative term's clips as one launch; the attention's merge, gate and
  quantiser in its epilogue; the residual add inside the convolution; the MLP site through
  inkling_front (MoeFP8::step's `normed`); the key's clip, the value's norm and the KV store
  as one launch (inkling_kv_finish); the feedback controllers a stage across the attention's
  sites (inkling_front's `stage`). RADIANCE_INKLING_FUSE's bits select each.
  At temperature 1 (the served default; eight prompts x seeds 1,2,3, same bytes at each seed,
  2.26 tokens a step): 18.22 to 17.47 ms a step, 124.0 to 129.4 tok/s, about 4% for this
  stretch, not the greedy figure. The target is judged here: not reached yet. Two of four
  runs of the previous two-lane path read 21.2 and 21.9 ms (the join's slow mode, unconfirmed).
  2026-11-22, later, judged at temperature 1: 17.47 to 16.7 ms a step (135.6 tok/s on the
  managed worker; greedy 18.1 ms, 171 tok/s), same bytes; 8.5% of the stretch's 18.22, 1.6%
  short of the 10%. All of it from the routed experts' kernel: an unstaged M2XFP4 form whose
  lanes load their own WMMA fragments (no LDS tile, no barrier in the K loop), and in the
  staged one LDS-only barriers, row pitches in registers, scales read once a 128. At few rows
  a kernel is bound by its instruction count, not bytes or loads in flight. Tried and dropped,
  each measured: split-K counts either way, wider stages, deeper prefetch, a compact expert
  grid, a grouped projection launch, the fused sigmoid router, sink-first order, the same
  unstaged form for the projections (byte-identical, 0.5% slower; m2d-direct1.patch). The
  handoff, with the next steps in order, is experiments/inkling-kernels/HANDOFF.md; the card's 2026-11-23: Inkling's context raised to 262,144; INT4 measured (experts 6-13% speed-only, drafter loses no acceptance at 4 bits): done the same day: `gemm_int4`, production on the int4 drafter archive (16.90 -> 16.02 ms a step at temperature 1, usecase-bench 26/26). Open: the target's scores on int4 (`radiance.head_int4`, faster, one greedy reasoning loop seen).
  facts are docs/R9700.md.
  Findings. (1) Lane joins are fragile: the packet processor takes 5 us to notice an event
  at best and about 40 us in a mode that most runs fell into once the MLP site was fused (all
  three ordered packets a visit, 23.3 ms a step against 19.5; it could flip to the fast mode
  mid-run; never seen with the unfused MLP site in seven runs). Unexplained. One lane has no
  joins. (2) An op issued with fewer operands than its schema lists is opaque to the overlap
  analysis and ordered on both sides (core/runtime/issue.cpp, haz_note): pad with RAD_NONE.
  (3) Removing a launch is worth about 2 us only where it shortens the dependency chain:
  pairing the two convolutions, and the fused sigmoid router with a chained form, changed
  nothing measurable (both reverted). (4) Launches stall while the card's wave slots are held
  by chained kernels waiting in their prologue (a visit's 1024-thread front kernels and clips
  hold most of the 2,048); the next launch starts when one finishes. (5) More split-K
  workgroups for the projections (fill 96 to 300 at M <= 16) is not faster and changes bytes.
  (6) Timings need the card to itself: Krea2 jobs beside the run gave 22 to 31 ms a step.
  Where a feedback visit goes now (stamped, us, 384): tail (gather, routing copy, conv) 11;
  fronts 23; the five projections and the sink 32 (the query and gate projections take about
  20 each from launch, not bandwidth); convs, clips and the store 11; attention and its
  epilogue 6; out projection 14; conv 7; MLP front 13; router, selection, sort 11; experts 255.
  Next: why a 2304 x 2304 m2xfp4 projection takes 14 to 20 us at eight rows (three of them on
  the path a visit, about 10% of it); the routing histogram's copy (a launch no op owns, so
  ordered both sides: have the sort write the core's row); front kernels that hold fewer
  wave slots while they wait; the join's slow mode, before any two-lane work returns.
  Not mine, seen failing: shipped_plugins_test expects no (esrgan, '') key since 3cfd8ecb.
  Draft vocabulary shortlist (agent patch, branch worktree-agent-a802eeef3ac0b38ad, commit
  6d2fcf41, unbuilt and unmeasured on the card): estimated to save about 1.7 ms a step at 32k
  tokens and to lose 5-7% of accepted drafts, so about break-even; not merged. Token ids are
  not frequency ordered (space-prefixed words sit at 149859-199997), so it needs an id list,
  and most misses are identifiers copied from the prompt.
- [x] m2xfp4 scale search on the card (2026-11-21): rad-convert --gpus 0 runs it in
  libquant/lq_m2xfp_gpu.hip, the host's bytes (quant_m2xfp_gpu_test_card). The Inkling conversion
  wrote 11.1 GB in 40 s with it; on the host it took 42 minutes for 15.1 GB. Not checked: a
  whole archive converted both ways compared byte for byte (no disk for a second copy).
- [ ] Parked idea (2026-11-21, user): a planner-level fusion pass in place of hand-fusing every new
  model. Its premise (launch overhead) did not hold on Inkling: see the finding above before
  spending time on it; it needs a model where launch count is shown to cost unprofiled time. The arch's declared op list is the input; fuse runs of row-wise ops and generate one
  kernel a run. Explore reusing tinygrad first (long-standing AMD support). It is Python that
  emits C-style kernel source, so not linkable as a library: the candidates are running it offline
  as a build-time kernel generator, or borrowing its fusion design. Unchecked: whether HIP's
  runtime compiler works on this ROCm. Use the hand-fused Inkling kernels as the reference.
  Smallest demo (user, 2026-11-21): one fusable chain from a model that already runs here (an
  Inkling layer visit's mix, control, norm, quantize run), written in tinygrad, its emitted AMD
  kernel compared with the hand-fused one for equal output and launch time. No engine changes.
- [x] Staged-resolution denoising and local decode for Krea2 (2026-11-20, user-authorised
  exclusive GPU; radiance-manager was stopped for the runs). docs/IMAGE_STAGES.md has the
  measurements. A plain 2048x2048 krea2 request went from 43.3 s to 21.4 s: the opening steps run
  at 512, 768, 1024, 1536 and four at 2048 (`image-gen-stages` in [model:krea2], `stages` a
  request; core/gen/latent_stage.h), and text to image decodes on the card (`image-decode = local`,
  0.64 s against the Mac's 9 s, no extra arena at any level; the container is
  models/krea2/krea2-edit-vae.rad, made by scripts/add-vae-decoder.py and build/bin/rad-add).
  Findings: detail comes from the full-size steps (four of eight matches the unstaged picture, two
  is clean but softer); a late 4x jump hatches, a ramp of <= 2x a step does not; re-noising above
  the scheduled sigma breaks the picture. Open: the same for kroma (its containers have no decoder
  yet), non-square sizes and LoRA stacks compared by eye, and the user's own look at
  results/staged-resolution/ (499 MB, not in git). Krea2 Lab trees made before the model line
  changed pin the old container. 2026-11-21: the user turned the default plan off, then
  back on for 2048x2048 and larger, then off again: the user found the staged pictures
  substantially worse in real use (LoRA stacks; the comparison was no-LoRA only). Open: what
  makes 2048x2048 faster without that loss. Kroma and Qwen -hi IDs are
  unstaged: the driver stages Krea text to image only.
- [x] A request whose LoRA stack needs a slot that running requests hold now waits for it (up to
  600 s) instead of 503 "all 1 adapter slots are held" (2026-11-22, core/engine_lora.cpp).
  Checked on krea2: three overlapping requests with different stacks all answered, in order.
- [x] A lora.conf edit refused for a missing LoRA file stayed refused after the file arrived: the
  generate mode kept the old stacks until lora.conf changed again (2026-11-22). A refused read is
  now retried at every look (core/gen/lora_profiles.cpp). A LoRA with full LoKr modules that was
  not in lora.conf when the worker started still needs a worker restart ("not present in the
  declared adapter inventory").
- [x] A lora.conf edit that cannot be served now stops the engine by default (`lora-conf-errors =
  exit`; `keep` is the old warn-and-serve-the-last-good-set). The next start fails with the reason
  in the log until the file is fixed (2026-11-22, checked on krea2).
- [ ] The 503 a client gets for a failed start says "the reason is said above the startup report"
  and not the reason itself (here: which LoRA file is missing).
- [x] Krea2 LoRA audit (2026-11-23, code review plus GPU fast/exact renders): scaling, key coverage,
  stacking and modes are correct; the pictures changed because the stacks did (Realism 1.2 gone from
  the character stacks, strengths edited, identity-edit LoRA out of the default).
- [ ] From that audit, open: (a) lora-fast runs a LoKr's W2 at 4 bits (MXFP4, about 11% noise on the
  delta; Realism differs visibly from the exact path, which is 2.5x slower at 1024x1024); (b) the log
  says "exact full-LoKr modules" on the MXFP4 path (core/engine_lora.cpp:670); (c) a slot key and the
  open-file cache carry no file identity, so a LoRA replaced under the same name serves the old bytes
  until the worker restarts; (d) the state park does not keep lora.slot_rows (wrong adapters after a
  park once max-loras > 1); (e) gen_lora_compose discards pack_modules' absent list; (f) no test of
  fast against exact end to end, of krea2_lora_gemm_pack, or of the park keep list.
- [x] Configuration is only at the root: radiance.conf, lora.conf, routes.toml (was
  deploy/manager/routes.toml). The per-model adapter JSONs (deploy/macpro/*-native-adapters.json,
  `image-aux-config`) became [model:NAME] keys: image-encoder-url, image-vae-url, image-vae-sha256,
  lora-profile, image-edit-lora, image-edit-lora-profile, image-edit-reference (2026-11-22).
- [x] Removed the unused deploy/radiance-update/ (its Glimmer input manifest is now
  models/glimmer/inputs.json), scripts/build-radiance-update.py and the standalone
  radiance-swift*.service units (2026-11-22). compose/ kept by decision.
- [ ] Still there, unused by the manager: deploy/swift-abliterated.conf with
  scripts/serve-swift-abliterated.sh, and the disabled radiance-swift*.service copies in
  /etc/systemd/system.
- [x] krea2 LoRA routes gone from /v1/models (2026-11-22): the user deleted the realism and darkbrush
  LoRA files, every character stack named realism, so the manager left all their routes out.
  lora.conf no longer names either; profiles realism and darkbrush removed; stacks are now
  character 1.0 + openkrea2 0.8. The two dangling links in models/loras removed.
- [x] krea2 could not start while radiance-inkling-2-mini was loaded (2026-11-21, 503 "startup
  stopped: out of memory"). The manager granted the startup claim from sysfs free VRAM, but an
  engine's allocations are refused on the driver's figure (AMDKFD_IOC_AVAILABLE_MEMORY), about
  1.9 GiB lower. Fixed: the arbiter's free VRAM is the lesser of the two (`arbiter::vram`,
  `driver_available`). Checked: Inkling, then Swift, then krea2 all start and answer.
- [x] MOSS-Image in the engine at M2XFP4 (2026-11-21): model `moss`, arch/mossimage, container
  models/moss-image-sft/moss-image-sft-m2xfp4.rad (3.10 GiB; the bf16 one is 9.47 GiB beside it).
  Converted from OpenMOSS-Team/MOSS-Image-SFT with `rad-convert models/moss-image-sft --arch
  mossimage --recipe arch/mossimage/m2xfp4.recipe` (7 m 45 s); the directory needs tokenizer/ and
  a stub text_encoder/ (config.json with the DiT's dimensions and an empty model.safetensors) so
  the container carries typed dimensions. Measured: 1024x1024, 50 steps, guidance 3: 38 s at
  M2XFP4 (denoise 34.7 s, text encoder at the Mac 0.7-0.9 s for both prompts, VAE at the Mac
  2.5 s), 57.6 s at bf16 (denoise 52.0 s). 512x512, 20 steps: 7.6 s. Core changes: rope layout
  style 2 (centred planes), the Krea external path takes 128-value tokens and one 4096-wide
  state (core/gen/moss_aux), `max-num-seqs = 2` for the guided step (with 1 a guided request
  waits forever with no error: worth a refusal). Open: the text encoder and the VAE are still the
  Mac's (the VAE weights are in the source directory; no FLUX.2 decoder in the engine yet); the
  sigma schedule is the engine's (ends at 1/steps before the shift, the reference's ends near
  0.005); the two text blocks stay bf16 (about 450 MiB); no LoRA names; no parity run against
  pipeline_moss_image.py; chan_affine holds 64 channels, so the latent goes to the VAE service
  as it is.
- [x] krea2 decodes with the plain Qwen-Image (Wan 2.1) VAE (2026-11-21, user's choice after
  results/eye-artifacts: same latent, the 2x upscaling decoder draws scratchy lashes and ink-like
  iris strokes on small faces, the plain one is soft but natural). Container
  models/krea2/krea2-edit-vae1x.rad; pictures are now the requested size, not twice it. Kroma
  still has the 2x decoder appended (not asked).
- [x] Size shortcut IDs (2026-11-21): NAME-lo (512x512) and NAME-hi (2048x2048; qwen-image-hi is
  1536x1536, its limit) for krea2, kroma, kroma-031 and qwen-image in deploy/manager/routes.toml;
  they replace the client's size. Every krea2 LoRA profile ID has both too (krea2-PROFILE-lo/-hi,
  one for-each entry each), and the file keeps all -lo in one group and all -hi in the next so
  /v1/models lists them together. -mid added the same day (1536x1536; 1024x1024 for qwen-image), between the two groups. Final form (user, 2026-11-21): IDs NAME-mid and NAME-hi only (the 512x512 tier was dropped as unworkable), display names end in "mid"/"high" instead of the pixel count. Not made for the edit IDs.
- [x] Local VAE for the other image models and `stages` in the MCP tool (2026-11-20, late).
  kroma, kroma-031, qwen-image (decode and, for qwen-edit, reference encode) and the krea2
  identity edit's decode run on the card; the Qwen 2.1 VAE and the upscale2x decoder were appended
  to the containers in place (`*.pre-append` beside each). Decode 0.1-0.6 s against 2-10 s at the
  Mac, pictures equal by PSNR. Open: Qwen's local VAE commits more arena per request than its
  denoising (3.16 GiB against 1.28 GiB at 1536x1536; the user keeps it on as it is, 2026-11-20;
  no VAE decoder is banded on one rank, see docs/IMAGE_STAGES.md "Which decoders are banded"); the identity
  edit's reference encode and Kroma enhancement still use the Mac's VAE.
- [x] GPU upscalers (2026-11-19), live since 17:50: esrgan-4x, realesrgan-x4plus, ultrasharp-4x on
  /v1/images/edits (one picture up to 1 MP, 4x out; 512 -> 2048 in 1.34 s warm, ~400 MiB VRAM each).
  Commits da68e931, 2702a010, 3cfd8ecb, 92261df7. Going live needed a manager restart: the running
  manager predated `routes` in [manager] and refused reloads since 03:25. The user compares the three
  per workload. Open: the host CPU caps all-core AVX2 at ~0.75 GHz (cause to read on the PVE host).
- [ ] Krea2 LoRA stack switch, what is left after SIMD (2026-11-18): a switch is 1.9-2.1 s
  (default) / 3.3 s (+Realism), was 6.8 / 8.2 s. Remaining: compose 0.65 s, pack 0.33 s, encode +
  upload 0.95-1.1 s (pageable copies of 2.9 GiB), Realism's W2 MXFP4 encode 1.3 s. Candidates:
  pinned staging for the upload, an AVX2 mxfp4_encode (sequenced in "Host SIMD").
  Optional; ask before starting.
- [ ] Host SIMD (2026-11-18/19). Done: util/simd.h's exact host loops (load conversion,
  Krea/Qwen conditioning, rebalance, decoded pixels, both resizes, kvsave single hash);
  `resize-fma = on` by default; the build targets the host CPU (RAD_HOST_ARCH=native, contraction
  left at GCC's fast default; reference-matching code and tests pin it off); simd.cpp slimmed to
  plain loops built -O3 with intrinsics only for f16 widening, absmax, e4m3 and the u8 clamp (same
  speed memory-bound; krea2 renders identical). Next, when the user picks them: the LoRA compose's
  matrix loops (now vectorised and fused by the compiler; measure the switch and an image), and
  precision-lowering shortcuts each behind an experimental flag for the user to judge. Last, once
  the user is satisfied with those: an exact AVX2 mxfp4_encode on its own, without a flag.
- (image-variation sampling/quality checks are delegated to the user below)

Waiting on the user
- (none)

Open, high priority
- [ ] Reconciliation accepted by the owner on 2026-12-03: the work moved to /opt/radman (upstream
  2.4.1 as a submodule, patches, plugins, gateway; its docs/DECISIONS.md is the log). The
  radiance-manager service is stopped on the owner's word; models/ is a symlink to /opt/models.
  This tree is the rollback (`systemctl start radiance-manager`) and the source to port from.
  State 2026-12-04: /opt/radman serves all eleven models (Swift with Pi, Inkling with no-filter;
  Glimmer was dropped by the owner; krea2, kroma, kroma-031, moss, qwen-image, three upscalers) from one engine (upstream
  2.4.1 + 20 patches + two plugins) through its gateway in test runs (its docs/SPIKE.md). Open
  there: install and start `radman.service` on :8000 (needs the owner: the install was refused to
  the agent); krea2-hq; the hot cache (KV across a restart); patch 0050 into the series; the
  failed load under warm-up (warm-up is off); krea2 identity-edit speed. Not served: kroma's 2x
  output, `variations`, `stages`, the Krea 2 Lab, the dual sampler.
- [ ] Complete a matched-turn TTFT breakdown after RAM-first parking: recent weight restores
  cost 0.284–1.495 s and sometimes read 1.52–3.99 GiB from disk after RAM growth refusal; KV reuse
  still occurs, but several requests re-prefill thousands of tokens. Comparable payloads and
  separate upload/admission/weight/KV/snapshot/prefill timings are needed. The multi-minute HTTP
  hang was a separate connection issue (fixed below); cache policy has not been rolled back.
- [ ] User-run image-variation qualification: compare `variations` and `branch_at_percent`
  across Krea/Qwen/Kroma generation and edits. Implementation is built and deployed; no sampling,
  quality or speed validation claimed. User explicitly took over testing on 2026-11-16.
- [ ] Follow up the incomplete Astra memory audit: queued claims capture PID/deadline after
  the arbitration lock; real image admission precedes LoRA acquire, unlike the fake pre-admission
  model; snapshot exit guards may race new HTTP admission. Source-checked leads, reproductions
  pending; final Astra response blocked by hardware-key authentication. See
  docs/audits/2026-11-16-astra-memory-audit-interim.md.
- [ ] Swift snapshot follow-ups: measure the per-prompt cost (181 MiB copy and one extra
  short step); an engine-level host test at Swift geometry still fails on an unresolved
  gated_quant op at the tiny shape. Production deployment and API qualification are complete
  (see Done); these are separate follow-ups.
- [ ] Host investigation (separate from completed KV fixes): pool chunks have almost no huge pages: within_size is not
  refusing them (fallocate on an empty memfd tries 2 MiB folios too); host RAM is too fragmented
  (thp_file_fallback 996 of 1024 for 2 GiB) and compaction fails host-wide (compact_fail 3.29 M
  against 153 k successes). A MADV_HUGEPAGE populate got 30 of 1024 at 0.5 GiB/s (fallocate
  11.9), so it was reverted (d02fb631, fb259f10). Needs a host-level decision (hugetlbfs reserved
  at boot, or proactive compaction on the PVE host). /proc/meminfo here is LXCFS's: ShmemHugePages
  always reads 0; use /proc/vmstat or smaps.
- [ ] krea2 restore refused by the card once (12:24): out of memory, re-claimed and finished,
  but 4 arbitration rounds and 27 s to prepare the render. Not investigated.
- [ ] S8 (memory hog down to the reserve): never run, so the OOM fixes are unproven under a
  deliberate squeeze.
- [ ] Watch the pool grow/take-back cycle longer after 435c310e (9 growths and 5 chunks
  released in 40 min seen, against 40 growths and 11 whole-set take-backs in 50 min before).

Open, medium priority
- [ ] Research opportunity: inspect early predicted-clean image previews for pose/composition,
  reject poor seeds and continue promising ones. User observed similar composition after a
  roughly 20% split; this is an observation, not a qualified threshold. Existing preview x0 and
  cancellation paths could support it. Related primary research: https://www.vision.caltech.edu/psp/.
- [ ] Strengthen the tests the mutation review (`docs/audits/2026-11-16-mutation-review.md`) found
  weak: land its pool `make_room` test (branch `mutation-review`, 79ecd5df); the CPU-budget test
  passes a constant x4; the unread-option scan counts any same-named field as read (`step`); the
  KV-identity test misses `draft_window`, `draft_ngram_max`, `calib_*`; S7 misses two of its three
  manager changes; MCP seed bound and MCP-Protocol-Version check untested; the FSM "catches a
  violation" case fires only I3 and tests the harness's copy of the park glue, not engine_mem.cpp.
- [ ] Tests that reach the engine itself: `stopsig::SaveScope` in `Engine::serve` (no save budget
  means no bound), the `owner_pid = getppid()` / imported-bytes accounting, and that
  `Engine::mem_kv_identity` uses the new key. A scheduler case with a 2048-token drafter window
  and a short follow-up (would have caught the turn-snapshot miss on Swift).
- [ ] Decide: test hooks in production binaries (`RADIANCE_MANAGER_FAKE_HSA`,
  `rad_aql_test_fail_flush_alloc`); MCP media served before the key check (random 256-bit URLs,
  by design today).
- [ ] Phase 3f: the manager runs park/restore copies (HSA IPC signals, its own SDMA
  queue) and owns their calibration, the host budget, `mem-activate-hold-ms`, slack/unpark
  timers (MANAGER.md §12.1, end of §14).
- [ ] 3d: a save at stop copies entries already in the pool (C53); adopted saves give
  way under pressure only by being dropped (C33).
- [ ] Intermittent manager e2e failures: `a_crashed_manager_takes_its_workers_down_*`
  (about 1 in 10; the fake worker installs its SIGTERM handler late) and
  `after_a_relink_a_park_*` (about 2 in 16; re-measure after 9305a490).
- [ ] Stage 4 carry-overs (C31): undo parks before a stop; pin prewarm outside Swift.
- [ ] FSM property test covers the agent and weights executor only, not the KV executor (C36).
- [ ] Hand-started engine (no `--manager-link`) never run as a real process on the card.
- [ ] O-9 turn-20 recall explanation never re-run at equal depth (C32).
- [ ] `max-num-batched-tokens` still 2048; the promised Swift prefill-chunk measurement (A6).
- [ ] Last-resort disk tier (C29): saved KV of a stopped model is dropped, not spilled
  (in line with "RAM first", but there is no last resort).
- [ ] Stage 8 (C30): chunk-affine KV allocator, per-layer restore pipelining,
  opportunistic unpark, router pre-notify, embedding unpin of a ParkedFull engine.
- [ ] S10 (6 h soak of mixed traffic): never run.

Open, low priority
- [ ] Env vars still read directly (B12): all-reduce cap, `RADIANCE_DRAFT_QTEMP`,
  calibration variables, `--draft-model`.
- [ ] Hard-coded waits in manager/engine; four `mem-*` options missing from
  radiance.conf (B13).
- [ ] Grafana: layer strip, event feed, claim queue, router view (C20).
- [ ] Host-only build (`-DRAD_WITH_HIP=OFF`) does not link (`rad_lora_delta_build_launch`).
- [ ] `deploy/radiance-update/*.json` still name `--gpu-headroom-mib`.
- [ ] Swift `/v1/models` capability flags dropped at the llama-swap cut-over.
- [ ] Cosmetic: "kv tiers ... (2097152.00 TiB now, 4398046510976 entries ...)" prints an
  unbounded host store as a number.

Last, after everything else (user, 2026-11-16)
- [ ] Merge codeberg upstream `radiance 2.0.0` / `2.1.0` (Nov 14-15).

Done (2026-11-16; hashes are after the history rewrite)
- [x] Abandoned LLM/native HTTP requests cancel upstream work promptly, including before response
  headers. Added request-owned `CLAIM_REQUEST` in manager protocol 11; mirrored both sides and
  golden contract. Runtime restore/KV/LoRA claims expire when the last HTTP lease disappears,
  including while queued for the arbiter. HTTP-demand generations prevent later requests from
  reviving old claims; shared demand preserves the restore. Interruptible waits clear yields
  without waiting for the peer's inference to finish. A cancelled LoRA restore cannot fall back
  to CPU recomposition. Startup/preload claims remain independent; already-granted restore or
  GPU operations finish safely. Fixed the disconnect notification registration race too.
  New e2e tests cover active and queued cancellation plus surviving shared demand. Engine claim
  ownership, protocol/golden, image/HTTP and full Rust workspace tests passed. Whole build and
  coordinated manager/worker restart deployed protocol 11; final running hashes matched.
  A real Swift stream closed after its first token reported abort within 45 ms and zero active
  leases. No new image sampling run. Evidence: docs/audits/evidence/2026-11-16/request-cancellation/.
- [x] HTTP hang investigation: the stuck chat POST was queued unread at the manager, not active
  in Swift; an MCP POST was stranded too. Confirmed that a detached disconnect watcher could
  retain the socket after its HTTP handler ended. Watcher now has an abort-on-drop owner scoped
  to the connection; fake worker updated and connection errors logged. Regression requires EOF
  after handler cancellation, passes with fix and fails with cleanup removed. Entire Rust
  workspace passed; whole build, manager restart and Swift readiness/hash checks completed.
  Old orphaned requests require a client retry; the initial handler-exit trigger remains unknown.
  See docs/audits/2026-11-16-http-stall-and-ttft.md.
- [x] Optional related image variations added to both MCP tools and Radiance's OpenAI-compatible
  image generation/edit endpoints (custom extensions, not standard hosted OpenAI parameters).
  `variations` means total returned images including the original, 1–4; `branch_at_percent` means
  percentage of denoising steps shared, greater than 0 and less than 100, default 50. Rounded to
  whole steps, with at least one shared and one finishing step. Later splits aim for faster,
  closer variants. Native `n` stays 1: suffixes run serially in one lane with prompt/reference
  preparation reused. First image follows the normal trajectory; siblings use the shared clean
  estimate plus fresh seeded noise at the split sigma, retaining model-specific latent packing.
  Auxiliary Krea/Qwen/Kroma flow Euler paths supported; masks and dual samplers refused explicitly.
  Responses report prefix seed, actual split, effective percent and denoiser evaluations. A child
  seed alone cannot reproduce its image; repeat the full prefix-seed/count/percentage request.
  Example: four images, eight steps, 75% split means 14 denoising evaluations instead of 32;
  this is arithmetic, not a measured speedup. Added driver/count/validation/MCP forwarding
  regressions; built, but not executed after the user's instruction to handle testing themselves.
  Whole production build, manager restart, live MCP schema and worker readiness are the deployment
  checks. Live manager and Krea worker hashes match the latest full build. Receipts:
  docs/audits/evidence/2026-11-16/image-branching/. See docs/MCP.md for the API contract,
  limitations and primary research references.
- [x] RAM-first weight parking and cache policy (`c47caaed`), built and deployed together:
  production disables prepared base-weight disk layouts. Combined LoRA cache moved to
  `cache/lora` with a hard shared 15 GiB cap; a separate 15 GiB budget holds transient parked
  weights only when RAM is unavailable or reclaimed. Active copies are protected; they disappear
  after restore. Partial disk exhaustion rolls back reclaim and preserves all sole RAM copies.
  Manager drops pool chunks only after positive reclaim acknowledgement; 30 s deadline configured.
  Cleanup retained the default and Realism 0.3 combinations (12.20 GiB), removed 84.13 GiB of
  legacy layouts/combinations, and preserved original models/adapters and `kbench`.
  Host/config/cache tests and complete Rust workspace passed; seven GPU parking cases passed
  173 checks. Live Swift → Krea → Swift returned 200, exercised RAM-first parking followed by
  real host-pressure disk fallback, restored 69 groups with zero checksum mismatches and kept
  the deterministic answer identical. Report: docs/audits/2026-11-16-cache-parking-policy.md.
  Also isolated the 64-FD regression in its own test process so unrelated parallel tests cannot
  consume its deliberately tiny descriptor allowance.
- [x] Swift EMFILE startup: fixed child descriptor staging's hardcoded FD 1000 floor.
  A 35-chunk cache plus control socket exhausted the 24 slots below soft limit 1024.
  Sources now stage above the destination range, with temporary FDs closed after remapping.
  Four new fork/exec regression tests and all 128 Rust workspace tests pass; live manager
  restarted at its original 1024 limit and Swift served a real completion. Temporary
  higher limit was only a recovery measure. Report: docs/audits/2026-11-16-worker-fd-remap.md.
- [x] Krea2/Kroma dot-screen pattern (2026-11-19): a ~2.5 px oblique lattice in every picture, traced
  to the Qwen-Image VAE's decoder (the Wan 2.1 one has it too; stock ComfyUI output shows it, and the
  VAE alone puts it on pictures that never had it). Not the DiT, the engine, quantisation or LoRAs.
  Krea2, krea2-edit, Kroma and Kroma 0.3.1 now decode with the Wan 2.1 VAE upscale2x on the Mac
  (`2413554b...`). A finished picture is returned at the decoder's 2x size (768^2 asked, 1536^2
  returned, `size` in the response says so); previews, the lab's pictures, masked repaints and Kroma
  enhancement are resized to the requested size. Live generate, edit and Kroma renders checked:
  lattice gone, colours unchanged. Open: no way to ask for the 1x size; a 2048^2 request returns
  4096^2 (~42 s, and a PNG near the MCP's 32 MiB image limit); faint scattered peaks left in Kroma.
- [x] Optional Krea Euler → DPM++ 2M continuation, live as `krea2-dual` through MCP.
  Twelve dark-scene renders (two prompts × two seeds × three conditions) did not establish
  consistent grain reduction; ordinary Krea stays Euler. MCP split output and ordinary
  Euler both reproduce their native/pre-change PNGs byte for byte. Affected tests, GPU
  fixtures and CPU/reference agreement pass. Broad-suite attention emulator exceeds its
  aggregate timeout; all 202 unchanged numerical cases pass in 36 bounded row runs.
  Report: docs/audits/2026-11-16-krea-dual-sampler.md. Evidence archived, scratch removed.
- [x] Sol realism sweep: 24 renders, eight matched cases; 0.3 and off brighter in 8/8.
  Ordinary Krea generation now omits Realism; optional `krea2-realism` preset uses 0.3.
  MCP discovery and both live profile paths verified; PNGs match sweep byte for byte.
  Report: docs/audits/2026-11-16-krea-realism-sweep.md. Evidence archived and scratch removed.
- [x] Sol Krea-quality investigation: 12-render subset/stack matrix plus unfused-delta A/B
  and restored-cache controls. On one matched daylight prompt, default luma 0.5707 vs base
  0.6187 (-7.8%); Identity V2 alone 0.6191. Style+realism remains darker with unfused
  execution; cached-delta quantization did not explain the shift. Order/repeat/base-reset
  controls byte-identical; alpha/rank and full LoKr scaling match deployed metadata and
  local ComfyUI formulas. No confirmed stacking bug; actual offending example and matched
  historical ComfyUI parity remain untested. Original config restored exactly and cached
  output reproduced. Report/images: docs/audits/2026-11-16-krea-quality.md.
- [x] Main 389ce67b pushed to fork/main, whole-tree rebuilt, manager restarted; 124 Rust
  tests and four relevant C++ tests passed again. Swift identity matched twice, Krea V2 edit
  passed, running manager hash matched build/bin/radiance-manager, no pending arbitration.
  Receipts: docs/audits/evidence/2026-11-16/promotion-389ce67b/.
- [x] Completed scratch builds/test artifacts removed after archiving text receipts and the
  runnable overlap check: 5,727,660 KiB plus 126 /tmp test directories. Production build,
  models, runtime state, keys, media, coordination locks and unmerged work preserved.
  Both redundant worktrees and branches (kvsave-fix, turnsnap) removed after explicit
  approval. runtime/scratch and build/tmp are empty. Details:
  docs/audits/evidence/2026-11-16/cleanup.json.
- [x] Investigated the 17:20 Krea LoRA memory refusal (claim c-217841-4). A 6.10 GiB
  delta claim held arbitration while Swift's startup KV carve waited behind it. The old
  dependency detection could not see an unready worker without extents; manager HTTP counts
  also concealed idle engines waiting on pre-admission allocations. Fixed queue handoff for
  starting peers and reconciled fresh idle reports with pending claims. Pending HTTP work
  independently forbids exit; missing/busy reports remain conservative. Queued claims logged.
  Production validate_vram_plan now rejects unsafe park/exit plans before issuing any order.
  Regression failed before the fix; removing either fix also fails (intentional mutation logs,
  NOT current failures). Current full Rust workspace: 124 passed, zero failures. Covers 54
  activity states, pinned/working/absent extents, 3,000 generated fleets, six registry-order/
  claim-size interleavings repeated ten times (60 passes), busy/missing reports, stale epochs,
  zero-byte park replies, crashed claimants and client disconnects. Relevant C++ tests 4/4.
  Whole-tree build and manager restart complete. Three real cold Swift/Krea overlaps passed
  before the final gate; three more with the gate passed (edits 31.667/29.875/29.915 s),
  no claim refusals, no unsafe-plan rejection, exact Swift identity a3e484936d53d8e1 each time.
  The historical 120 s refusal is fixed; these are bounded regressions, not the unrun S8/S10
  stress/soak. Evidence: docs/audits/evidence/2026-11-16/memory-refusal/{workspace-final.log,repeat-*.log,
  final-live.log,final-live/overlap-*-journal.log}; deliberately failing evidence is explicitly
  named without-startup-handoff.log and without-idle-admission-parking.log.
- [x] Krea Identity Edit V2 replaces v1.2 in active adapter configs, default/edit profiles
  and call examples. Full rank-256 weights pinned to upstream f33b26291c640e8ec50b0da420bfee3c9a660daa,
  SHA256 c53843f9451963a6cb3c22dc4975205056b93a6575fb9347dd2bc6e055ef9877
  verified against upstream LFS. Source receipt: deploy/macpro/krea2-identity-v2-source.json.
  V2 uses BF16 log(2) reference attention bias, scene boost 1, 8 default edit steps.
  MCP reference-guided generation places the person beside the canvas; editing aligns it.
  Two-image calls retain aligned scene first, person second. Native API supports explicit
  reference_position=aligned|beside. Qwen's unified path is unchanged. The edit default
  profile is V2-only; generation's existing style stacks now contain V2 instead of v1.2.
  Radiance's old v1.2 symlink removed; external ComfyUI source weight is untouched.
  Whole-tree build and manager activation complete; Rust 115 tests pass, relevant C++ 7/7.
  Native V2 restage/portrait/composite renders and both MCP tools succeeded; MCP placement
  checked in durable jobs, generation output byte-identical to equivalent native request.
  Default generation stack and krea2-edit alias passed real inference too. Visually checked
  synthetic portrait, full-body restage and scene/person composite. Not an accuracy benchmark:
  v1.2 comparison failed admission (503, LoRA delta short 2.68 GiB) before cutover.
  Swift identity a3e484936d53d8e1 matched twice after cutover; final status: Swift and
  Krea ready, no in-flight/held requests, no restart pending.
  Retained text receipts: docs/audits/evidence/2026-11-16/krea-v2/.
- [x] MCP image sources: both tools accept returned references, HTTP(S) URLs, base64
  data URLs and explicit {base64,mime_type} objects, including mixed ordered lists.
  generate_image accepts optional references and uses the native image-conditioned route;
  schemas and initialize include direct-call guidance, examples and conditional defaults.
  Binary upload remains available for caller-local files. Bounded HTTP fetch, MIME checks,
  redirect validation and durable retry recovery are covered. Whole Rust workspace:
  114 tests pass; relevant C++ tests 4/4; whole-tree build and manager restart complete.
  Live MCP: Krea text generation, Qwen URL-conditioned generation (7.85 s), Krea base64
  object edit (9.77 s), Qwen data-URL edit (5.03 s); identical retries recover each job.
  Receipts: docs/audits/evidence/2026-11-16/mcp-input-{workspace-tests,final-tests,build,ctest,live}.log.
  At that checkpoint Krea was still on identity-edit v1.2; superseded by the V2 upgrade above.
- [x] Intervention: Swift turn-snapshot fix a9ebef81 deployed by whole-tree build and rolling
  restart. Prebuild mem/sched/config tests pass; production fast suite: 178 registered,
  3 skipped, zero failures (806 s). Three public-API conversations using baseline seeds
  2000-2002: six follow-ups cached 832-960 tokens (before: zero), TTFT 0.116-0.138 s
  (before: 0.373-0.409 s); four decode runs 90.8-97.5 tok/s. Swift identity
  a3e484936d53d8e1 matched twice before and twice after the teardown probe.
  Old-layout hot cache refused once as expected; new-layout saves adopted successfully.
  Krea2 768x768 render returned a valid PNG (848424 bytes) in 23.19 s; Swift identity
  matched again afterwards. Post-adopt conversation cached 832/1024/1024 tokens,
  TTFT 0.168/0.115/0.061 s. Final API status: Swift and krea2 ready, no held/in-flight
  work, rolling_restart=false.
- [x] Exit-delay re-check: teardown-probe.sh ran with strace at 15:19 UTC. Hot-cache save
  1.73 GiB / 7 chunks in 328 ms; save log to worker exit 0.578 s, stop API 1.01 s.
  No slow non-futex syscall over 50 ms reported. Adopt on next start 11.6 ms.
  The suspected 4-8 s delay did not reproduce; reopen only with a new trace.
  Receipts: docs/audits/evidence/2026-11-16/intervention-logs/ and
  docs/audits/evidence/2026-11-16/fix-audit/teardown-strace.151931.

- [x] Directory KV save adopt was quadratic: the hole check (86e806e9) did SEEK_HOLE from each
  record, walking a tmpfs file to its end each time. One extent walk now; the adopt line has a
  breakdown (ba042391). Live 14:44: 3.10 GiB from /dev/shm adopted in 32.0 ms (hole scan 31.4 ms),
  against 42885 ms at 13:12. Test 7131.6 ms -> 7.0 ms.
- [x] A save the pool's free chunks could not hold was refused; the pool now grows for it within
  max and host room (c4d74cfa, e2e test). Live 14:44: "13 chunks (3.25 GiB) for a save of 3.10 GiB".
  Deployed 14:44 with fast tier 178/178; Swift identity a3e484936d53d8e1 True x2; krea2 render 200.
- [x] Container restarted (13:44): memlock unlimited for PID 1 and the manager (was 8 MiB); manager
  came back by itself; Swift identity `a3e484936d53d8e1` unchanged; 1 memlock line this boot.
- [x] Adversarial mutation review of every 2026-11-16 fix and the MCP code: every fix's test fails
  without it; weaknesses listed above. 9999373d.
- [x] llama-swap retired: tree, unit, scripts, rollback and catalog tests gone; router tests
  ported to the manager; capacity, recall and LoRA-profile scripts read the manager
  (7a82a20b, 50743336, 065a3943).
- [x] MCP hosted in the manager as a Rust crate (29a07653); tests pass; live endpoint, a real
  krea2 render, idempotent retry and media download verified.
- [x] Manager contract (E45) golden-tested from both sides; bind failure signalled by exit
  status 98 (a65bf6fa).
- [x] "cannot bind 18608": the manager's own tests listened on the workers' ports (9305a490).
- [x] Shared board retired; engine-side arbiter and ladder deleted; 19 thresholds under
  `[manager]`; hand-started engine runs alone (dcc81689, 37972998).
- [x] Stage 4b: GpuLease, `memory_control`, reconcile thread, `/admin/memory`, lease flags,
  shadow plans deleted; removed options refused by name (e001b840).
- [x] 3e ledger key (E54) fixed and proven live after a relink; Swift back on manager VRAM
  blocks (fab78416, c9a37a43, c2f0dcf2).
- [x] A second stop no longer kills the exit save; a used-up save is not adopted (C32, 86e806e9).
- [x] A failed VRAM flush releases nothing and is retried (90b8649c).
- [x] Pool reclaim order, growth margin and hold, safe built-in defaults (435c310e).
- [x] VRAM accounting counts the manager's blocks once (-15 GiB error) (241c8f11).
- [x] Dead manager link holds a worker to its own budget (b3d7fcac); `/admin` refused in every
  spelling (8a742583).
- [x] mlock refusal logged once; registered-memory teardown measured (f7011aca).
- [x] Turn snapshots in a ring (A8, 70acb3f0); see the open item for Swift.
- [x] Six unread options removed, every option must be read (bb1e812b); KV save identity covers
  every KV-changing option (077a99c3).
- [x] Tests: arch_test re-pinned (cc25a5c4), avx_check exemptions by name (fc31abbf), CPU budget
  follows host load (00d476d6).
- [x] tmpfiles 2-day cleanup (888437fb); calibration file to runtime/mem (2303b9f8); AGENTS.md,
  GUIDE.md and llama-swap-era docs rewritten; audits in docs/audits/.
- [x] Second board batch landed and deployed (12:56 UTC, with the safety fixes; fast tier
  178/178): metrics `rad_mem_*` and manager `/metrics` (7ffbbd5d), S7/S9 with the dead-claimer
  fix (15beb3c6), FSM property test (0db383cc), extent-table decision E56 (2d9f7503).
- [x] Git history rewritten (experiment results removed) and pushed to the private GitHub fork
  `jagtesh/radiance` (1aa41d4a); backup `/opt/radiance-backup-pre-rewrite-20261116.git`.
- [x] Exit-delay strace run on live Swift (13:12); found the slow adopt and the refused
  hot-cache save above; Swift warm and identical after.
