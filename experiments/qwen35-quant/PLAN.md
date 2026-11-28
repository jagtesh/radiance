# Plan: quantisation formats on the R9700 — what to serve, and how fast it can go

## Context

The fork serves MXFP4 and M2XFP4 (4.5 bpw) on hand-tuned fp8-WMMA kernels. Upstream (origin,
2.0+) dropped those for rotated int8 (IQ8R) and IQR-V4, claiming lower KL at every size and equal
or better speed. The fork already has IQR-V1..V4 kernels and recipes, but they are untuned
(`NOTUNE`) and upstream has kept improving theirs since the split (2026-11-12). Separately, GGUF is
the format the ecosystem ships (Unsloth, bartowski); the fork can read and re-quantise GGUF but has
no on-card kernel for any GGUF block type.

Questions this plan answers, with measurements on our card rather than claims:
1. Quality per byte: M2XFP4 / MXFP4 / IQ8R / IQR-V4 vs the GGUF quants people actually download.
2. Speed: decode and prefill per format, and whether upstream's int8/IQR-V4 kernels beat ours.
3. Headroom: fusions unique to the int8 / IQR path that nobody has.
4. Whether GGUF deserves on-card kernels (adapter at load + decode function in a shared GEMM).

Performance is the first criterion; quality is the second; convenience (ingesting community files
without re-quantising) is third.

## Facts established (2026-11-27)

- **Test model: `Qwen/Qwen3.5-4B` only** (your call, 2026-11-27): hidden 2560, FFN 9216, 32 layers
  (3x Gated DeltaNet + 1x gated attention, repeated), vocab 248,320, tied embeddings, MTP head,
  vision tower. Newest official small Qwen; no Qwen3.6/3.8 below 27B. Small enough to load,
  score and unload in minutes, and the same architecture as the 27B models we serve.
  Served by `arch/qwen35_bf16`, `arch/qwen35_fp8` (fp8, MXFP4, M2XFP4) and `arch/qwen35_w8a8`
  (IQ8R and all IQR forms) — all three declare 0.8B..27B support; none tried on these sizes yet.
- **Official Qwen quants for 4B: none** (FP8/GPTQ/AWQ only from 27B up).
- **Unsloth**: `unsloth/Qwen3.5-4B-GGUF`, **Dynamic 2.0**.
  Dynamic 3.0/3.1 exists but only for Qwen3.8-27B, DeepSeek-V4.1-Flash and Qwen3.8-Flash-Next.
  The version is read from the model card header ("Unsloth Dynamic 2.0 / 3.1 …"). No MXFP4 file.
- **KL tooling exists in-engine**: `radiance --kld-record DIR --kld-corpus C.jsonl` (reference) and
  `--kld-ref DIR --kld-out R.json` (candidate); reports KL mean/median/p90/p95/p99/p99.9/max,
  top-1 agreement, PPL and PPL ratio, per corpus `source` (`core/kld.cpp`, docs/TOOLS.md "The KL
  mode"). `--kld-top N` stores a sparse reference. No corpus is checked in.
- **Industry standard** (llama.cpp `llama-perplexity --kl-divergence-base/--kl-divergence`,
  Unsloth): KL of the quant against the **BF16** model's distribution (FP16 vs BF16 differ by
  ~0.00003 mean KL — immaterial); report mean KLD, KLD p99/p99.9, "same top-p" %, PPL ratio.
  Wikitext-2 is the conventional corpus; Unsloth and the critics add chat/code and divergence on
  the model's own generations, because PPL alone hides flips.
- **GGUF in the fork**: `.gguf` readable (`core/text/gguf.cpp`), `rad-convert X.gguf` re-quantises,
  `libquant` `ggml` quantiser writes llama.cpp-identical codes for q4_0..q6_K, iq4_nl/xs, iq2/3/1;
  **no libr4d row serves any GGUF block type** (layouts accept group-128 grids only).
- **Fork int8/IQR rows**: `gemm_i8a8_*` (IQ8R), `gemm_iqr_nt_m64/_tiled/_gated`, `gemm_w8a8_*`,
  `logits_gemm_i8/_iqr/_vocab_iqr`, `embed_lookup_iqr`, the `*_had_quant_i8(g)` producers. All
  i8a8/IQR rows are `NOTUNE`. No `gemm_iq8r_*` (upstream's 256-group IQ8R rows).
- **Constraints**: 52 GB free on `/`; host RAM tight (~15 GB available with production up);
  timings need an idle card (no other engine working) and the `flock
  /tmp/radiance-gpu-experiments.lock`; `build/` is not rebuilt from a tree holding other
  sessions' uncommitted work; a full-vocab KL reference is 0.5 MB a position (248k x f16).

## Phase 0 — Setup (no production impact)

0. Copy this plan to `experiments/qwen35-quant/PLAN.md` (the tree's copy; progress tracked there
   and in TASKS.md).
1. Downloads to `models/qwen35-4b/`: BF16 safetensors (`Qwen/Qwen3.5-4B`), and from
   `unsloth/Qwen3.5-4B-GGUF`: BF16, Q8_0, UD-Q6_K_XL, UD-Q4_K_XL, Q4_K_M, IQ4_XS, IQ4_NL, Q4_0,
   UD-Q3_K_XL (~30 GB with the BF16 files, within the 52 GB free). Record each card's Dynamic
   version and file sha256 in `experiments/qwen35-quant/SOURCES.md`.
2. llama.cpp built with HIP for gfx1201 in `/opt/llama.cpp` (outside the repo, pinned commit),
   as the reference engine for GGUF quality and speed (`llama-perplexity`, `llama-bench`).
3. Corpus: **wikitext-2-raw test**, the standard (llama.cpp's `scripts/get-wikitext-2.sh`,
   used by llama.cpp's KL workflow and most published tables), cut into the same 512-token chunks
   for both engines, scoring the second half of each chunk as llama-perplexity does. No home-made
   sources (your call, 2026-11-27). Exported once as `corpus.jsonl` for the fork's KL mode
   (`prompt` = the chunk, `score_from` = 256) and as the raw text for llama.cpp.
4. Converted containers (`rad-convert`, new recipes `data/recipes/q35-4b-*.recipe` adapted from
   the `q38-27b-*` ones): bf16, fp8 block, MXFP4 rtn, M2XFP4, IQ8R (w8a8 fwht128, GPTQ), IQR-V4 at
   IQ4R-L / IQ4R / IQ3R-S / IQ6R. GPTQ/IQR need Hessians: record them with the reference run
   (`--calib-dir` beside `--kld-record`); V4's head classes via `tools/vhead.py`.

## Phase 1 — Baselines: quality and speed per format

Quality (every candidate scored against the same BF16 reference, sparse `--kld-top 256`):
- Fork formats: `radiance --kld-ref` per container (one prefill of the corpus each).
- GGUF formats: `llama-perplexity --kl-divergence` against llama.cpp's BF16 base on the same text.
- Cross-engine anchor: BF16-in-fork vs BF16-in-llama.cpp on a 2k-position subset (token ids
  checked identical) — the floor below which cross-engine KL differences mean nothing.
- Report per format: bpw (whole file, embedding and head included), KL mean / p99 / p99.9, top-1
  agreement, PPL ratio, per source.
- Outcome check on the finalists: `benchmarks/usecase-bench` at the served sampling, replies
  uncapped.

Speed (card idle, production workers stopped for the window — needs your go-ahead each time):
- Fork: decode ms/step at 1/4/8 streams, prefill tok/s at 512/2k/8k, TTFT, VRAM; plus a
  `libr4d/isa/trace.sh` + `tsum.sh` kernel trace of one decode and one prefill step per format.
- llama.cpp: `llama-bench` pp512/pp2048/tg128 for each GGUF (the speed a GGUF gets today).
- Deliverable: one table + a quality-vs-bytes and speed-vs-quality chart,
  `experiments/qwen35-quant/RESULTS.md`.

## Phase 2 — Upstream's int8 / IQR-V4 kernels vs ours

Already in the fork (before the split, no port needed): IQR-V4's GEMV with waves splitting K, the
barrier-free 16-token tile, `logits_gemm_vocab_iqr`, `embed_lookup_iqr`, `gemm_iqr_gated`. What
upstream added since lives mostly in squashed release commits (2.0.0 `ddcb9c69`, 2.2.0
`b6b8751c`, 2.3.0 `3b13fd32`; `e912b04f`, `a2f1a076`). No int8/IQR row needs a new `RadArgs`
field, and none needs the YAML / multi-model engine.

Port and A/B in this order (each standalone first, in `experiments/qwen35-quant/kernels/`, with
the dual-library harness at Qwen3.5-4B's shapes — gate_up 18432x2560, down 2560x9216, the
DeltaNet and attention projections, head 248320x2560 — at M = 1, 4, 8, 16, 32, 64, 512, 2048):

1. **IQR GEMM refinements** (`libr4d/r4d_gemm_iqr.hip`): chained forms, the `red16` 16-row GEMV
   reduction, 2–4 token tiles a block up to 64 tokens (upstream's comment: 6144x2560 at 32 tokens
   38.8 → 30.4 us, at 64 53.8 → 34.6). Do **not** port `1d94e416` (reverted in 2.2.0). Check
   whether the `kTrellisMad` table change alters stored layouts before taking it.
2. **int8 K-parallel tile** (`gemm_i8_kpar_kernel` in upstream `r4d_gemm_i8a8.hip`): M ≤ 16
   (≤ 64 when N < 8192), no split scratch, counters or barrier (upstream: 768x2560 at 16 tokens
   8.5 → 6.1 us, 512x2560 6.3 → 4.4). The fork's `gemm_i8a8_nt_m16` has only the narrow tile.
3. **`gemm_i8a8_multi_m16`**: up to five K-parallel GEMMs in one launch (a decode step's small
   projections).
4. **IQ8R at one scale a 256 of K**: `gemm_iq8r_nt_m16` / `_tiled`, the five `*_had_quant_iq8r`
   quantisers, libref `rot_cap`; upstream measured prefill at −2.4% of fp8 instead of −11.6% for a
   KL cost of 0.00004. Needs an IQ8R-256 recipe and `qwen35_w8a8` declarations.
5. **Deferred, needs core work**: the int8 KV cache family (`kv_dtype = RAD_I8` in core, and the
   attention, KV-store and norm-rope rows), the rotated-int8 attention-gate quantiser
   (`attn_decode_ghq_*`), the 256-group DeltaNet fold (conflicts with the fork's own tree kernels),
   routed IQR experts `moe_gemm_iqr` (irrelevant to dense Qwen3.5, relevant to Inkling: upstream
   reports 190/427/658 tok/s at 1/4/8 streams on IQR-V4 experts).

Support code to bring along or stub: `r4d_keyed` split counters (`rad_plugin_freed` is optional —
stub in a fork that does not free per-address blocks), `r4d_chain_wait_vec`, the
`r4d_fp8_args.h` → `r4d_quant_args.h` rename, `r4d_par.h` / `r4d_hsimd*` relayout helpers.

Independent of upstream: every fork i8a8/IQR row is `NOTUNE`. Sweep their tile and split choices
at the same shapes (`r4d_selftest --perfiqr / --perfw8 / --perfvocab`, `rad-tune`) — tuning
headroom we own regardless of what upstream did.

Keep a change only if it is faster at the engine level on an idle card, repeated, and either
bit-exact against the old row or within the row's numeric bound in `r4d_selftest`.

## Phase 3 — Fusions unique to the int8 / IQR path

Method: from Phase 1's decode/prefill traces of IQ8R and IQR-V4, rank kernels by time and launch
count; list adjacent pairs whose intermediate round-trips memory; estimate each fusion's saving as
(launches removed x ~4.5 us) + (bytes removed / ~600 GB/s); prototype the top three standalone
with the dual-library harness pattern (`experiments/tilelang/dual_*.cpp`), checked bit-exact or by
KL, then in the engine.

Candidates to evaluate (existing fusions: rmsnorm+Hadamard+quant, gate_up+gated quant,
qkv norm+rope+KV store):
- Down-projection epilogue + residual add + next rmsnorm + Hadamard + int8 quant, at decode heights
  (one launch per layer boundary instead of three; needs a cross-tile row reduction).
- Gated DeltaNet decode fold + output gate + rotated quant feeding `ssm_out`.
- Attention output gate + rotate + quant feeding `o_proj`.
- Vocabulary-weighted head + top-k/sampling, so the 248k logits never reach memory.
- For GGUF-on-card (Phase 4): the activation quantiser emitting per-group activation sums, which
  Q4_K's min term needs — a fusion only an asymmetric-integer format needs.
Any fusion that makes one block wait on another is a GPU-hang risk on this card (needs a host
reset): flagged before running, watchdog, one attempt.

## Phase 4 — GGUF on the card (only if Phase 1 says it is worth it)

Gate: build it only if a GGUF type matches or beats our formats on KL at equal bytes, or if
ingesting community files without re-quantising is wanted. Design: load-time adapter
(`libr4d/r4d_layout.cpp` pattern) rearranges blocks into fragment order and pre-folds scales;
a per-type decode function inside one shared int8-WMMA GEMM body (`gemm_iqr` pattern,
`r4d_iqr.h`). Order: IQ4_NL (table → int8, exact), Q8_0, Q4_K (scale + min, needs activation
sums), Q6_K. Validate against llama.cpp's dequantisation bit for bit; measure against M2XFP4.

## Phase 5 — Decision

Recommend, per use (decode-bound chat, prefill-bound agents): which format to serve, which kernels
to port or tune, which fusions to keep, whether to build GGUF rows; then convert one production
model (Swift) to the winner and A/B it end to end.

## Verification

- Every kernel change: old and new library side by side (bit-exact or KL-bounded), the row's
  `r4d_selftest --case`, then engine step time on an idle card, repeated.
- Every quality number: same reference, same corpus, same tokens; cross-engine anchor reported.
- Every speed number: card idle checked before and after, other engines' CPU time compared.

## Non-goals

- Merging upstream, or adopting its YAML / multi-model engine or `diagnose:` mode (the fork's KL
  mode and a small timing script cover the same measurements).
- Changing production models before Phase 5's A/B.

## Open items for you

- Timing windows: the 4B model fits beside production in VRAM (~8 GB at BF16), so quality runs
  need no downtime; speed runs need the card idle, so production workers are stopped for each
  timing window (asked each time).

## Status, 2026-11-28

The direction changed during the work (2026-11-28): the fork competes with upstream on speed while
serving the standard GGUF format. So Phase 4 (GGUF on the card) was done first and in full, and
Phases 2 and 3 (upstream's int8 / IQR kernels, int8 / IQR fusions) were not started.

| phase | state |
|---|---|
| 0 setup | done (SOURCES.md; llama.cpp at /opt/llama.cpp; corpus, calibration, containers) |
| 1 baselines | done for BF16, MXFP4, M2XFP4, int8 round-to-nearest, IQR-V4 and Unsloth's three files in both engines (RESULTS.md). Open: IQ8R by GPTQ (plain GPTQ has no GPU path; conversions run on the card), compact-edge M2XFP4 (`q35-4b-m2xfp4-ce.recipe`, not converted), the outcome benchmark on finalists |
| 2 upstream's int8 / IQR kernels | not started |
| 3 int8 / IQR fusions | not started |
| 4 GGUF on the card | done: Q4_K_M, IQ4_XS and UD-Q4_K_XL served at llama.cpp's KL (GGUF.md, RESULTS.md); code on branch `qbench` |
| 5 decision | GGUF on the card: yes. Not done: converting a production model |

Open for the GGUF path, in the order they would pay:

1. Merge `qbench` into main. It touches `core/rad_core.h` and `core/engine_bringup.cpp`, which
   carry other sessions' uncommitted edits in the main tree, so it was left for a go-ahead.
2. `--model file.gguf` without the Python adapter and the separate `rad-convert` step.
3. The bar itself: upstream's 2.x engine has not been run on this card (the comparison is against
   the fork's own IQR-V4 kernels, which predate upstream's refinements). It needs a second build
   tree; the disk had 11 GB free.
4. Decode: fuse the gate stage into gate_up (about 2-3%), a cheaper head for top-k sampling
   (the tied Q6_K table is 13% of a step; changes the tail of the distribution, so a decision).
5. Prefill: the bf16 body does 103 TFLOP/s, 130 without the decode; the fork's fp8 path about 137.
6. Larger models: only Qwen3.5-4B was run. Other architectures need their own adapter (llama.cpp's
   converters differ per architecture) and plugin branch.
