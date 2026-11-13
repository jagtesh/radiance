# DFlash2 drafter: MegaCapybara 1.38 (Qwen3.8-27B) vs Radiance (Swift)

Static analysis only. Nothing was executed, built, or run on the GPU. "READ" = read directly from
source / PTX / disassembly / changelog; "INFERRED" = deduced, stated with its basis.

Paths: MC = /opt/radiance/work/megacapybara-release/..., PTX = analysis-v1.38-final/ptx-010.ptx
(the 27B build), dis/strings/syms = /tmp/claude-0/-opt-radiance/a9d7bc99-e1d4-4707-a37f-bc852ee595ab/scratchpad/mc/.

## 0. Two corrections to the premise (most important)

**0.1 MegaCapybara's 4.69 tokens/round is a 7-node TREE, not a 7-chain.** READ:
- help text (strings.txt:15479-15483): `--draft-tree <n>  greedy rounds verify a tree of n drafts
  (default 7; 0: a chain of 7; max 15)`, `--draft-tree-sampled ... (the default; lossless tree
  rejection sampling)`, `--draft-len <n> drafts verified per round, 1..7 (default 0: chosen each round
  from the load and the drafts' acceptance odds)`.
- CHANGELOG 553-555 ("the DFlash2 drafter's guesses as trees (--draft-tree 7, the server's default)"),
  559-560 ("every agent's best-first draft tree (up to 16 rows each)"), 781 ("8 rows (DFlash2's
  usual)"), 775-776 (the 4.69 figure: "the same 4 code tasks: 4.69 at ~0, 4.18 / 4.44 / 4.41 at 20K /
  80K / 160K").
So "at most 7 drafts verified => per-position 0.84" does not follow: a tree spends some of the 7 rows
on second candidates. 4.69 almost certainly includes the bonus token (INFERRED from MTP entries where
chains of 4 report 3.97), i.e. ~3.7 accepted drafts per round out of 7 tree nodes.

**0.2 Our own recorded runs at the trained block already match or beat that.** READ from
/opt/radiance/results/ngram-first/decode-profiles/*/measurements/*.json (`metrics_delta`,
`radiance:draft_position_accepted_total / reached_total`, Swift, greedy, 2026-11-09), pooled:

| run | category | steps | accepted drafts/step | conditional acceptance by position |
|---|---|---:|---:|---|
| confirm-baseline (DF8) | coding | 1680 | 4.28 | .88 .88 .86 .87 .87 .88 .89 |
| confirm-baseline (DF8) | reasoning | 1000 | 3.85 | .86 .84 .85 .84 .84 .84 .87 |
| confirm-baseline (DF8) | copying | 5709 | 7.00 | 1.00 x7 |
| confirm-df16 | coding | 1515 | 4.95 | .88 .86 .83 .85 .86 .83 .81 / .83 .82 .80 .76 .76 .76 .69 .81 |
| confirm-df16 | reasoning | 1058 | 5.14 | .86 .83 .87 .85 .86 .85 .85 / .86 .83 .86 .82 .80 .82 .76 .83 |
| confirm-df16 | copying | 3404 | 12.40 | 1.00 x7 / .98 .96 .92 .83 .85 .84 .81 .82 |

DF8 coding = 4.28 accepted + 1 bonus = 5.28 tokens/step with a plain 7-chain, versus MC's 4.69 with a
7-node tree (different prompts, so only indicative). The published range for this checkpoint is
4.10-5.46 (rad_block_dflash2.h:10-11). **There is no evidence that MegaCapybara's drafter is more
accurate than ours; the gap in the brief is content plus the tree/chain misreading.** Today's 0.77
greedy is the 15-position average on harder content (compare the smaller results/dflash-coupling16
sets: code .80 .79 .82 .75 .72 .76 .62 ..., reasoning .87 .84 .83 .81 ...).

The same table shows the one real, measured loss in our pipeline: **positions 8-15 (beyond the
trained block) are worse, and positions 3-7 lose 1-7 points when the block is 16.** The copying rows
isolate it: DF8 never misses, DF16 falls to 0.81-0.85 at positions 11-15.

## 1. MegaCapybara: drafter inputs

- Which class/kernels: `megacapybara::Drafter` + `kernels::dflash` (ptx-010) is the 27B;
  `Drafter35`/`dflash35` (ptx-005) is the Qwen3.6-35B-A3B ("m35"); `DrafterFlash`/`dflash_flash`
  (ptx-006) is Flash-Next. READ from syms.txt and CHANGELOG 37, 567.
- Taps: `Drafter::tap_layers(WeightFile const&)` (dis.txt:485562) parses JSON keys of length 6/13/16
  = `config` / `dflash_config` / `target_layer_ids` (strings.txt:12256-12257) and
  `Drafter::context_update` requires exactly 5 (`cmp eax,0x5`). So the taps are the checkpoint's own
  list. INFERRED: 5/19/33/47/61, the same incoai/Qwen3.8-27B-DFlash2 config we carry (for Flash-Next
  the changelog gives 5/15/25/35/45 of its own checkpoint, line 28-29).
- Tap handling: taps -> MX8 activation codes (`norm_rows_kernel(... uchar*, uchar* ...)`,
  `Drafter::gemv(Mx const&, uchar const*, uchar const*, float*, ...)`; CHANGELOG 33 "the decoder
  writes the taps as the drafter's MXFP8 codes") -> fc -> `hidden_norm` -> per-layer K/V
  (`context_kv_kernel(float const*, float const*, DraftTable const*, __half*, __half*)`). READ
  signatures and blob names (strings.txt:12259-12273); the op order is INFERRED from them. No tap
  averaging for the 27B (the "mean of the 4 residual streams" at line 29 is Flash-Next's 4-stream trunk).
- Context: 2,048-position ring. READ: `Drafter::context_window()` returns 0x800; `attn_partial_kernel`
  (ptx-010:2527-2533) uses `n_ctx = max(min(pos, 2048) - g_ctx_gap, 0)` and indexes keys `& 2047`;
  CHANGELOG 800-802. Context K/V are **FP16** (`__half*`).
- ctx gap: `g_ctx_gap` drops the newest `gap` context positions from attention. `set_ctx_gap(int)`
  exists for all three builds but **has no call site in the server binary** (no reference to
  456e60/3b42f0/3e9bf0 in dis.txt), so it stays 0: a test knob for stale-context experiments. READ.
- Rows added per round: `Drafter::add_context(int n, int start)` for contiguous rows and
  `add_context_rows(int, int const*, int, int const*, int const*, int const*)` for gathered rows; the
  engine calls `Engine::advance(Conv&, int const*, int const*, int, bool)` after `close_round`.
  CHANGELOG 34-35 (Flash-Next, same interface): "a verify step's rows by the round's row of each
  conversation, an accepted leaf's moved with it". So only the accepted path's rows become context.
  INFERRED: the bonus token has no target hidden state yet; it is the next block's anchor, exactly as
  in ours. CHANGELOG 801-802 also records a fixed race where the target could overwrite the taps
  before the drafter read them.
- Query rows: 8 per sequence. READ `embed_block_kernel` (ptx-010:1226): row & 7 == 0 -> the anchor
  token's bf16 embedding row (5120 wide); every other row -> a precomputed "mask row" (strings
  `mask_token_id`, `mask row`). READ `block_qkv_kernel` (ptx-010:1905): position = DraftTable.pos +
  (row & 7), plain RMS norm (eps 1e-6, /128) on q (32 heads) and k (8 heads), RoPE in f64 from
  `c_inv_freq[64]`.
- Block drafted vs verified: startup message "DFlash2 drafter %s loaded ...: blocks of 7 drafts"
  (strings.txt:14399). The lattice is always the trained 7 deep; the verify takes a tree of 7 nodes by
  default (max 15, i.e. 16 rows), or 1..7 chain rows under `--draft-len`. **MC never drafts past the
  trained block.** READ.

## 2. MegaCapybara: numerics, head, selector

- Weights: `Drafter::mx()` (dis.txt:486190) accepts 4-char format tags `e2m1`, `e2m3`, `e3m2`, `e4m3`
  (FP4 / FP6 / FP6 / FP8). READ. Which one the shipped file uses cannot be read without the file; it
  is 1.2 GiB (presets/medium.sh:50). INFERRED from size: 1.73 B linear parameters at 4.25 bit + bf16
  conv projections and codebooks = 1.21 GiB, so **MXFP4 linears, the same as ours** (FP6 would be
  ~1.6 GiB, FP8 ~2.1 GiB).
- Activations: f32 between kernels, 8-bit MX codes into each linear (see section 1). Equivalent to our
  bf16 + `quant_act_fp8`.
- Head: 65,536 draft-vocabulary rows, not the full 248,320. READ: `topk_kernel` strides logits by
  262,144 bytes per position (ptx-010:5485+), 7 positions per sequence; strings "drafter: the target
  head is not MX", "the weight file's draft vocabulary does not match this engine (repack it)". For
  Flash-Next the changelog says "token ids below 65,152 and the 384 special tokens" as MXFP6
  (lines 31-33) and that a 65,536-id head cost prose 7% of its drafts on MTP (line 223-224).
- Top-K: 16 per position (`topk_merge_kernel`; `selector_pairs` loops 16 candidates; cand stride 112 =
  7 x 16).
- Pair score, READ from `selector_pairs_kernel` (ptx-010:10-195) and `selector_walk_kernel`
  (ptx-010:5996+):
  `score[l][p][c] = unary[l][c] + sum_r pred[prev_token][r] * hp[l+1][r] * succ[cand_row][r]`
  with rank 256, bf16 codebooks, prev = anchor at l = 0 else candidate p of position l-1. No scaling
  of hp, no temperature in the score. **Identical to ours** (docs/OPS.md:3520,
  libr4d/r4d_dflash_select_bf16.hip:8-11).
- Walk (`WalkParams` = {f32 temperature, f32 top_p, u64 seed, i32 tree_flag, ...}, 24 bytes):
  greedy = argmax over the 16 scores; temperature > 0 = softmax(score / temperature) over **all 16**,
  nucleus-truncated at top_p when top_p < 1, sampled with a splitmix64 stream, and the full
  16-entry q written out ("draft q") for the rejection test.
- Confidence: softmax at temperature 1 of the chosen candidate among the 16, one float per position
  ("draft confidences"; CHANGELOG 1516; the log line strings.txt:14529 prints "per position confidence
  / real"). Used for `--draft-len 0` and for sizing trees.
- Tree: `Engine::choose_tree_nodes` (dis.txt:169541) takes softmax of the 16 pair scores per parent
  with scale 1.0 (constant at 0x646bc8 read from the binary's rodata) and picks nodes best-first;
  sampled trees go through `Sampler::rrs` (recursive rejection sampling). The GPU tree builder
  (`build_draft_tree_kernel`, decode_ops.cu) is not in the extracted PTX.
- Penalties: none in the 27B DFlash2 path (`WalkParams` carries none). The changelog's penalty
  entries (250, 376, 410) are Flash-Next MTP only. No "thinking penalty" entry exists.
- Lookup branches (CHANGELOG 397-401): a continuation copied from the conversation's own earlier
  tokens is merged into the forest as "raised pair scores within the drafter's rows, a deterministic
  tail past them"; +3% decode on recorded real work, code unaffected.

## 3. Radiance (Swift)

- File: swift-1.5-abliterated-mxfp4-df2.rad = grimlee/Swift-1.5-Qwen3.8-27B-Abliterated (a finetune of
  ukisai/Swift-1.5-Qwen3.8-27b, itself a Qwen3.8-27B finetune; models/swift-abliterated/
  source-model.json) + incoai/Qwen3.8-27B-DFlash2, **which was trained on Qwen/Qwen3.8-27B**
  (draft-model.json). The drafter therefore reads hidden states, embeddings and an lm_head from a
  model it was not trained against.
- Taps: `draft.dflash_config.target_layer_ids = 5 19 33 47 61` (rad-info.txt:144), copied by a `cast`
  op right after trunk layer li runs (qwen35_fp8.cpp:1752-1756, pipe_taps 1508), i.e. HF
  `hidden_states[li + 1]`. Concatenated, no averaging.
- Context pass (rad_block_dflash2.h `Dflash2::context`, 1181): quant_act_fp8 (E4M3, f32 scale per 128)
  -> fc -> plain RMSNorm hidden_norm -> quant -> per layer k/v -> k_norm -> RoPE (theta 1e7) ->
  kv_store. The cache is a 2048-token window group (qwen35_fp8.cpp:386-387) whose dtype follows
  `--kv-cache-dtype` (rad_arch.h:1572-1585); Swift runs `--kv-cache-dtype fp8`
  (deploy/llama-swap/config.yaml:366), so **the drafter's context K/V are E4M3 at descale 1.0**
  where MC keeps FP16.
- Staleness: none found. `Engine::issue_block_drafter` (core/engine_draft.cpp:564) runs ADV_ACCEPT,
  then the context pass over the verify step just run (Scheduler::block_context mirrors the trunk
  rows, scheduler.cpp:3440), then the query pass with the anchor = the token the verify just chose at
  the committed end (ADV_BLOCK, advance_impl.h:292-303). Rejected rows' K/V sit at positions the
  query block (and the next context pass) overwrite. Same contract as MC with g_ctx_gap = 0. Not
  verifiable numerically without running.
- Block: trained 8 (`draft.dflash_config.block_size 8`); no `radiance.dflash2.query_block` key, so
  `dc.block = max_spec + 1 = 16` at `--num-speculative-tokens 15` (qwen35_fp8.cpp:334-336) and the
  plugin itself notes "it accepts less away from its trained block length" (368-371). Every mask row
  attends non-causally to the whole block, so rows 1-7 also see eight mask rows they never saw in
  training.
- Quantisation (models/swift-abliterated/*.recipe, rad-info.txt:180-191,1600+): every drafter linear
  including fc is RTN MXFP4 (`fp4_e2m1`, group 32, e8m0 scale); activations into them E4M3; conv
  projections, base kernels, norms, selector projection and both codebooks stay bf16. Documented cost
  of MXFP4 vs block fp8: ~1% tokens/step (rad_block_dflash2.h:249-252).
- Head: a 2-bit copy of Swift's lm_head (`u2`, group 128) over **all 248,320 rows** proposes the top
  32 (`kRerankR`), `logit_rerank` rescores them against the target's fp8 head (`output.weight`
  fp8_e4m3) and the best 16 go to the selector (rad_block_dflash2.h:992-1011; documented: 2-bit top-1
  agrees with the exact head on 76% of rows, the rescored one on all). Top-K 16.
- Walk: `dflash_select`, greedy argmax of the same score as MC. Sampled (`--draft-coupling on`):
  `dflash_couple_propose` draws x ~ Q = FP64 softmax(score / 0.6) over the **best 8** candidates
  (qwen35_fp8.cpp:463-498, abi/rad_spechub.h:282, docs/DFLASH_COUPLING.md). No top_p/top_k truncation
  of Q, no presence/repetition penalties on draft candidates (none in rad_block_dflash2.h, the select
  kernels or spechub).
- No tree on this architecture: `Config::tree` is only wired in gemma4_bf16.cpp; qwen35_fp8 has
  GDN/DeltaNet layers and declares a chain (the >16-row GDN replay refusal at qwen35_fp8.cpp:318-322).

## 4. Side by side

| # | Item | MegaCapybara 27B | Radiance Swift | Cost to our acceptance |
|---|---|---|---|---|
| 1 | Positions drafted | 7 (trained), verified as a 7-15 node tree | 15 in one 16-row block, trained at 8 | **High, measured**: positions 8-15 at .69-.83 vs .86-.89 for 1-7 at DF8; positions 3-7 lose 1-7 points; copy drops 1.00 -> .82 |
| 2 | Target the drafter was trained on | Qwen3.8-27B (and its "Uncensored" sibling) | a finetune of a finetune of it | **Unknown, possibly high**: not measured; the only structural mismatch MC does not share in its headline numbers |
| 3 | Sampled drafts | softmax(score/T_request) over 16, top_p applied, tree + RRS | softmax(score/0.6) over 8, chain, no truncation | **Medium** for sampled requests: 7% of the target's mass is outside our 8; Q ignores top_p/top_k |
| 4 | Penalties on drafts | none (27B) | none | **Medium on the `-ftp-nothink` profile** (presence_penalty 1.5): target law is penalised, drafts are not. None elsewhere |
| 5 | Drafter context K/V | FP16 ring | E4M3, descale 1.0 | Low-medium: ~3-4% RMS error per stored element; cheap to remove |
| 6 | Drafter linears | MXFP4 (inferred from 1.2 GiB) | MXFP4 RTN | Low: same class; documented ~1% vs fp8 |
| 7 | Draft head | target MX head, 65,536 rows | 2-bit over 248,320 rows + exact rerank of 32 | Low; ours covers more vocabulary. Residual risk only that an exact top-16 member is outside the 2-bit top-32 |
| 8 | Taps | checkpoint list, 5 taps, MX8 codes | same list, E4M3 codes | Low: same layers, same step, no averaging in either |
| 9 | Context freshness | accepted rows each round, gap 0 | trunk rows each step, anchor at committed end | None found |
| 10 | Pair score / selector | unary + pred*hp*succ, K 16 | identical | None |
| 11 | Lookup branches | merged into pair scores | n-gram cascade exists but is off | Low on fresh text; real on edits/copies (+3% in MC's A/B) |
| 12 | Confidence / draft length | per-draft confidence sizes trees and chain length | fixed 15 | None for us: a verify step costs the same at any row count |

## 5. Recommended experiments (ranked)

All measured with `/metrics` deltas of `radiance:draft_position_accepted_total /
radiance:draft_position_reached_total` per position, same prompts, greedy and T = 1, at least ~1500
steps per cell (the small sets above are noisy past position 8).

1. **Base-model control (no code).** Same prompts on `radiance-qwen-amd` (qwen3.8-27b-mxfp4.rad) and
   on Swift, DF8 and DF16. If base Qwen is several points higher at position 1, the loss is the
   finetune mismatch and no engine change recovers it; the fix is then adapting the drafter to Swift
   (distil on Swift's taps) or, cheaper to try, packing the base model's lm_head as
   `dflash.draft_head.weight` in the recipe (tools/rad_convert.cpp, the `.recipe`).
2. **Positions 8-15.** The 15-chain is still a net win (4.95 vs 4.28 on code) but leaves ~0.9
   drafts/step on the table against DF8-quality positions (sum of .87^i to 15 = 5.86). Options:
   (a) a second query pass at the trained block, anchored on draft 7 at position base+7, reusing the
   first pass's stored block K/V (rad_block_dflash2.h `step` already stores them; changes in
   core/engine_draft.cpp `issue_block_drafter`, Scheduler::block_query, ADV_BLOCK/ADV_BTAKE in
   core/sched/advance_impl.h). Off-distribution in a different way (no target taps for 1-7), so it is
   an experiment, not a sure thing; compare positions 8-14 against today's.
   (b) a drafter trained at block 16 (Glimmer's checkpoint already is).
3. **Drafter KV at bf16** regardless of `--kv-cache-dtype` (arch/common/rad_arch.h
   `drafter_kv_group`: `d.dtype = RAD_BF16`). The cache is ~40 MiB at bf16. One line; needs the bf16
   `attn_paged`/`kv_store` rows for head_dim 128, which libr4d has for bf16 caches. Expect a small
   gain at every position.
4. **Sampled Q.** (a) sweep `RADIANCE_DRAFT_QTEMP` per request temperature (exists today);
   (b) truncate Q with the request's top_p/top_k before normalising, as MC's walk does;
   (c) widen the stored Q from 8 to 16 candidates (abi/rad_spechub.h state layout,
   plugin/spechub/spechub.hip, core/sample/sampler.cpp; an ABI change).
5. **Penalties on draft candidates** when a request carries presence/repetition penalties: adjust
   `unary` between `logit_rerank` and `dflash_select` (rad_block_dflash2.h `step`, a small op in
   libr4d). Measure on `radiance-swift-ftp-nothink`.
6. **Drafter weights at fp8** (recipe only: `dflash.fc.weight` and `dflash.blk.*` to
   `fp8_e4m3 block=128x128`; try fc alone first, it feeds every context row). Documented ~1%.
7. **Rerank width** 32 -> 64 (`kRerankR`), or count offline how often the exact top-16 falls outside
   the 2-bit top-32. Expect little.
8. **Tree verification for GDN layers** (what MC's 27B does). Large: the GDN state must branch per
   node (gemma4_bf16.cpp has the attention-only form). For greedy the gain over a 15-chain is likely
   small since our verify cost is flat; for sampled requests multi-candidate rejection sampling is
   the bigger prize.
9. **Lookup bias**: raise the pair score of the candidate that continues a prompt match (an extra
   operand to `dflash_select`), instead of the separate CPU cascade. Helps edits, not fresh text.

## 6. Not determined

- The format actually stored in qwen3.8-27b-dflash2.mcapy (file not on disk; MXFP4 is inferred from
  its size) and its exact draft-vocabulary membership.
- MC's GPU tree builder (`build_draft_tree_kernel`) and which rows exactly `Engine::advance` passes to
  `add_context_rows`; both inferred from signatures and changelog wording.
- Whether "tokens per round" in MC's changelog counts the bonus token (assumed yes).
- The size of the Swift-vs-base mismatch (needs experiment 1) and any numerical confirmation that our
  context is not stale (read from code only).
- MC's acceptance on text comparable to ours; its 4.69 is four code tasks with a tree.
