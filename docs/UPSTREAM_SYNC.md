# Upstream sync: what radium has taken from upstream Radiance, and what still differs

Radium forked from upstream before upstream's 2.0 and converges on it step by step (kernels
first, then shared core fixes); a wholesale merge is not possible. This file records which
upstream release radium has been compared against, what was taken from each step, what was
deferred and why, and the functional differences that remain in shared code. Upstream is the
`origin` remote; `git diff A B -- <file>` on it gives each change.

## Where radium stands

| | upstream | commit | radium |
|---|---|---|---|
| compared and partly adopted | 2.3.0 | 3b13fd32 | libr4d units, the IQR kernels, chaining (2026-11-30; `docs/KERNEL_CONVERGENCE.md`, `experiments/swift-iq4r/README.md`) |
| compared and partly adopted | 2.4.1 | fe12b49a | this file's table below (2026-12-01, branch `upstream-2.4.1-ports`) |

Radium numbers its own plugin ABI (41 after this step; upstream's is 46). The two are not
comparable: an appended field sits at a different offset in each.

## 2.3.0 -> 2.4.1

`git log 3b13fd32..origin/main` is 112 commits. Most of it is one squash, d32d8dec ("radiance
2.4.0", 364 files), which bundles many pull requests and three rounds of core audits; its items
below are named by file. Every merged pull request's diff was read, not only its title.

### Ported

| upstream | what | radium commit | what changes for the served models |
|---|---|---|---|
| d32d8dec `r4d_gemm_fp8a8.hip` | the narrow fp8 GEMM's vector store also tests Y's 16-byte alignment without a bias | b9567dc7 | nothing (arena outputs are aligned); a latent misaligned store closed |
| fed876f7, d32d8dec `r4d_upscaler.hip` | group_norm at an odd group width (1-channel chunk); the file taken whole, so it also brings MiniMax-H3's `conv3d_plain` entry point, unreferenced | 462db1f8 | nothing served reaches group_norm (MOSS decodes off the engine); prerequisite for an in-engine MOSS VAE |
| ab63bf3f | calibration Gram taps zero their memory before the first sum (CalibFull; CalibTap, which radium keeps in `rad_fp8.h`) | aecf83d3 | calibration recordings (`--calib-dir`, GPTQ/IQR conversions) no longer start from what the card's memory held; served inference unchanged. Older recordings may hold NaNs |
| 978bc2ed | `RadGeneratorDecl::sigma_lower`, a flow-matching schedule's own lower bound; MOSS-Image declares 5/1004 | 92813f38 | **moss's pictures change**: its last sigma is 25/1024 at every step count (was 0.0926 at 50 steps). Plugin ABI 40 -> 41 |
| d32d8dec core/gen | a failed staging copy stops the engine instead of leaving the request hanging | 6c16a44d | only after a device copy fails |
| 3ca81538 | a sink keeps the first placement's prompt counts across a preemption | c84e3c4e | usage/timings of a preempted request (cached_tokens was the recompute's hit) |
| d32d8dec scheduler | cancel() on a Failed request changes nothing | 7a17260d | metrics and state after a cancel/fail race |
| d32d8dec vram_budget | a cache at its one-sequence floor is rounded up to the whole MiB | d93c59ba | KV pool up to 1 MiB larger, only at the floor |
| d32d8dec issue.cpp | a draining host join syncs both lanes | a8e483fd | host ops on two-lane plugins (qwen35_fp8, inkling2loop) cannot read a buffer lane 1 still writes |
| d32d8dec kvtier | an entry published again while its forget waits on a transfer stays in the tiers (reborn) | 7db9fc0b | the host tier no longer loses track of a live device entry |
| d32d8dec prefix | clear() retires the snapshots too | dde5d29c | the admin prefix-cache reset frees the snapshot slots |
| d32d8dec core/text | tokenizer: Precompiled map loaded in vocab_normalize (null dereference), regex nesting bound, UTF-8 overlong/range check, GGUF scores length | 0f2ef732 | malformed tokenizers are refused instead of crashing; Qwen and Inkling encode the same |
| d32d8dec core/mm | swscale reads a padded copy of tight caller rows; zero-size video refused before a division | f5c0373e | same encoded bytes; no SIMD over-read at odd widths (ESRGAN outputs) |
| d32d8dec http.cpp | a stream's producer is destroyed before on_close | b1c68f4f | lifetime order only |
| d32d8dec checkpoint.cpp | index shard paths with a subdirectory; `add_lora` takes `.alpha` / B before A and ComfyUI's `lora_down` / `lora_up` | 12605612 | `rad-convert --lora` merges at the adapter's alpha (it ignored it); runtime LoRA was already right |
| a32d0dd7, d32d8dec tunecache.cpp | build.sh takes CMAKE_ARGS from the environment; the tune cache's save closes its file when flush fails (both files taken whole) | 88a3297d | none |

### Deferred

| upstream | what | why not now |
|---|---|---|
| 678307c8 (#653) | `sweep_dead`: drop KV past the last reachable snapshot once a block is lost (upstream: +11% decode on Inkling with 8 agents) | a speedup, not a fix, in the hybrid prefix cache Swift depends on; ~150 lines adapted to radium's snapshot index (no `ck_positions_`), plus `IdleTiers::for_each_session` |
| 27c870b5, 4283e7b7 (#673) | snapshot a chat prompt's linear state where its history ends | upstream turns it off under `prefix-resume exact`, radium's setting; radium's turn snapshots already sit at or below the history end for Qwen, Glimmer and Inkling templates. Worth it only for a template whose generation prompt exceeds max(Q,16) tokens |
| 6e014a36 (#636) | `preempted_ms` in timings | diagnostics only; needs scheduler calls into the sink |
| d32d8dec scheduler | `drop_card` when a step is abandoned on a lost restore | rare path; a card is the request's state slot in radium, and dropping it on that path needs checking against restore |
| d32d8dec scheduler | the serial drafter honours `may_speculate` | radium drafts through `block_begin`, which already does |
| 08589fcb (#679) | band table from the plugins that can win a band | re-keys tuned geometries; needs a retune and a benchmark |
| d32d8dec (#630) | rotated 4- and 6-bit KV caches (i4r, i6r) | a capacity feature: new dtypes, abi header, rows for Swift's geometry (upstream has only gqa12 and gqa6 at block 4), kv-store and qk forms in three libraries |
| d32d8dec (#612) `r4d_attn_rel.hip` | Inkling 2 relative-attention speed (direct-fragment verify, compact long verify, `_short` rows) | radium's Inkling 2 runs its own `inkling_attention` (tree verify, fused quantise), not `attn_paged_rel`; most of the gain is on i8 KV, radium serves bf16. Ideas to borrow into `r4d_inkling.hip` |
| 6b13b062 (#672) | `mla_attn_paged_tile`, 16-row MLA prefill (Ling x1.22-1.65) | no MLA model served; `r4d_mla.hip` can be taken whole when one is |
| 9a14832c (#646) | swaps behind staged prefill passes | expert-tiered placement only |
| d32d8dec radfile.cpp, checkpoint.cpp | header bit-63 and plane-size overflow checks; bounded checkpoint JSON | hostile or corrupt files only; upstream's fix rides its `Json` wrapper, which radium lacks |
| d32d8dec server.cpp | cancel ids accepted before a partial refusal (pooled, score, laya) | radium serves no pooled or decision model; its chat path already does this |
| d32d8dec oai.cpp | `/v1/messages` passes `priority` | no served client sends it |
| d32d8dec engine_mm, aql, host, ctx.cpp, batch.cpp, place/* | sync before unwinding a failed encode copy; retire signals on a queue fault; `lane_init` rollback; media staging bounds; heat/mover fixes | each only after a device error, or expert-tiered placement only |
| d32d8dec shapes, videos, speech, audio_gen | thread join race, NaN aspect check, stream stops and backlog bound | no shape, video, speech or audio model served |
| 55b005b5, 8cf592c2 (#618) | MOSS-Image's FLUX.2 VAE decoder in the engine | radium decodes MOSS through `image-vae-url`; the kernel half (odd-width group_norm) is in |

### Not applicable

- **New model families radium does not serve**: ERNIE-5.5 (#632-642: `r4d_ernie_dsa`, `r4d_hca`,
  `quant_act_fp8_g32` / `ue8m0`, the block-FP8 `gemm_fp8a8` rows and `r4d_fp8_layout` block form,
  MXFP4 `a_group` 32, `mhc_head` / `eps_outside`, `mla_project` 192, `gemm_nt_f32` bf16,
  `router_ernie`, multimax, rope `rotary_offset` / `inverse`, digit grouping), Gemma 4 MoE IQR
  and MTP (#659, #664), GLM-5.3 MTP (#661), DeepSeek-V4.1 (d8af833a), Qwen3-VL, Qwen3
  retrieval / embedding (#645: `softmax2`, post-processor ids), MiniMax-H3, Nemotron rounded RoPE.
- **Upstream's copies of `r4d_gemm_fp8a8.hip` and `r4d_moe_mxfp4.hip`**: older cuts of radium's
  own files (radium's are supersets: gated prefill tile, M2XFP4, chained forms, `lds_barrier`).
- **EXL3** (#670, #671, #685, #687 and their exl3quant commits).
- **Other GPU families**: libhalo (#654, #682-684, the h256 mixed-step scratch fix, which libr4d
  already had), libr3d (#675, #678), CDNA1 (#669).
- **Upstream's machinery**: YAML / fleet (#676 swap-hold, #667 max-in-flight, virtual ids), the
  front router (`core/server/front.cpp`), `/admin` authentication, `core/util/json`, the
  in-process multi-model run_quiet / hold_point, `paging.cpp`, and the 2.4.1 kvstream
  park->restore fix (radium never discards the whole KV pool, and kvstream is off).
- **Control vectors** (#665, #674: slots, additive mode, stacking, `hc_project` at hc=1, the
  shipped inkling2 vector): a feature; radium runs `control-vector = disabled`, and the vector is
  for upstream's `inkling2`, not `inkling2loop`.
- **Inkling 2 `content_close`** (#656): radium's own envelope reader (`feed_inkling`) swallows the
  answer's close in the text channel, so radium never logged the stray-close warning.
- **Build and docs**: docker ccache and gfx12-generic, README, the 2.4.1 docs rewrite.

## Functional differences that remain in shared code

Beyond `docs/KERNEL_CONVERGENCE.md`'s list (int8 KV attention, `attn_paged_rel`, int8 / IQR MoE,
`gemm_nt_q_multi` on upstream's side; fp8 / MXFP4 / M2XFP4 / GGUF / LoRA kernels on radium's):

- **Op schemas that differ**: `quant_act_fp8` (+`ue8m0` upstream), `mhc_pre` / `mhc_pre_finish`
  (+`eps_outside`), `mla_project` (+`w_stride`, `w_offset`), `gemm_nt_f32` (+`w_dtype`), `rope`
  (+`rotary_offset`, `inverse`), `hc_project` (upstream reads `on` as a slot offset or additive
  steering; radium as 0/1). Ops only upstream has: `softmax`, `multimax`, `mhc_head`,
  `router_ernie_topk`, the i4r/i6r KV rows, `mla_attn_paged_tile`, `quant_act_fp8_g32`.
- **KV caches**: upstream has i8, i4r and i6r; radium has fp8 and packed forms.
- **Prefix cache**: no `sweep_dead` and no `history_end` in radium; radium has turn snapshots
  with a per-conversation ring instead.
- **Band table**: radium still takes every plugin's edges (upstream: only plugins that win a band).
- **Generator ABI**: `sigma_lower` is at offset 384 in radium (after `mode_name`), 376 upstream.
- **`r4d_gemm_fp8a8.hip` / `r4d_moe_mxfp4.hip`**: same names, different files (see above).
- **Calibration**: radium's `CalibTap` lives in `rad_fp8.h` (upstream: `rad_linear.h`); upstream's
  `CalibFull` also has ERNIE's `part_world` / `col0` / `own_world`.
