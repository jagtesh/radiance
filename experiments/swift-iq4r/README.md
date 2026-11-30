# A 27B in IQ4R-L: radium against upstream on the same file, one R9700

2026-11-30. The bar for moving Swift to IQ4R-L is upstream's speed on the same container, matched
or beaten. Test file (`models/qwen3.8-27b-iq4r-l/`): upstream's stock `qwen3.8-27b-iq4r-l-v4.rad` (17.4 GiB, DFlash2 drafter
trained at an 8-row block). Eight fixed prompts, 256 tokens (`experiments/inkling-kernels/
measure_steps.py`), greedy at seed 1 and temperature 1 at seeds 1-3, one stream, production stopped.
radium: Swift's settings without the Pi adapter (`sw.sh`); upstream 2.3.0: its one-card settings
(`up27.sh`: `max-num-seqs 8`, `max-model-len 200000`, `kv-cache-dtype i8`).

| | greedy: tokens a step | ms a step | tok/s | temperature 1: tokens a step | ms a step | tok/s |
|---|---|---|---|---|---|---|
| upstream, default (chain of 7) | 3.230 | 33.15 | 97.4 | 2.901 | 33.31 | 87.1 |
| upstream, `draft-window: adaptive` | 3.170 | 33.04 | 96.0 | 2.817 | 33.17 | 84.9 |
| **upstream, `num-speculative-tokens: 15`** (a 15-node tree over the 8-row block, temperature 1.25) | 4.088 | 35.30 | **115.8** | 3.928 | 35.53 | **110.6** |
| radium, chain of 7 | 3.225 | 34.44 | 93.7 | 3.036 | 34.71 | 87.4 |
| radium, tree of 15, block 8, tree temperature 1.0 (as shipped) | 4.016 | 37.20 | 107.9 | 3.765 | 37.50 | 100.4 |
| radium, tree temperature 1.25 | 4.024 | 37.20 | 108.1 | 3.823 | 37.46 | 102.1 |
| **radium, tree temperature 1.5** | 4.163 | 37.27 | **111.7** | 3.923 | 37.51 | **104.6** |
| radium, tree temperature 2.0 | 4.072 | 37.23 | 109.4 | 3.894 | 37.53 | 103.8 |
| radium, 1.5 and chained launches on | 4.163 | 37.18 | 112.0 | 3.923 | 37.47 | 104.7 |

Not matched yet: 3.5% behind greedy and 5.4% behind at temperature 1.

- **Tokens a step are level** once radium's tree is grown at temperature 1.5 (upstream uses 1.25;
  radium shipped 1.0). `RADIANCE_DFLASH_TREE_TEMP` is the knob.
- **The whole gap is the step: 37.2 against 35.3 ms.** `--profile-ops` on both (greedy run, per
  call): the weight-reading GEMMs cost the same (`gemm_nt_q` 67.7 against 68.6 us, the gated
  gate/up 190 against 192, the head 1,270 against 1,272). radium loses on the delta net: its tree
  verify is two kernels and a separate quantise (`gdn_recurrent_update_tree` 56.0 us,
  `gdn_conv_update_tree` 22.8 us, `had_quant_act_i8g` 8.1 us, 48 layers a step) where upstream runs
  one, `gdn_conv_recurrent_update_had_tree`, at 59.3 us: about 1.3 ms a step. The rest is the
  launch path: upstream chains every launch without the packet processor's acquire; turning
  radium's chaining on changes nothing (37.18 against 37.27 ms), as on the 4B.
- A verify row is nearly free on a 27B (a step is one read of 17 GiB of weights): ending the tree
  early with a floor saved 2 ms for 9 rows and lost more in tokens (93.2 tok/s at temperature 1).
  More rows would pay, but the delta net's replay layout caps a verify at 16.
- Swift's Pi adapter does not load on this format: a runtime LoRA cannot attach to a weight stored
  in the fwht128 basis.
- Production Swift (MXFP4, 16-row block): tree temperature 1.5 gives 136.9 and 121.2 tok/s against
  135.6 and 119.3 at 1.0; too small to call.

## The two pipelines, op for op

`pipeline.py LOG STEPS [LAYER]` lists a `--profile-ops` table in declaration order: every op of a
layer with its calls a step, microseconds a call and the weight it reads. Both engines, the same
greedy run, a 16-row tree verify step (15 nodes and the anchor):

| | radium | upstream |
|---|---|---|
| launches a step | 850 | 756 |
| attention layer (16 of 64), 14 ops | 11.2 launches | 11.2 launches, the same ops in the same order |
| delta-net layer (48 of 64) | 10.2 launches | 8.2 launches |
| embedding, final norm, head, drafter passes | 182.8 launches, 121 ops | 184.9 launches, 121 ops |

The pipelines are the same op for op with one exception, the delta net's state update on a tree
verify, 48 times a step:

| step of a delta-net layer | radium | us | upstream | us |
|---|---|---|---|---|
| norm, rotate, quantise | `rmsnorm_had_quant_i8g` | 8.3 | the same | 8.9 |
| in-projection (16384 x 5120) | `gemm_nt_q` i8a8h | 82.3 | the same | 81.5 |
| a and b projection (96 x 5120) | `gemm_nt`, on the second lane | (hidden beside the in-projection) | `gemm_nt`, in line | 9.0 |
| **convolution and state update** | `gdn_conv_update_tree` | 22.4 | **`gdn_conv_recurrent_update_had_tree`** | **58.0** |
| | `gdn_recurrent_update_tree` | 54.6 | (one kernel does all three) | |
| | `had_quant_act_i8g` | 7.9 | | |
| out-projection (5120 x 6144) | `gemm_nt_q` i8a8h | 47.4 | the same | 48.5 |
| norm, rotate, quantise | `rmsnorm_had_quant_i8g` | 8.0 | the same | 8.7 |
| gate and up, gated (34816 x 5120) | `gemm_nt_q_gated` | 199.3 | the same | 200.7 |
| down (5120 x 17408) | `gemm_nt_q` i8a8h | 100.3 | the same | 100.9 |

- The update costs radium 84.9 us in three launches and upstream 58.0 us in one: 26.9 us and two
  launches a layer, 48 layers: 1.29 ms of kernel time and 96 launches (about 0.27 ms at 2.8 us a
  launch) a step, 1.56 ms of the 1.9 ms gap.
- Everything else is level or radium's by a little (the attention layer 484 against 497 us, the
  drafter and head 5.53 against 5.64 ms). `row_topk` is 56 against 36 us, once a step.
- The profile times radium's a|b projection at 78.7 us because it runs on a second lane beside the
  in-projection and the profiler serialises the lanes; in a served step it is hidden, so it is not
  part of the gap.
- What is left, about 0.35 ms, is launch overhead: upstream chains every launch without the packet
  processor's acquire.

So one kernel explains four fifths of the difference: upstream's fused tree update of the delta
net, with the rotated quantise of its output inside.

## After the fused kernel and full chaining (2026-11-30)

Same file, same prompts, tree of 15 over the 8-row block at temperature 1.5:

| | greedy: tokens a step | ms a step | tok/s | temperature 1: tokens a step | ms a step | tok/s |
|---|---|---|---|---|---|---|
| upstream, `num-speculative-tokens: 15` | 4.088 | 35.30 | 115.8 | 3.928 | 35.53 | 110.6 |
| radium before (three delta-net kernels, 174 of 594 launches unordered) | 4.163 | 37.27 | 111.7 | 3.923 | 37.51 | 104.6 |
| radium, the fused delta-net tree kernel | 4.163 | 36.61 | 113.7 | 3.923 | 36.90 | 106.3 |
| radium, upstream's IQR kernels as well (the bytes change with them) | 4.137 | 36.73 | 112.6 | 4.024 | 36.93 | 108.9 |
| **radium, the whole verify step chained** (`RADIANCE_Q35_CHAIN=1`) | 4.137 | 35.88 | **115.3** | 4.024 | 36.15 | **111.3** |
| radium, chained and without the packets' acquire (`RADIANCE_AQL_CHAIN_BARE=1`) | 4.137 | 37.10 | 111.5 | 4.024 | 37.30 | 107.9 |

Level with upstream: 0.4% behind greedy, 0.6% ahead at temperature 1.

- **The fused kernel** (`gdn_conv_recurrent_update_had_tree`, radium's own: upstream's does not
  replay the previous step's path, which radium's core needs): 84.9 us in three launches to
  70 us in one, byte-identical; upstream's is 58 us. On Swift's MXFP4 container the same fold
  gives 34.49 to 33.89 ms a step, the same bytes.
- **Where the step's time went, from launch stamps** (`stamps.py`, one served step):

  | | upstream | radium before | radium chained |
  |---|---|---|---|
  | verify pass, first launch to last | 31.67 ms | 33.23 ms | 32.23 ms |
  | of it with no kernel running | 0.06 ms | 1.53 ms | 0.02 ms |
  | launches chained / unordered, of 594 | 585 / 579 | 429 / 174 | 589 / 589 |
  | drafter query pass | 2.92 ms | 3.02 ms | 3.04 ms |
  | drafter context pass | 0.29 ms | 0.31 ms | 0.30 ms |

  The gap was never the kernels' own time: radium's plain kernels between chained ones (the
  rotating norm quantiser, 128 a step; the gate's; the attention's norm and store) each put a
  barrier back, and the a|b projection on its second lane ordered the update behind a join. Those
  kernels already had chained forms; their rows were not on the chainable list.
- **What is left** is the fused kernel's 12 us against upstream's, 48 times a step: 0.56 ms,
  which is the whole of the remaining 32.23 against 31.67.
- Without the packet processor's acquire the step is slower here (37.10 ms), not faster as
  upstream reports; not looked into, and left off.
- Chaining does nothing for Swift's MXFP4 container (34.11 against 33.89 ms): its GEMMs have no
  chained forms.

## Parity, by upstream's definition (2026-11-30)

Upstream's guide states what it holds itself to: a configuration's output is byte-identical
across runs and restarts; speculation leaves the sampled law the target's, and greedy text is the
unspeculated run's "up to the last-bit differences a different row count makes to the logits", so
a different window, block or batch shape can give a different token at a near-tie; on an idle
server. Both engines, the same file, greedy, the eight prompts at 256 tokens (`texts.py`), by
where two runs' texts first differ:

| compared | radium: identical of 8 | first differences (characters) | upstream: identical of 8 | first differences |
|---|---|---|---|---|
| the same configuration, run twice (chain 7; tree 15) | 8; 8 | none | not rerun here | |
| tree 15, chained launches on against off | 8 | none | | |
| no drafter against chain of 7 | 0 | 808 962 933 202 35 213 133 500 | 1 | 199 599 878 - 656 392 455 770 |
| no drafter against tree of 15 | 1 | 708 962 582 202 144 213 - 500 | 4 | 751 - - - - 193 455 500 |
| chain of 7 against tree of 15 | 2 | 708 - 582 - 35 301 133 783 | 2 | 199 599 878 - 656 193 - 500 |

- Run to run, radium is byte-identical, and the fused kernel and chaining changed no byte.
- Across verify shapes both engines' greedy text moves, in most prompts within 256 tokens, as
  upstream's guide says it may. radium's moves in more prompts (7 or 8 of 8 against 4 to 7) and
  sometimes sooner (35 and 133 characters in, where upstream's earliest is 193).
- So radium meets upstream's definition in kind, and is more sensitive to the shape in degree.
  Which kernel carries that is not found yet: a text comparison shows where a near-tie fell, not
  how far apart the logits were. The next measurement is the logits of the same tokens through
  one row, eight rows and a tree, kernel by kernel.
- The two engines' texts differ from each other at every setting (0 to 2 of 8 identical), which
  is expected: the delta net's tree update, the head and the attention are different kernels.

## Chained rows (2026-11-30)

Upstream chains 174 rows, radium 115 before this. Thirty rows radium has were chained upstream
only. Ten are chained now, on upstream's kernels for them (`rope_bf16`, `gemm_w2a8_nt`,
`qkv_norm_rope_h128_bf16`, `ple_gate_bf16`, `ple_conv_bf16`, `ngram_ids_i32`, `hc_enter_bf16`,
`mtp_enter_bf16`, `mtp_enter_e4m3`), and Swift's MXFP4 container gives the same bytes. On the test
file the step did not move (36.04 against 35.88 ms): the rows that mattered were already chained.

Not chained yet, each needing a chained form written in a file radium has changed: `silu_mul_bf16`,
`gelu_mul_bf16`, `act_mul_bf16`, `quant_act_i8g`, `rope_table_f32`, `logit_rerank_i8` / `_iqr`,
`gdn_conv_recurrent_update_had` (the chain fold), `moe_gemm_bf16`, `moe_gather_inv_bf16`,
`router_sigmoid_topk_scatter_f32`; and rows radium has no kernel for (the two-rank collectives, the
h128 and wider-gqa attention decodes). Radium's own chained kernels all take the full wait where
upstream uses the cheaper one in 15 files; not changed yet.

### The remaining rows (2026-11-30, `68f7dd96`)

The rest of the rows upstream chains and radium has a kernel for are chained too, each written in
radium's own file the way upstream writes it: `silu_mul_bf16`, `gelu_mul_bf16`, `act_mul_bf16`,
`rope_table_f32`, `quant_act_i8g`, `logit_rerank_i8` / `_iqr`, the chain fold's `_had` row,
`moe_gemm_bf16` (with its run map), `moe_gather_inv_bf16`, `router_sigmoid_topk_scatter_f32`, and
the attention decodes at h128 gqa2/4/8 and h256 gqa4/8/12; the gqa6 decode rows, listed before,
now launch their chained kernels. Not chained: rows radium has no kernel for (the two-rank
collectives, relative-position and windowed decodes).

On the card, the same bytes before and after, no hang, and no change in step time:

| run | ms/step greedy / temp 1 | hashes |
|---|---|---|
| Inkling 2 Mini x8-df2, before | 18.41 / 16.38 | e79ab27b71ff / 4fd4d77b6603 |
| Inkling 2 Mini x8-df2, after | 18.40 / 16.52 | the same |
| Swift MXFP4, default and `RADIANCE_Q35_CHAIN=1` | 34.00 / 34.17 and 34.02 / 34.18 | c54a92b10f33 / b73bb15a600d, as before |
| the IQ4R-L file, chained | 35.99 / 36.19 | 2e4c5f15574f / 20494bff6664, as before |

Chaining coverage is no longer where the remaining gap to upstream is (36.0 against 35.3 ms): the
fused delta-net kernel (70 against 58 us, 48 a step) and the full wait where upstream takes the
cheaper one are what is left.

### Ahead of upstream (2026-11-30, `8c8ecc3d`, `3d6bb5a3`)

The fused tree kernel issues every global read of the step up front and parks it in LDS, replays
one row ahead, computes the root-path masks and decay sums a lane a row, and uses LDS-only
barriers: 67.0 -> 50.7 us a launch by launch stamps with the chain wait subtracted (upstream's
53.8 the same way). The chained kernels take the vector-cache wait wherever the compiled kernel
has no scalar load behind it (upstream's `tests/chain_scalar_audit.py`: 1048 kernels, 0 with one);
that change alone moved nothing measurable. The same bytes everywhere.

| run | ms/step greedy / temp 1 before | after | tok/s after |
|---|---|---|---|
| the IQ4R-L file, chained, tree temp 1.5 | 35.99 / 36.19 | 34.53 / 34.86 | 119.8 / 115.4 |
| upstream on the same file (measured 2026-11-30 earlier, not in this window) | | 35.30 / 35.53 | 115.8 / 110.6 |
| Swift MXFP4, default | 34.00 / 34.17 | 33.42 / 33.59 | 139.9 / 123.3 |
| Inkling 2 Mini x8-df2 | 18.40 / 16.52 | 18.55 / 16.59 | unchanged |

What is left against upstream is on the host, not the card: radium's verify pass is now 30.95 ms
against upstream's 31.87, but radium idles about 1.6 ms a step between passes (verify end to the
drafter's context pass 1.17 ms against 0.28; drafter query to verify 0.45 against 0.06). That is
core's work between passes (acceptance, sampling, the next tree, uploads), not yet instrumented.

## To match or beat

1. The fused delta-net tree kernel with the rotated quantise in it (upstream's
   `gdn_conv_recurrent_update_had_tree`, or the same fusion of radium's own pair): 1.56 ms.
2. Upstream's launch path (chained forms, no packet acquire; the chained-wait fix 8f2e511f first):
   the remaining 0.35 ms.
3. Tree temperature 1.5 as the default for this drafter.
4. Beyond a match: a verify wider than 16 rows (the delta net's replay layout).
5. Before Swift can move: the Pi adapter on rotated weights, and the conversion itself (the
   abliterated source, calibration of a 52 GiB model on one 32 GB card in stages).
