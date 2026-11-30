# A 27B in IQ4R-L: radium against upstream on the same file, one R9700

2026-11-30. The bar for moving Swift to IQ4R-L is upstream's speed on the same container, matched
or beaten. Test file: upstream's stock `qwen3.8-27b-iq4r-l-v4.rad` (17.4 GiB, DFlash2 drafter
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

## To match or beat

1. The fused delta-net tree kernel with the rotated quantise in it (upstream's
   `gdn_conv_recurrent_update_had_tree`, or the same fusion of radium's own pair): about 1.3 ms.
2. Upstream's launch path (chained forms, no packet acquire; the chained-wait fix 8f2e511f first):
   about 0.7 ms by the launch count.
3. Tree temperature 1.5 as the default for this drafter.
4. Beyond a match: a verify wider than 16 rows (the delta net's replay layout).
5. Before Swift can move: the Pi adapter on rotated weights, and the conversion itself (the
   abliterated source, calibration of a 52 GiB model on one 32 GB card in stages).
