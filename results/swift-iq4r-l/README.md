# Swift 1.5 (abliterated) at IQ4R-L, ParoQuant int4 and MXFP4 (2026-12-02)

Production Swift serves `swift-1.5-abliterated-mxfp4-df2.rad` (MXFP4 trunk, round to nearest, no
calibration). Two calibrated 4-bit containers of the same abliterated model were built on the card
and measured against it, all three with production's 16-row DFlash2 drafter (the same bytes: the
draft head hashes alike in all three):

- `models/swift-abliterated/swift-1.5-abliterated-iq4r-l-df2.rad` -- IQ4R-L-V4 (rotated trellis
  GPTQ, `data/recipes/swift-1.5-abliterated-iq4r-l-df2.recipe`), served by `qwen35_w8a8`.
- `models/swift-abliterated/swift-1.5-abliterated-paro-int4-df2.rad` -- ParoQuant int4 fitted here
  (`data/recipes/q38-27b-paro-fit-int4-df2.recipe`), served by `qwen35_fp8` with the givens kernels.
  Its comparison with IQ4R-L is in [../paroquant-vs-iq4r-l/README.md](../paroquant-vs-iq4r-l/README.md).

**Calibration and the quality reference are block FP8, not bf16.** The bf16 model (52 GiB) does not
fit the 32 GB card, and streaming it from disk was ruled out; the Grams both fits read and the KL
reference were recorded from a block-fp8 container of the same checkpoint. KL below is
KL(fp8 || candidate), not against bf16.

radiance.conf was not changed: production still serves MXFP4.

## The table

One engine by hand from the qbench build at main 6cf14a27, card otherwise idle (every production
worker stopped through the manager), radiance.conf's `[model:radiance-swift]` (262144 context, fp8
KV, 15-node tree over the 16-row block), `RADIANCE_Q35_CHAIN=1` (chained launches) and
`RADIANCE_DFLASH_TREE_TEMP=1.5`; the fused delta-net tree kernel is the default. Decode: eight
prompts at 256 tokens (`experiments/inkling-kernels/measure_steps.py`), greedy seed 1 and
temperature 1 seeds 1-3. Outcomes: `benchmarks/usecase-bench` at temperature 1, seeds 1-3, replies
uncapped (26 tasks x 3). "Pi" is production's adapter (`models/loras/qwen3.8-27b-pi-adapted`,
rank 32), requests naming `radiance-swift-pi`.

| | MXFP4 (production) | ParoQuant int4 | IQ4R-L |
|---|---|---|---|
| bits a weight, trunk linears / whole text model | 4.250 / 4.994 | 4.481 / 5.203 | 4.833 / 4.793 |
| file | 19.38 GB | 20.08 GB | 18.70 GB |
| **mean KL vs fp8** (16,320 positions, wikitext-2) | 0.0686 | 0.0344 | **0.0101** |
| KL p99 / p99.9 | 0.687 / 2.33 | 0.394 / 1.57 | 0.092 / 0.335 |
| top-1 agreement with fp8 | 89.4% | 92.4% | **95.4%** |
| perplexity ratio to fp8 | 1.036 | 0.995 | 0.999 |
| greedy: tokens a step, ms a step, tok/s | 4.741, 33.41, **141.9** | 4.420, 38.47, 114.9 | 4.367, 35.05, 124.6 |
| temperature 1: tokens a step, ms a step, tok/s | 4.200, 33.57, **125.1** | 4.000, 38.63, 103.5 | 3.979, 35.28, 112.8 |
| drafter acceptance a proposal, greedy / temp 1 | 25.1% / 21.4% | 22.9% / 20.1% | 22.6% / 20.0% |
| usecase-bench, temperature 1 | 78/78 | 78/78 | 78/78 |
| prompt tok/s, long-document tasks | 7,009 | 5,935 | 6,805 |
| VRAM: weights / KV pool | 15.80 / 14.73 GiB | 16.58 / 13.92 GiB | 16.87 / 13.47 GiB |
| KV capacity (tokens of context the pool holds) | 356,352 | 329,728 | 315,392 |
| **with the Pi adapter**: greedy ms, tok/s | 40.04, 113.4 | 100.56, 44.2 | 41.01, 103.0 |
| with Pi: temperature 1 ms, tok/s | 40.25, 106.0 | 100.71, 39.8 | 41.34, 97.2 |
| with Pi: usecase-bench, prompt tok/s | 78/78, 3,681 | 77/78 (one sql tool call), 3,654 | 78/78, 4,884 |
| with Pi: KV capacity | 345,088 | 316,416 | 303,104 |

- MXFP4 here reproduces the brief's production figures (33.41 / 33.57 ms against 33.4 / 33.6);
  its text hashes differ from c54a92b10f33 / b73bb15a600d because tree temperature 1.5 is on.
- IQ4R-L takes 1.6 ms longer a step (35.05 against 33.41) and makes fewer tokens a step (4.37
  against 4.74): 12% fewer tok/s greedy, 10% at temperature 1; with Pi, 9% and 8%.
- The drafter accepts less on both calibrated trunks than on MXFP4 (22.6% against 25.1% a
  proposal). Not explained here. The drafter is production's, and its draft head is a 2-bit copy of
  the bf16 head whose top candidates are rescored against the target's own head: an fp8 head in the
  MXFP4 and ParoQuant files, the vocabulary-weighted trellis head in IQ4R-L.
- usecase-bench passes everything for every container: at this size it does not separate them,
  as its README says. The KL rows are the quality signal.

## The Pi adapter

It loads and applies on all three containers from main 6cf14a27: "192 weights carry adapters ...
'radiance-swift-pi' in slot 0 -- 256 modules, rank 32". On IQ4R-L it attaches to the rotated
(fwht128) linears; the gated gate|up fold is declined for a targeted weight and the unfused
`gemm_nt_q` carries the adapter. Its cost per step: MXFP4 +6.6 ms, IQ4R-L +6.0 ms, ParoQuant
+62 ms (the adapter path on givens-rotated linears; another agent added it today).

## How it was made (commands, device, wall time)

All under `flock /tmp/radiance-gpu-experiments.lock`, the test build `.claude/worktrees/qbench/build`
(`$Q`), scratch `$S=/tmp/swift`.

1. **Source.** `grimlee/Swift-1.5-Qwen3.8-27B-Abliterated` at 0e35abf5, 18 shards, 55,563,006,776
   bytes, each shard's size checked against its header (`models/swift-abliterated/source/`).
2. **FP8 calibration container** (host, light: plain round to nearest, no search; 6 min 7 s wall,
   502% CPU, 7.3 GB RSS; 27.12 GiB):
   `rad-convert models/swift-abliterated/source --recipe data/recipes/q38-27b-fp8block-calib.recipe --max-spec 0 --set quantization_config.quant_method=fp8 --set quantization_config.fmt=e4m3 --set "quantization_config.weight_block_size=128 128" --set quantization_config.activation_scheme=dynamic -o $S/swift-fp8-calib.rad`
3. **Grams** (GPU, ~94% busy): `qwen35_fp8`'s calibration taps (new, commit 688c7cc4: each linear's
   input from the E4M3 pair its GEMM reads, the model's own domain; the head's input from the final
   norm), `experiments/qwen35-quant/calib.jsonl` (C4 en, 128 documents, 262,144 tokens), four runs of
   16 layers (host memory: 786 MB of accumulators a layer), 312 / 316 / 325 / 317 s:
   `radiance --no-config --model $S/swift-fp8-calib.rad --kernels libr4d --tp 1 --kv-cache-dtype bf16 --max-model-len 4096 --max-num-seqs 4 --max-num-batched-tokens 4096 --num-speculative-tokens 0 --vram-reserve-mib 1024 --calib-corpus experiments/qwen35-quant/calib.jsonl --calib-dir RAW --calib-layers LO:HI`,
   then `tools/calib_pack.py RAW $S/grams-fp8` (RADGRAMP packed upper triangles, commit 14b929d1).
   Result: 64 layers + lm_head input, 257 files under 337 converter names (hard links for shared inputs), 47 GiB.
4. **KL reference** (GPU, 56 s): the same container, `--kld-record $S/kld-ref-fp8 --kld-corpus experiments/qwen35-quant/corpus.jsonl --kld-top 256` (`$S/kld.sh`), 16,320 positions.
5. **ParoQuant fit** (GPU, 19 min 22 s wall, card 59% busy on average, host 406% CPU, peak RSS 28.9 GB):
   `CALIB=$S/grams-fp8 OMP_NUM_THREADS=16 rad-convert models/swift-abliterated/source --draft-model models/swift-abliterated/draft --recipe data/recipes/q38-27b-paro-fit-int4-df2.recipe --reuse models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad --gpus 0 --set quantization_config.quant_method=fp8 --set quantization_config.fmt=e4m3 --set 'quantization_config.weight_block_size=128 128' --set quantization_config.activation_scheme=dynamic -o models/swift-abliterated/swift-1.5-abliterated-paro-int4-df2.rad`.
   400 parts fitted on the card, none rounded to nearest or fitted on the host; `--reuse` copied
   813 weights (6.00 GiB, the drafter among them).
6. **IQ4R-L fit** (GPU, 1 h 14 min 30 s wall, card 88.5% busy, host 234% CPU, peak RSS 27.6 GB):
   `python3 tools/vhead.py models/swift-abliterated/source $S/vhead data/vhead/q38-27b-vhead-4.5.cls` (13 s), then
   `CALIB=$S/grams-fp8 OMP_NUM_THREADS=16 rad-convert $S/vhead --draft-model models/swift-abliterated/draft --recipe data/recipes/swift-1.5-abliterated-iq4r-l-df2.recipe --reuse models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad --gpus 0 --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128 -o models/swift-abliterated/swift-1.5-abliterated-iq4r-l-df2.rad`.
   Every trunk linear and the head classes by GPTQ on the card ("factored on the card"); `--reuse`
   copied 763 weights (2.40 GiB, the drafter among them); worst weight error 0.098
   (`blk.15.attn_output`). The vocabulary classes are the stock model's (`q38-27b-vhead-4.5.cls`),
   not re-derived for the abliterated weights.
7. **Measurements**: `experiments/swift-iq4r/meas.sh NAME MODEL CONF [SERVED]` (about 6 minutes a
   configuration, 15 with ParoQuant and Pi) and `$S/kld.sh MODEL NAME` (30-55 s each).

## Problems hit

- The bf16 model does not fit the card. Streaming its overflow from disk needed a file tier for
  checkpoints and for dense layers, which this work added (commits 5e99cbff, 207774e7: the file
  stager reads dense layers from a container or a checkpoint's shards, widening bf16 norms on the
  host). It was then set aside by the owner's call to calibrate from fp8, and never run end to end
  on the card with a real model; it is tested on the host and in `place_test` only.
- libquant read only square Grams (100 GB for this model); the engine writes packed ones. Fixed
  with the RADGRAMP form and `tools/calib_pack.py` (14b929d1).
- `qwen35_fp8` recorded Grams only for an int8 trunk; an E4M3 trunk is added (688c7cc4).
- Production's drafter recipe has `rtn rule=search` on the 248320-row draft head; `--reuse` of the
  production container copies it instead (bytes checked identical).
- The ParoQuant fitter logs its rotation stage's loss on a different subset of rows each step, so
  "step 200 ... output error 1.3 of the first step's" (11 of the first 32 weights above 1) does not
  show a weight got worse; the rotation stage keeps its last parameters, AutoRound its best.
- The manager restarted inkling-2-mini-nofilter on demand during the fits; it was stopped again
  (in flight 0) for the measurements and restarted afterwards.

## Recommendation

**Move Swift to IQ4R-L if a 9-10% decode slowdown is acceptable for the quality.** It is the
closest of the three to the fp8 model by a wide margin (mean KL 0.0101 against MXFP4's 0.0686,
top-1 95.4% against 89.4%, tails five to seven times smaller), its file is the smallest, the Pi
adapter works on it at the same cost as on MXFP4, and it serves through production's settings. It
costs, as production serves with Pi, 103.0 / 97.2 tok/s against 113.4 / 106.0, and 12% less KV
capacity (303K against 345K tokens). With the adapter it prefills faster than MXFP4 (4,884 against
3,681 prompt tok/s; a long prompt's first token 4.3 against 5.8 s cold); without it, slightly
slower (6,805 against 7,009).

ParoQuant int4 halves MXFP4's KL but is behind IQ4R-L on quality and speed, and with the Pi adapter
it runs at 40% of production's speed; it is not a candidate until the adapter path on rotated
linears is fast.

## The two switches as radiance.conf options (2026-12-02)

The table above ran with `RADIANCE_Q35_CHAIN=1 RADIANCE_DFLASH_TREE_TEMP=1.5` in the environment.
These are now options a `[model:NAME]` section sets: `chain-launches = auto|on|off` (auto is on for
`qwen35_w8a8` with a DFlash2 drafter) and `draft-tree-temp = 1.5`. The same measurement
(`experiments/swift-iq4r/meas.sh`, which no longer sets either variable), hand-started from the
qbench build at main c620984e, production's section with the IQ4R-L container and the two
options, card otherwise idle:

| | greedy: tokens a step, ms, tok/s, hash | temperature 1: tokens a step, ms, tok/s, hash | usecase-bench, long-document prompt tok/s |
|---|---|---|---|
| IQ4R-L | 4.367, 34.72, 125.8, 63688e59be93 | 3.979, 35.06, 113.5, a340c2a11911 | 78/78, 7,735 |
| IQ4R-L with Pi | 4.223, 41.06, 102.8, 106d1e07065b | 4.018, 41.23, 97.5, 66e308800ff4 | 78/78, 6,774 |

The four text hashes are the environment run's, byte for byte, so the options reproduce it
exactly; the step times are within 0.3 ms of the table's. Startup reports `chained launches: on`,
`--draft-tree-temp 1.5` from the section, `attn-prefill-fp8 both` taken by
`attn_prefill_h256_gqa6_fp8kv_qk8pv8` (the same kernel as on MXFP4: the attention is fp8 KV either
way), and `97 park groups, 97 parkable (16.87 GiB: 1.27 GiB from the container)`: with
`layout-cache = off` the other 15.6 GiB of prepared int8 planes park only to the manager's RAM pool
(`mem-weights-ram`) or the disk spill, as MXFP4's prepared weights do. Parking itself cannot be
ordered on a hand-started engine (`no_manager`), so it and `mem-vram-blocks` are unverified here.
