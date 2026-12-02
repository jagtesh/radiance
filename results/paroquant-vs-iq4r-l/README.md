# ParoQuant int4 against IQ4R-L, on Swift 1.5 itself (2026-12-02)

The question: would ParoQuant (z-lab, ICLR 2026: a channel scaling and 8 rounds of independent Givens
pair rotations inside each 128 columns, then fine-tuned rounding) beat IQ4R-L for Swift? The planned
test on the base model's released PARO file was dropped for a direct test: both formats fitted to the
abliterated Swift 1.5 checkpoint, on the card, against the same Grams, with production's drafter,
measured the same way. No base-model release was downloaded.

Setup, commands and wall times: [../swift-iq4r-l/README.md](../swift-iq4r-l/README.md). In short:

- **Same calibration for both**: Grams of every linear's input recorded from a block-fp8 form of
  Swift (`data/recipes/q38-27b-fp8block-calib.recipe`), 262,144 tokens of C4 (`experiments/
  qwen35-quant/calib.jsonl`); the bf16 model does not fit the 32 GB card. **The KL reference is that
  fp8 model, not bf16.**
- **ParoQuant int4**: `data/recipes/q38-27b-paro-fit-int4-df2.recipe`, libquant's `paroquant` on
  the card (200 Adam steps of rotations and scales, then 100 AutoRound steps, a fused projection's
  parts rotated alone): 19 min 22 s. u4 codes, an f16 scale and a u8 zero a 128 of K, the rotations
  as givens tables; served by `qwen35_fp8` (`givens_rotate` + `gemm_nt_q` at w4a16_asym).
- **IQ4R-L**: `data/recipes/swift-1.5-abliterated-iq4r-l-df2.recipe` (IQR-V4: fwht128 rotation,
  GPTQ in act order into a 2^16-state trellis, 4/5/6-bit widths by band, a vocabulary-weighted head
  and a 3-bit embedding): 1 h 14 min. Served by `qwen35_w8a8`.

| | ParoQuant int4 | IQ4R-L | MXFP4 (production, for scale) |
|---|---|---|---|
| bits a weight, trunk linears / whole text model | 4.481 / 5.203 | 4.833 / 4.793 | 4.250 / 4.994 |
| mean KL vs fp8 / p99 | 0.0344 / 0.394 | **0.0101 / 0.092** | 0.0686 / 0.687 |
| top-1 agreement | 92.4% | **95.4%** | 89.4% |
| decode, no adapter: greedy / temp 1 tok/s | 114.9 / 103.5 | **124.6 / 112.8** | 141.9 / 125.1 |
| ms a step greedy | 38.47 | 35.05 | 33.41 |
| decode with the Pi adapter: greedy / temp 1 tok/s | 44.2 / 39.8 | **103.0 / 97.2** | 113.4 / 106.0 |
| prompt tok/s, no adapter / Pi | 5,935 / 3,654 | **6,805 / 4,884** | 7,009 / 3,681 |
| usecase-bench temp 1, no adapter / Pi | 78/78, 77/78 | 78/78, 78/78 | 78/78, 78/78 |
| VRAM weights, KV capacity (tokens) | 16.58 GiB, 329,728 | 16.87 GiB, 315,392 | 15.80 GiB, 356,352 |

**Answer: no.** On this model ParoQuant int4 halves MXFP4's error but has 3.4 times IQ4R-L's mean KL
and four times its p99, at 8% lower decode speed without an adapter, while storing fewer bits in
the trunk (4.48 against 4.83; IQ4R-L is smaller overall because it also compresses the embedding and
the head). With production's Pi adapter, ParoQuant runs at 43% of IQ4R-L's speed: the adapter path
on givens-rotated linears costs about 62 ms a step, against 6 ms on IQ4R-L and MXFP4.

Caveats:

- One calibration corpus and one fit each, default hyperparameters for both. ParoQuant's fit is
  z-lab's recipe as libquant implements it (`docs/TOOLS.md`); z-lab's own trainer was not run. Its
  rotation stage keeps its last parameters, and its loss is logged on a different subset of rows
  each step, so how far the 200 steps converged per weight is not visible from the logs.
- A ParoQuant release of a bigger width (z-lab's M2XFP4 or 5-bit forms) was not tried; the 5-bit
  variant would cost more bits.
- KL is against fp8, which both calibrated containers saw as their inputs; against bf16 every
  number would move, MXFP4's most (it is uncalibrated).
- usecase-bench does not separate the formats at this size; the one ParoQuant+Pi miss (a sql tool
  call) is one sample.
