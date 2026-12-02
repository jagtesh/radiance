# Quantising a model on this machine: what worked, what did not, how to make it fast

A working record, written 2026-12-02 after converting Swift (Qwen3.8-27B, abliterated), Krea 2 and
MOSS on one R9700 (32 GB). The measured outcomes are in `results/swift-iq4r-l/`,
`results/paroquant-vs-iq4r-l/`, `results/krea2-iq4r-l/`, `results/krea2-iq8r/` and
`results/moss-formats/`; this page is the method. Update it when a step changes.

## Which format, by what we measured

| model kind | serve | why |
|---|---|---|
| LLM (Swift, 27B) | **IQ4R-L** (IQR-V4: rotated trellis, GPTQ) | mean KL against fp8 0.0101, against 0.0344 for ParoQuant int4 and 0.0686 for MXFP4 round-to-nearest; smallest file; 8-10% slower decode than MXFP4, faster prefill with an adapter |
| image DiT (Krea 2, MOSS) | **IQ8R-256** where the VRAM allows, else MXFP4 | IQ8R matches bf16 at every detail scale. IQ4R-L on Krea 2 scored well on PSNR but looked worse than MXFP4 to the eye (less texture at 4-16 px, +8% pixel-scale speckle); cause not found |

- ParoQuant (learned Givens rotations) sits between MXFP4 and IQ4R-L on quality for Swift and is
  the slowest of the three (38.5 ms a step against 35.1 and 33.4); its adapter path costs 62 ms a
  step. Keep the data point; do not re-try it for an LLM without a new reason.
- PSNR against bf16 is not a quality measure for image models: look at the pictures, and at band
  energy by scale (`results/krea2-iq4r-l/README.md`). KL against a reference is the measure for
  LLMs; `benchmarks/usecase-bench` passes everything at this size and does not separate formats.
- Drafter acceptance fell on both calibrated Swift trunks (25.1% to about 22.7% a proposal) with
  the same drafter bytes. Not explained; it is part of the decode gap.

## Rules that cost us time when broken

1. **Nothing compute-heavy on the CPU.** `rad-convert --gpus 0` always. As of 2026-12-02 every
   fitter has a card path: `gptq` and the trellis, `paroquant`, `autoround`, `rtn rule=search`.
   If a step has none, build it first (`libquant/lq_*_gpu.hip` are the patterns). State the device
   and the expected time before each long step, and watch `gpu_busy_percent` to confirm.
2. **Do not build a bf16 container to calibrate from.** If the bf16 model fits the card, serve the
   checkpoint directory as it stands (the engine reads safetensors). If it does not, calibrate from
   the largest form that does: block fp8. Running bf16 from disk is not needed.
3. **Check what already exists before a GPU run** (`results/`, `experiments/`), and note which
   production workers were up; stop them only through the manager, at in-flight 0; restore exactly
   those.
4. **Disk.** The source (2x the fp8 size), the calibration model and the Grams are on disk at
   once. For 27B: 52 + 27 + 47 GiB. Delete the calibration model as soon as the Grams and the KL
   reference are recorded; delete the Grams only when every fit that needs them is verified.

## The LLM pipeline (Swift, 27B): steps, device, time

All from a test build (never `build/`), under `flock /tmp/radiance-gpu-experiments.lock`.

| step | device | time | command / note |
|---|---|---|---|
| download source | network | ~8 min for 52 GB | `hf download <repo> --revision <sha> --include "*.safetensors"`; check each shard's size |
| fp8 calibration model | **host** (the one remaining host step) | 6 min, ~5 cores | `data/recipes/q38-27b-fp8block-calib.recipe`, plain rounding, no search. Most of the time is the per-weight error report: a candidate to move to the card or to skip |
| Grams | GPU | 4 x 5.3 min (16 layers a run; 786 MB of host accumulators a layer) | `radiance --no-config --model FP8.rad ... --calib-corpus experiments/qwen35-quant/calib.jsonl --calib-dir RAW --calib-layers LO:HI`, then `tools/calib_pack.py RAW GRAMS`. 128 documents, 262,144 tokens; 47 GiB packed |
| KL reference | GPU | 1 min | same container, `--kld-record DIR --kld-corpus experiments/qwen35-quant/corpus.jsonl --kld-top 256`. 33 MB; kept at `models/swift-abliterated/kld-ref-fp8` |
| IQ4R-L fit | GPU | 1 h 15 min, 28 GB host RSS | `tools/vhead.py` (13 s) then `CALIB=GRAMS rad-convert VHEAD --draft-model DRAFT --recipe data/recipes/swift-1.5-abliterated-iq4r-l-df2.recipe --reuse OLD.rad --gpus 0 --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128` |
| ParoQuant int4 fit | GPU | 19 min, 29 GB host RSS | `data/recipes/q38-27b-paro-fit-int4-df2.recipe`, `--gpus 0`, the fp8 `--set` keys |
| measure | GPU | ~6 min a configuration | `experiments/swift-iq4r/meas.sh NAME MODEL CONF [SERVED]`; KL 30-55 s |

The exact command lines are in `results/swift-iq4r-l/README.md`, "How it was made".

### Things to know

- **Grams.** The engine writes packed upper triangles; libquant reads them as `RADGRAMP` (commit
  14b929d1). Before that, calibrated recipes silently rounded to nearest: after any fit, grep the
  log for "rounded to nearest" and "fitted on the host" and treat a hit as a failure.
- **Calibration taps** exist for `qwen35_bf16`, for `qwen35_fp8` with an int8 or E4M3 trunk
  (688c7cc4) and for `krea2` (3d2d360d). A new architecture needs its taps first.
- **The drafter is copied, not re-fitted**: `--reuse` of a container that already holds it (now
  the IQ4R-L container; the MXFP4 one is gone) copies it bit for bit. `--reuse` matches on
  encoding, quantiser, options and shape, including the `calib=` path string, never on source
  bytes: use it only with the same source and calibration.
- **The vocabulary head's classes** for IQ4R-L are the stock model's
  (`data/vhead/q38-27b-vhead-4.5.cls`), not re-derived for the fine-tune.
- **Serving.** IQ4R-L runs on `arch/qwen35_w8a8`; the fast path needs chained launches and tree
  temperature 1.5 (options in `[model:radiance-swift]`). A text LoRA attaches to the rotated
  linears (A re-expressed once at load: A·H/128 for Hadamard, A·T for Givens).
- **The disk-streaming reader** for checkpoints and dense layers (5e99cbff, 207774e7) is on main
  but has only host tests; it has never run a real model on the card.

## The image pipeline (Krea 2, MOSS)

- bf16 Krea 2 (26 GB) fits the card with a trimmed conf (generate only, 1M pixels, no LoRA pools),
  so Grams come from bf16 directly: `RADIANCE_CALIB_DIR`, 12 prompts, the 28 blocks in stages
  (`RADIANCE_CALIB_LAYERS`, 43 GB of Grams, ~6.5 min a stage).
- Staging a ComfyUI checkpoint: `tools/stage_krea2_quark.py`; the VAE decoder is appended after
  conversion with `scripts/add-vae-decoder.py`.
- IQ8R (`rtn ... rule=search transform=fwht128`) took 4 to 9 minutes on the host; the card path
  now exists (byte-identical planes) and is estimated at under 2 minutes, not yet timed end to end.
- LoRA and LoKr on rotated weights work, with int8 fast paths (`core/lora/int8.*`); LoKr needs the
  block-diagonal grouping (5fba155f).
- Known open bugs: `rad-convert` crashes on a trellis rule with `tcq_order=1` and no `calib=`
  (`libquant/lq_registry.cpp:169`); an f32 Gram can go indefinite.

## Ideas to make it faster next time

- Move the fp8 calibration conversion to the card or drop its error report (the last host step).
- Record all 64 layers' Grams in fewer runs: the limit is host accumulator memory, not the card.
- The IQ4R-L fit is the long pole (75 min); the card was 88% busy, so the trellis search itself is
  the place to look.
- Both fits peak near 28 GB of host RAM (two weights at once): with production up, check `free -g`.
