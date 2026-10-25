---
license: apache-2.0
language:
- en
pipeline_tag: text-generation
tags:
- quantization
- mxfp4
- m2xfp4
- radiance
- rocm
- amd
- qwen3.8
base_model: Qwen/Qwen3.8-27B
---

<div align="center">

# Qwen3.8-27B-DFLASH2-PARO-M2XFP4

**4.25 bits per weight · metadata-augmented MXFP4 · fine-tuned under the grid**

![bits](https://img.shields.io/badge/bits%2Fweight-4.25-7aa2f7)
![top1](https://img.shields.io/badge/top--1%20vs%20bf16-94.15%25-9ece6a)
![kl](https://img.shields.io/badge/full--vocab%20KL-0.0211-9ece6a)
![gsm8k](https://img.shields.io/badge/GSM8K-94.0%25-9ece6a)
![engine](https://img.shields.io/badge/engine-radiance-e0af68)
![gpu](https://img.shields.io/badge/GPU-1%C3%97%20R9700-ed1c24)

A radiance `.rad` container of **Qwen3.8-27B** quantised to **M2XFP4** ([arXiv 2601.19213](https://arxiv.org/abs/2601.19213)): MXFP4 blocks plus a learned per-subgroup metadata plane and learned Givens rotations, with the weights fine-tuned *under the quantisation grid* (ParoQuant, 1 epoch, 256 calibration samples, donor rotations frozen). Every plane imports byte-exact from the fine-tuned checkpoint — nothing is re-quantised at pack time.

</div>

---

## Highlights

- **94.15 % top-1 agreement** with the bf16 model over 32,367 full-vocabulary positions — the best any 4-bit class has measured on this harness
- **KL 0.0211** mean / 0.0063 median vs bf16 — **−39 %** against the RTN start point at identical bits
- **GSM8K 94.0 %** (200 questions, custom harness, temperature 0)
- **83 tok/s** single-stream on one Radeon AI PRO R9700 with the built-in depth-7 DFlash2 drafter; 405 tok/s at 8 concurrent streams
- Soak-tested: 1,019 abort-heavy rounds, **zero faults**
- Single 32 GB GPU; no tensor-parallel split needed (the per-piece rotations make it single-GPU by design)

## Quality ladder (KL vs bf16)

| Model | KL | Top-1 | GSM8K |
|---|---:|---:|---:|
| PARO-MXFP6 ᵛ | 0.0091 | 95.28 % | — |
| Qwen3.8-27B-FP8 ᵛ | 0.0117 ᵃ | — | 97.4 % |
| **PARO-M2XFP4** | **0.0211** | **94.15 %** | **94.0 %** |
| M2XFP4 | 0.0348 | 92.39 % | 92.5 % |
| PARO-MXFP4 (Launch80) ᵛ | 0.0423 | 90.59 % | — |
| mxfp4 (stilldeadcode) | 0.0600 | 89.78 % | — |

*ᵛ = measured with vLLM; unmarked = radiance. KL: full-vocabulary mean over 32,367 positions for radiance, top-256 over 11,101 for vLLM; ᵃ median over top-128 from the [published shootout](https://huggingface.co/Qwen/Qwen3.8-27B/discussions/192). DFlash2 and MTP variants share these numbers — the drafter changes speed only, never the weights.*

## Benchmark (BetterBench 0.6.1)

Radiance on one R9700 (gfx1201, PCIe 2c:00), 32k context, fp8 KV, 16 sequences, t07 sampling (0.7 / 0.95 / 20), 10 passes per category, acceptance 37.5 % at draft depth 7.

| Decode, single stream | tok/s |
|---|---:|
| chat | 66.1 |
| code | 95.8 |
| file_edit | 115.3 |
| json | 130.8 |
| math | 136.4 |
| prose | 71.7 |
| reasoning | 68.3 |
| summarization | 117.0 |
| **mean** | **100.2** |

| Concurrency | aggregate tok/s |
|---|---:|
| 1× | 85.8 |
| 2× | 163.0 |
| 4× | 267.1 |
| 8× | 362.1 |

| Prefill depth | tok/s |
|---|---:|
| 2k | 2 424 |
| 8k | 2 785 |
| 16k | 2 747 |
| 32k | 2 651 |

Raw run: [`benchmarks/betterbench.json`](benchmarks/betterbench.json) · report: [`benchmarks/betterbench.html`](benchmarks/betterbench.html).

## Run it

> **Single-GPU only.** M2XFP4 stores a learned rotation per projection, which a tensor-parallel shard cannot cut, so radiance refuses `--tp > 1` for these containers ("its rotation is per projection and is not cut by a tensor-parallel shard"). Serve on one card; the trunk fits a single 32 GB R9700 at 32k context with fp8 KV, or a single sequence at the full 262 144-token window.

> **Engine branch:** M2XFP4 support lives on the radiance `m2xfp` branch (upstream PR [StillDeadcode/radiance#203](https://codeberg.org/StillDeadcode/radiance/pulls/203)) until it merges.
>
> ```bash
> git clone https://codeberg.org/hugypufy/radiance
> cd radiance && git checkout m2xfp
> ./build.sh -b build-r4d
> ```

```bash
radiance --model Qwen3.8-27B-DFLASH2-PARO-M2XFP4.rad \
  --radiance-home radiance_home \
  --host 0.0.0.0 --port 8000 \
  --max-num-seqs 16 --max-model-len 32768 \
  --host-pool-mib 10240
```

- OpenAI-compatible API: `POST /v1/chat/completions`, `/v1/completions`, `/v1/models`
- Speculative decoding: on by default (the container states its depth-7 operating point); `--num-speculative-tokens N` overrides
- `--host-pool-mib 10240` pins ~10 GB of weights in host RAM so the 21 GB container fits a 32 GB card alongside a 32k KV pool
- Engine: [radiance](https://codeberg.org/StillDeadcode/radiance), gfx1201 (RDNA4) kernels
- Build radiance with media decoding (`RAD_WITH_FFMPEG`) for image and video inputs; `--max-source-pixels` bounds the resize (default auto: 4,194,304 px, 16,384 patches a pass)

## Quantisation details

**Scheme** — M2XFP4 — e2m1 codes, e8m0 per-32 scales, u8 per-subgroup metadata, learned Givens rotations  
**Effective bits** — 4.25 b/w  
**Fine-tune** — ParoQuant grid-aware FT: 1 epoch, 256 samples, batch 4, donor rotations frozen; three variants trained (seed 0/1, kernel/exact fold), this one won  
**Packing** — `rad_pack_m2xfp4.py`: codes / scales / metadata / rotation imported byte-exact, verified against the checkpoint  
**Vision** — 27-block bf16 tower — images and video in chat requests  
**Drafter** — DFlash2, m2xfp4, depth 7  

## Notes

- Verified with radiance 1.9.0+ on ROCm/gfx1201. The `.rad` format is radiance-only; it is not a transformers checkpoint.
- Benchmarks: single Radeon AI PRO R9700 (32 GB), 250 W cap.
