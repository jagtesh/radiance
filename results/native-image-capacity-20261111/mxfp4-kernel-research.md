# R9700 MXFP4 W4A8 kernel research

Status: source and existing receipt review, 2026-11-11. No new GPU benchmark
or production dispatch change. Startup phase timing is being measured separately.

## Hardware and the existing path

AMD identifies the R9700 as RDNA4/gfx1201. Its [dense WMMA builtin list](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/docs-1.0.0/compiler-builtins/rdna/rdna4-dense-wmma-builtins.html) includes FP8/BF8 and integer INT4, but does not list FP4 matrix operands. INT4 arithmetic is not E2M1 FP4 arithmetic. CDNA4/gfx950 has separate scaled MX matrix instructions; AMD distinguishes those from gfx1201 WMMA in its [architecture notes](https://github.com/AMD-AGI/GEAK/blob/main/kernel_workflow/knowledge/triton_optimization.md).

The frozen Qwen image graph selected R4D dense MXFP4 rows, including tiled
GEMM for large M. The [local audit](load-layout-audit/audit.json) and
[disassembly receipt](load-layout-audit/instruction-proof.json) identify
`v_wmma_f32_16x16x16_fp8_fp8` in the selected code object. The tiled HIP
source folds and unpacks packed E2M1 weights at inference, then issues FP8
WMMA; the actual 4-bit weight storage and associated bandwidth saving remain.
This runtime unpack is a separate operation from the CPU load-time relayout
of canonical `.rad` codes and scales into the selected row's fragment layout.
Neither the source nor the disassembly establishes how much startup time that
relayout costs. Measure the critical path and any resource contention before
attributing startup delay to it.

The actual Qwen dense shapes are (N,K)=(12288,4096), (4096,4096),
(24576,4096), and (4096,12288); large image passes use M=1600, 2560,
4096 or a bounded reference segment, while text passes can be much smaller.
The current contract uses packed E2M1 weights with E8M0 per 32 K, E4M3
activations with F32 per-row or per-128 scales, FP32 accumulation and BF16
output. Kernel compatibility means matching this contract and its numerical
behavior, not merely accepting tensors called FP4.

## Public candidates and boundaries

* [pat883 W4A8 FP8-WMMA package](https://huggingface.co/pat883/w4a8-fp8-wmma) publishes dense gfx1200/gfx1201 kernels. Its [wrapper](https://huggingface.co/pat883/w4a8-fp8-wmma/commit/9fc59f8ecaab40619d97a00f6541dccf34f18a80) describes packed E2M1 support, but its public contract takes FP16 activations, converts E8M0 weight scales to FP16 and returns FP16; some variants prepack weights. Source provenance and license for the underlying kernels, current local compatibility, accuracy and speed remain unverified. It is a research candidate, not a drop-in replacement.
* [AITER AFP4/WFP4 Triton](https://github.com/ROCm/aiter/blob/main/aiter/ops/triton/gemm/basic/gemm_afp4wfp4.py) is MIT-licensed, but uses E2M1 activations as well as weights and therefore changes the current A8 contract. Its architecture gate/configuration must be checked for gfx1201. [Triton's release notes](https://github.com/triton-lang/triton/releases) describe gfx12 scaled-dot lowering through decomposition. AMD labels [AITER on R9700 experimental](https://github.com/ROCm/aiter), with many CK/ASM kernels CDNA-only.
* [FlyDSL's RDNA FP8 GEMM](https://github.com/ROCm/FlyDSL/blob/main/kernels/gemm/rdna_fp8_preshuffle_gemm.py) and [rocWMMA gfx1201 support](https://rocm.docs.amd.com/projects/rocWMMA/en/docs-7.2.4/install/installation.html) are useful FP8-WMMA design references, not verified packed-MXFP4 replacements. AMD's [TransformerEngine](https://github.com/ROCm/TransformerEngine) describes its MXFP4 GEMM route as gfx95x-only. A hipBLASLt FP4 type enumeration is not proof of a compatible R9700 solution.
* [GGZ14/vllm-mxfp4](https://github.com/GGZ14/vllm-mxfp4) reports use of Radiance/libr4d, so its HIP kernel is not independent evidence of a better kernel. [Spry.ai RDNA4 serving](https://github.com/Drgr33nSenior/Spry.ai-rdna4-serving) explicitly describes its published baseline as FP8 weights and its four-bit experiment as KV storage; it is not a published MXFP4 weight kernel.

An eventual canonical-layout candidate must preserve packed weights, E8M0
group scaling, activation-scale handling and the BF16 output contract, and be
compared with the selected tiled row on actual shapes. Local numerical parity
and end-to-end timing are pending; no speed improvement is claimed.
