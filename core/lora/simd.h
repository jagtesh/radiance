/* lora/simd.h -- the host conversions a LoRA stack switch runs over gigabytes, vectorised.
 *
 * A switch reads every adapter's factors (bf16 / f16 / f32), folds strengths in, packs them into
 * the slot (bf16) and, for the generators' fast paths, encodes them for the tuned GEMM rows (block
 * fp8, scaled bf16). Each primitive here is AVX2 + FMA + F16C where the CPU has them (chosen once
 * at run time; the core's baseline is SSE2) and the scalar loop otherwise, and both give the same
 * bits as the scalar conversions in rad_plugin.h (rad_bf16_to_f32, rad_f16_to_f32,
 * rad_f32_to_bf16, rad_f32_to_fp8e4m3), which tests/gen_lora_test.cpp checks.
 */
#pragma once
#include <cstdint>

namespace rad::lora::simd {

/* True when the AVX2 forms run (for logs and tests). */
bool vectorised();

/* dst[i] = src[i] as f32, src RAD_BF16, RAD_F16 or RAD_F32. False for another dtype. */
bool to_f32(uint32_t dtype, const void* src, float* dst, int64_t n);
/* x[i] = (float)((double)x[i] * s): module_delta's strength fold, rounded once from double. */
void scale_f32_d(float* x, int64_t n, double s);
/* dst[i] = rad_f32_to_bf16(src[i]). */
void f32_to_bf16(const float* src, uint16_t* dst, int64_t n);
/* dst[i] = rad_f32_to_bf16(rad_bf16_to_f32(src[i]) * s). */
void bf16_scale_bf16(const uint16_t* src, uint16_t* dst, int64_t n, float s);
/* max |x[i]| (0 for n = 0; NaNs are skipped). */
float absmax_f32(const float* x, int64_t n);
/* dst[i] = rad_f32_to_fp8e4m3(src[i] * mul). */
void f32_to_e4m3(const float* src, uint8_t* dst, int64_t n, float mul);

}  /* namespace rad::lora::simd */
