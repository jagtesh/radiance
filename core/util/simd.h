/* util/simd.h -- the engine's host-side tensor loops, vectorised and exact.
 *
 * Each primitive is AVX2 (+ FMA + F16C) where the CPU has them, chosen once at run time (the
 * core's baseline is SSE2), and the scalar loop otherwise. Both give the same bits as the scalar
 * code they replace: the conversions in rad_plugin.h (rad_bf16_to_f32, rad_f16_to_f32,
 * rad_f32_to_bf16, rad_f32_to_fp8e4m3) and the plain C++ arithmetic noted at each function, done
 * element by element in the same order. simd.cpp is built with -ffp-contract=off so that the
 * compiler never fuses a multiply and an add on its own; the one fused form is axpy_f32 under
 * set_resize_fma(true), the default (see there).
 * tests/simd_test.cpp checks every primitive against its scalar form.
 *
 * Users: the LoRA stack switch (lora/), the load-time dtype conversions (engine_bringup.cpp), the
 * image pipelines' conditioning, rebalance and decoded pixels (gen/), and image resizing (mm/).
 */
#pragma once
#include <cstdint>

namespace rad::simd {

/* True when the AVX2 forms run (for logs and tests). */
bool vectorised();

/* dst[i] = src[i] as f32, src RAD_BF16, RAD_F16 or RAD_F32. False for another dtype. */
bool to_f32(uint32_t dtype, const void* src, float* dst, int64_t n);
/* x[i] = (float)((double)x[i] * s): module_delta's strength fold, rounded once from double. */
void scale_f32_d(float* x, int64_t n, double s);
/* dst[i] = rad_f32_to_bf16(src[i]). */
void f32_to_bf16(const float* src, uint16_t* dst, int64_t n);
/* dst[i] = rad_f32_to_bf16(rad_bf16_to_f32(src[i]) * s). src == dst is allowed. */
void bf16_scale_bf16(const uint16_t* src, uint16_t* dst, int64_t n, float s);
/* max |x[i]| (0 for n = 0; NaNs are skipped). */
float absmax_f32(const float* x, int64_t n);
/* dst[i] = rad_f32_to_fp8e4m3(src[i] * mul). */
void f32_to_e4m3(const float* src, uint8_t* dst, int64_t n, float mul);

/* True when every x[i] is finite (std::isfinite). */
bool all_finite(const float* x, int64_t n);
/* True when every bf16 x[i] is finite (std::isfinite(rad_bf16_to_f32(x[i]))). */
bool bf16_all_finite(const uint16_t* x, int64_t n);

/* dst[i] = rad_f32_to_bf16(src[i]) for src RAD_F32, RAD_BF16 or RAD_F16, true when every input
 * and every output is finite. False on a nonfinite value or another dtype, with dst partly written:
 * a caller that reports which element failed rescans with its scalar loop. */
bool to_bf16_finite(uint32_t dtype, const void* src, uint16_t* dst, int64_t n);

/* dst[i] = uint8_t(std::clamp(src[i] * 255.0f, 0.0f, 255.0f)): a [0, 1] pixel truncated to a
 * byte. Every src[i] must be finite. */
void unit_to_u8(const float* src, uint8_t* dst, int64_t n);
/* RGBA8 from `pixels` pixels of `channels` (3 or 4) values each, src RAD_F32, RAD_BF16 or RAD_F16,
 * through unit_to_u8; a 3-channel source gets alpha 255. False on a nonfinite value or another
 * dtype (rgba partly written). */
bool unit_to_rgba8(uint32_t dtype, const void* src, int64_t pixels, int channels, uint8_t* rgba);

/* acc[i] = acc[i] + x[i] * w, rounded after the multiply and after the add, as the scalar
 * `acc += x * w` without contraction. Under set_resize_fma(true), one fused multiply-add instead
 * (rounded once: no less accurate, but different bits). */
void axpy_f32(float* acc, const float* x, float w, int64_t n);
/* acc[i] += int32(x[i]) * k (integer arithmetic: any order gives the same sums). */
void axpy_u8_i32(int32_t* acc, const uint8_t* x, int32_t k, int64_t n);

/* --resize-fma (on by default, process-wide): axpy_f32 fuses, rounding once per tap instead of
 * twice. The float resize is then more accurate than ATen's, and not bit-identical to it: a test
 * that compares with ATen's pixels turns it off. */
void set_resize_fma(bool on);
bool resize_fma();

}  /* namespace rad::simd */
