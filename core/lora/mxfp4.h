/* mxfp4.h -- a dense f32 matrix as canonical OCP-MXFP4 planes, host only.
 *
 * Used by krea2_lokr_mx (core/lora/lokr.h): a full-factor LoKr's W2 is encoded once when its
 * stack loads and then runs through the base layer's own MXFP4 GEMM kernel. */
#pragma once
#include <cstdint>

namespace rad::lora {

/* The canonical OCP-MXFP4 planes of d [N, K], K a multiple of 32: codes [N][K / 2] bytes (element
 * 2j the low nibble of byte j; bit 3 the sign, bits 0-2 an index into {0, .5, 1, 1.5, 2, 3, 4,
 * 6}) and exps [N][K / 32] E8M0 bytes (2^(e - 127)). Round to nearest, ties to the even index.
 * A block's exponent is the MX rule's (the block maximum lands in [4, 8) and saturates at 6) or
 * one above it, whichever leaves the smaller squared error. Returns the relative squared error
 * sum (d - q)^2 / sum d^2 (0 for an all-zero d). */
double mxfp4_encode(const float* d, int64_t N, int64_t K, uint8_t* codes, uint8_t* exps);

/* What mxfp4_encode stored, back as f32 (tests, and the error it reports). */
void mxfp4_decode(const uint8_t* codes, const uint8_t* exps, int64_t N, int64_t K, float* out);

}  /* namespace rad::lora */
