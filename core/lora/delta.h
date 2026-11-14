/* delta.h -- a generator slot's adapters as one dense delta per targeted weight, stored in the
 * model's own 4-bit form.
 *
 * Runtime LoRA applies each adapter beside its GEMM on every step (lora_shrink/lora_expand, and
 * lora_shrink_offset/lokr_mix for a full LoKr). A stack of a rank-256 LoRA and a full LoKr costs
 * five times the model's own GEMMs that way. Here the stack is summed once into
 *
 *     delta[y, k] = scale[y] * sum_j B[y, j] A[j, k]  +  sum strength * kron(W1, W2)[y, k]
 *
 * and encoded as OCP-MXFP4 (e2m1 codes, an E8M0 exponent per 32 along K) with its own exponents,
 * so the step runs the base GEMM's kernel a second time over the delta and adds the two outputs.
 * The delta keeps its own scale, which is what merging it into the 4-bit base weight would lose.
 *
 * Host only: nothing here touches a device.
 */
#pragma once
#include "lora.h"

#include <cstdint>
#include <vector>

namespace rad::lora {

/* d [N, K] f32 = the packed site's delta: rows of B over the first r_used ranks, times A, times
 * the row's scale. `d` is assigned (zero where the site is empty). */
void dense_delta(const PackedSite& ps, int64_t N, int64_t K, int64_t R, std::vector<float>* d);

/* d[(y_col + i C + c), j E + e] += strength * w1[i, j] * w2[c, e]: a full LoKr module's
 * kron(W1 [A, B], W2 [C, E]) at the rows it takes of a fused weight. w2 is bf16. */
void add_kron(std::vector<float>* d, int64_t K, int64_t y_col, const float* w1, int64_t A,
              int64_t B, const uint16_t* w2, int64_t C, int64_t E, double strength);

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
