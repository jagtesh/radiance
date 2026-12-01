#pragma once
#include "adapter.h"
#include "config.h"

namespace rad {
class Builder;
namespace lora {
// Full-factor LoKr keeps its Kronecker factors; it never enters rank truncation. lokr.cpp's header
// describes the ways it runs: krea2_lokr_mx and krea2_lokr_i8 (tuned for Krea2's shapes) and the
// exact path.
int declare_full_lokr(Builder&, const LoraConfig&, const std::vector<Site>&, int64_t rows,
                      std::string* err);
int declare_lokr_site(Builder&, const Site&, uint32_t a_dtype, uint32_t y_dtype,
                      int64_t group, int64_t lo, int64_t hi, LoraIssueSite*, std::string* err);
int validate_full_lokr(const Program&, const std::vector<Strength>&, std::string* err);
/* The request's full-LoKr modules into `slot`: W1 times its strength, and W2 as it is (exact) or
 * encoded to MXFP4 (krea2_lokr_mx) or rotated int8 (krea2_lokr_i8) and laid out for its GEMM, on
 * the host's cores. */
int copy_full_lokr(Program&, int slot, const std::vector<Strength>&, RadStream, std::string* err);
/* LokrPool::G for a W2 E wide at a site rotated in blocks of fwht (0: none): 1 when E is whole
 * blocks or nothing is rotated, else lcm(E, fwht) / E. */
int64_t lokr_group(int64_t E, int64_t fwht);
/* The exact path's W2 [C, E] (bf16) for a rotated site (lp.fwht > 0) as its slot holds it: placed
 * lp.G times down the diagonal of a [G C, G E] factor (LokrPool::G), then each row as w H_N / N. */
void rotated_w2(const LokrPool& lp, const void* w2_bf16, std::vector<uint16_t>* out);
/* The same before its bf16 rounding (krea2_lokr_i8 encodes it to int8). */
void rotated_w2_f32(const LokrPool& lp, const void* w2_bf16, std::vector<float>* out);
}
}
