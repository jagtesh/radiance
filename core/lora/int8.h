/* int8.h -- a dense f32 matrix in the planes of a rotated int8 weight (gemm_nt_q at i8a8h), and
 * the site GEMM declared again to multiply it.
 *
 * Used by the generators' fast adapter paths at a site whose trunk GEMM is rotated int8
 * (core/lora/gemm.h krea2_lora_gemm, core/lora/lokr.h krea2_lokr_i8): a LoRA's A or a full LoKr's
 * W2, already in the weight's fwht128 basis, is encoded once when its stack loads and then runs
 * through the base layer's own int8 GEMM rows over the activation's int8 codes. At an IQR site,
 * whose weight is trellis-coded, the matrix is plain rotated int8 at the 128 grid instead (I8Form)
 * and runs through the plain int8 rows of the same GEMM, over the same activation. */
#pragma once
#include "lora.h"
#include "rad_encoding.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rad {
class Builder;
namespace lora {

/* The two scale grids libr4d's int8 rows read: a bf16 scale per (row, 128), or IQ8R's u8 per
 * (row, 256) under one bf16 a row (the kernels read their product, rounded once to bf16). */
enum class I8Grid { None, Row128, Iq8r256 };

/* Which of them `enc` is (int8 codes, at transform `fwht128`), else None. */
I8Grid i8_grid(const RadEncoding& enc);

/* The encoding an adapter's matrix takes in place of base weight `enc` (`which` 0 the GEMM's `b`
 * view, 1 its `b_scale`): the weight's own where it is int8 codes at one of I8Grid's grids; at an
 * IQR site (a narrower rotated form, trellis or table, that the GEMM decodes to the 128 grid) a
 * plain rotated int8 one at Row128, whose codes and scale the plain int8 rows (gemm_i8a8) read.
 * False when `enc` is neither. */
struct I8Form {
    RadEncoding enc{};
    int         sel[RAD_ENC_MAX_PLANES] = {};
    int         n_sel = 0;
};
bool i8_form(const RadEncoding& enc, const int* sel, int n_sel, int which, I8Form* out);

/* The canonical planes of d [N, K] at `grid`, K a multiple of its group: codes [N][K] int8 in
 * [-127, 127], round to nearest even. Row128: `scale` [N][K / 128] bf16, each the group's
 * largest |d| / 127 rounded up in magnitude; `scale2` unused. Iq8r256: `scale` [N][K / 256] u8
 * and `scale2` [N] bf16, the row's largest |d| / (127 * 255) rounded up, each u8 the smallest
 * that covers its group's largest |d| (0 for an all-zero group); codes against the bf16 product
 * the kernels read. Returns the relative squared error sum (d - q)^2 / sum d^2 against what the
 * kernels read (0 for an all-zero d). */
double i8_encode(I8Grid grid, const float* d, int64_t N, int64_t K, int8_t* codes, void* scale,
                 uint16_t* scale2);

/* What i8_encode stored, as the kernels read it, back as f32 (tests). */
void i8_decode(I8Grid grid, const int8_t* codes, const void* scale, const uint16_t* scale2,
               int64_t N, int64_t K, float* out);

/* A site's rotated int8 GEMM declared again (detached) for an adapter's matrix in place of its
 * weight: N x K, rows [m_lo, m_hi], the site's dtype and group. `base` are the site GEMM's `b` and
 * `b_scale` weights, whose encoding the matrix takes; `bytes` what one copy of each stored form
 * holds (every band of `op` stores them alike). */
struct I8Gemm {
    uint32_t   op = 0;
    I8Grid     grid = I8Grid::None;
    rad_weight base[2] = { 0, 0 };
    int64_t    bytes[2] = { 0, 0 };
};

/* Is `s` a rotated int8 site the fast paths take: gemm_nt_q at i8a8h ranged over M, its weight
 * int8 at one of I8Grid's grids in the fwht128 basis (or an IQR form at group 128, i8_form),
 * over an int8 activation that is exactly a [rows, s.K_r] buffer with an f32 scale
 * [rows, K_r / group] at the GEMM's own group, into a bf16 [rows, s.N_r] output? `group` gets
 * the group; `why` says what does not fit. */
bool i8_site(Builder& b, const Site& s, int64_t* group, std::string* why);

/* Is op `gemm` gemm_nt_q at i8a8h? */
bool i8_gemm_at(const Program& P, uint32_t gemm);

/* Declares `out` over site GEMM `gemm` (an i8_site's). False with `why` and `out` unusable when
 * no row resolves or a band has no stored form for the planes. */
bool i8_gemm_declare(Builder& b, uint32_t gemm, int64_t N, int64_t K, int64_t m_lo, int64_t m_hi,
                     I8Gemm* out, std::string* why);

/* d [N, K] f32 (in the weight's basis) encoded at the GEMM's grid and laid out by its resolved
 * row: out[0] the codes' stored form, out[1] the scales', `bytes` each. Thread-safe. `rel` (if
 * not null) gets i8_encode's relative error. */
int i8_gemm_store(const Program& P, uint32_t op, const rad_weight base[2], const int64_t bytes[2],
                  const float* d, int64_t N, int64_t K, std::vector<uint8_t> out[2], double* rel,
                  std::string* err);

}  /* namespace lora */
}  /* namespace rad */
