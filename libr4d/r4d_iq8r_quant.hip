// r4d_iq8r_quant.hip -- the rotated int8 activation quantisers at IQ8R's scale group: one f32 scale
// per (row, 256 columns) over codes rotated 128 wide, the activation the gemm_iq8r_* rows read
// against a weight stored at `group` 256 (r4d_gemm_fp8a8.hip, r4d_fp8_layout.cpp).
//
//   had_quant_act_iq8r    had_quant_act_i8g at group 256
//   gated_had_quant_iq8r  gated_had_quant_i8g at group 256 (the gated product, then the quantiser)
//   gate_had_quant_iq8r   gate_had_quant_i8g at group 256 (gate and x in two buffers)
//
// One block a row, one wave a 256-column group, a lane four consecutive columns of each 128-wide
// half. Each half is rotated on its own by r4d_fwht_wave<128> (the mapping, four values a lane, is
// the one the 128-group quantisers use, so a half's rotated values are theirs to the bit), then the
// amax runs over both halves and one scale `amax / 127` covers the pair; the codes round to nearest
// even into -127..127 (r4d_q8.h). The 1/128 of the unnormalised transform stays in the weight's
// stored scale.
//
// The products are r4d_fused_quant_fp8.hip's: gated, silu in f32 over the bf16 gate times the bf16
// up, rounded once; gate, sigmoid (or silu) rounded to bf16, times x, rounded. `y` receives the
// unrotated bf16 product. The launchers require n % 256 == 0, so no group holds padding.
//
// No chained form. Returns a negative code rather than throwing, for the reason given in
// r4d_gemm_fp8a8.hip.

#include "r4d.h"
#include "r4d_fp8_args.h"
#include "r4d_emit.h"
#include "r4d_common.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"

#include <algorithm>
#include <cstring>

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kHalf = 128;              // the rotation's width
constexpr uint32_t kGroupW = 2 * kHalf;      // the scale's

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

// Round-to-nearest-even, as every bf16 store in this library rounds.
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, r4d_xor_lane<16>(v));
    v = fmaxf(v, r4d_xor_lane<8>(v));
    v = fmaxf(v, r4d_xor_lane<4>(v));
    v = fmaxf(v, r4d_xor_lane<2>(v));
    v = fmaxf(v, r4d_xor_lane<1>(v));
    return v;
}

/* Rotates the group's two halves, takes their amax and writes the codes and the one scale. `v`
 * holds the lane's four bf16-rounded values of each half; `c0` is the group's first column. */
__device__ __forceinline__ void quant_pair(float (&v)[2][4], uint8_t* __restrict__ qr,
                                           float* __restrict__ s_at, uint32_t c0, uint32_t lane) {
    float m = 0.0f;
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
        r4d_fwht_wave<(int)kHalf>(v[h], (int)lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[h][j]));
    }
    m = wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
    if (lane == 0) *s_at = sc;
    const float inv = 1.0f / sc;
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h)
        *(uint32_t*)(qr + c0 + h * kHalf + lane * 4u) =
            q8_pack4<true>(v[h][0], v[h][1], v[h][2], v[h][3], inv);
}

/* MODE 0: had_quant_act (x alone). 1: gated (`a` the [gate | up] row, n apart). 2: gate (`a` the
 * gate, `b` x). ACT for the products: 0 silu, 1 sigmoid, 2 none (the gate form's plain product). */
template <int MODE, int ACT>
__global__ __launch_bounds__(1024) void iq8r_quant_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ y,
    uint8_t* __restrict__ q, float* __restrict__ s, uint32_t n, uint32_t a_ld, uint32_t b_ld,
    uint32_t y_ld, uint32_t q_ld, uint32_t s_ld) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t nkb = n / kGroupW;
    const uint16_t* __restrict__ ar = a + (size_t)row * a_ld;
    const uint16_t* __restrict__ br = MODE == 2 ? b + (size_t)row * b_ld : nullptr;
    uint16_t* __restrict__ yr = y ? y + (size_t)row * y_ld : nullptr;
    uint8_t* __restrict__ qr = q + (size_t)row * q_ld;
    for (uint32_t kb = wave; kb < nkb; kb += blockDim.x / kWave) {
        float v[2][4];
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t c = kb * kGroupW + h * kHalf + lane * 4u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (MODE == 0) {
                    v[h][j] = bf2f(ar[c + j]);
                } else if constexpr (MODE == 1) {
                    const float g = bf2f(ar[c + j]);
                    const float act = ACT == 0 ? g / (1.0f + expf(-g)) : 1.0f / (1.0f + expf(-g));
                    const uint16_t hb = f2bf(act * bf2f(ar[n + c + j]));
                    if (yr) yr[c + j] = hb;
                    v[h][j] = bf2f(hb);
                } else {
                    uint16_t hb;
                    if (ACT == 2) {
                        hb = f2bf(bf2f(ar[c + j]) * bf2f(br[c + j]));
                    } else {
                        const float gv = bf2f(ar[c + j]);
                        const uint16_t ab =
                            f2bf(ACT == 0 ? gv / (1.0f + expf(-gv)) : 1.0f / (1.0f + expf(-gv)));
                        hb = f2bf(bf2f(ab) * bf2f(br[c + j]));
                    }
                    if (yr) yr[c + j] = hb;
                    v[h][j] = bf2f(hb);
                }
            }
        }
        quant_pair(v, qr, s + (size_t)row * s_ld + kb, kb * kGroupW, lane);
    }
}

/* The width: a wave a group, capped at r4d_act_threads' (as the 128-group producers). */
int iq8r_threads(int M, int n) {
    const int nkb = n / (int)kGroupW;
    return std::max(1, std::min(nkb, r4d_act_threads(M, n) / (int)kWave)) * (int)kWave;
}

int iq8r_launch(int mode, int act, const void* a, const void* b, void* y, void* q, void* s, int M,
                int n, int a_ld, int b_ld, int y_ld, int q_ld, int s_ld, RadStream stream) {
    if (!a || !q || !s || (mode == 2 && !b)) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (n % (int)kGroupW) return -3;
    if ((q_ld & 3) || ((uintptr_t)q & 3)) return -3;
    const dim3 grid((uint32_t)M), block((uint32_t)iq8r_threads(M, n));
    int rc = RAD_OK;
#define R4D_IQ8Q(MD, AC)                                                                          \
    rc = R4D_EMIT(stream, (iq8r_quant_kernel<MD, AC>), grid, block, 0, (const uint16_t*)a,        \
                  (const uint16_t*)b, (uint16_t*)y, (uint8_t*)q, (float*)s, (uint32_t)n,          \
                  (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, (uint32_t)q_ld, (uint32_t)s_ld)
    if (mode == 0) R4D_IQ8Q(0, 0);
    else if (mode == 1) { if (act == 0) R4D_IQ8Q(1, 0); else if (act == 1) R4D_IQ8Q(1, 1); else return -5; }
    else { if (act == 0) R4D_IQ8Q(2, 0); else if (act == 1) R4D_IQ8Q(2, 1); else R4D_IQ8Q(2, 2); }
#undef R4D_IQ8Q
    if (rc != RAD_OK) return -4;
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

int act_of(const RadArgs* a, int dflt) {
    const char* act = r4d_gets(a, "act");
    if (!act) return (int)r4d_geti_or(a, "mode", dflt);
    if (!std::strcmp(act, "silu")) return 0;
    if (!std::strcmp(act, "sigmoid")) return 1;
    if (!std::strcmp(act, "none")) return 2;
    return -1;
}

/* Elements between consecutive `width`-wide rows (r4d_fused_quant_fp8.hip's tq_pitch). */
long long row_pitch_w(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] != width) return r4d_contig(t) ? width : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return width;
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

}  // namespace

/* ---- the plugin ABI entry points. Operands as the 128-group ops' (oQuantActFp8,
 * oGatedQuantFp8, oGateQuantFp8 in r4d_rows.cpp), `group` 256. */

extern "C" int r4d_rad_had_quant_act_iq8r(const RadArgs* a, RadStream stream) {
    const RadTensor* x  = r4d_opt(a, QF_X);
    const RadTensor* q  = r4d_opt(a, QF_Q);
    const RadTensor* sc = r4d_opt(a, QF_S);
    if (!x || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (x->rank < 2 || q->rank != 2 || sc->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (r4d_geti_or(a, "group", 0) != (long long)kGroupW) return R4D_NO(RAD_E_SHAPE);
    const long long M = x->shape[0], K = M > 0 ? r4d_numel(x) / M : 0;
    if (M <= 0 || K <= 0 || K % kGroupW) return R4D_NO(RAD_E_SHAPE);
    if (q->shape[0] != M || q->shape[1] != K) return R4D_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != K / kGroupW) return R4D_NO(RAD_E_SHAPE);
    const long long xp = r4d_row_pitch(x), qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    if (xp < 0 || qp < 0 || sp < 0) return R4D_NO(RAD_E_STRIDE);
    const int e = iq8r_launch(0, 0, x->data, nullptr, nullptr, q->data, sc->data, (int)M, (int)K,
                              (int)xp, 0, 0, (int)qp, (int)sp, stream);
    return e == 0 ? RAD_OK : R4D_NO(e == -4 ? RAD_E_DEVICE : RAD_E_SHAPE);
}

extern "C" int r4d_rad_gated_had_quant_iq8r(const RadArgs* a, RadStream stream) {
    const RadTensor* gu = r4d_opt(a, GQ_GU);
    const RadTensor* q  = r4d_opt(a, GQ_Q);
    const RadTensor* sc = r4d_opt(a, GQ_S);
    const RadTensor* y  = r4d_opt(a, GQ_Y);
    if (!gu || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (gu->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32 ||
        (y && y->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (gu->rank != 2 || q->rank != 2 || sc->rank != 2 || (y && y->rank != 2))
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_geti_or(a, "group", 0) != (long long)kGroupW) return R4D_NO(RAD_E_SHAPE);
    const long long M = gu->shape[0], K = q->shape[1];
    if (K <= 0 || K % kGroupW || gu->shape[1] != 2 * K || q->shape[0] != M ||
        sc->shape[0] != M || sc->shape[1] != K / kGroupW ||
        (y && (y->shape[0] != M || y->shape[1] != K)))
        return R4D_NO(RAD_E_SHAPE);
    const long long gp = r4d_row_pitch(gu), qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    const long long yp = y ? r4d_row_pitch(y) : 0;
    if (gp < 0 || qp < 0 || sp < 0 || yp < 0) return R4D_NO(RAD_E_STRIDE);
    const int mode = act_of(a, 0);
    if (mode != 0 && mode != 1) return R4D_NO(RAD_E_UNSUPPORTED);
    const int e = iq8r_launch(1, mode, gu->data, nullptr, y ? y->data : nullptr, q->data, sc->data,
                              (int)M, (int)K, (int)gp, 0, (int)yp, (int)qp, (int)sp, stream);
    return e == 0 ? RAD_OK : R4D_NO(e == -4 ? RAD_E_DEVICE : RAD_E_SHAPE);
}

/* M is numel(x) / n, as gate_quant_fp8's: the `M` parameter is the band's declared bound. A row
 * holds whole 256-column groups, so a gated attention's rows are tokens (n the query width), the
 * gate a column view of a wider projection read at its own pitch. */
extern "C" int r4d_rad_gate_had_quant_iq8r(const RadArgs* a, RadStream stream) {
    const RadTensor* g  = r4d_opt(a, TQ_G);
    const RadTensor* x  = r4d_opt(a, TQ_X);
    const RadTensor* q  = r4d_opt(a, TQ_Q);
    const RadTensor* sc = r4d_opt(a, TQ_S);
    const RadTensor* y  = r4d_opt(a, TQ_Y);
    if (!g || !x || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (g->dtype != RAD_BF16 || x->dtype != RAD_BF16 || q->dtype != RAD_I8 ||
        sc->dtype != RAD_F32 || (y && y->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (r4d_geti_or(a, "group", 0) != (long long)kGroupW) return R4D_NO(RAD_E_SHAPE);
    const long long K = r4d_geti_or(a, "n", 0);
    if (K <= 0 || K % kGroupW || r4d_numel(x) % K) return R4D_NO(RAD_E_SHAPE);
    const long long M = r4d_numel(x) / K, nkb = K / kGroupW;
    if (M <= 0 || r4d_numel(g) < M * K || r4d_numel(q) < M * K || r4d_numel(sc) < M * nkb ||
        (y && r4d_numel(y) < M * K))
        return R4D_NO(RAD_E_SHAPE);
    const long long gp = row_pitch_w(g, K), xp = row_pitch_w(x, K), qp = row_pitch_w(q, K);
    const long long sp = row_pitch_w(sc, nkb), yp = y ? row_pitch_w(y, K) : 0;
    if (gp < 0 || xp < 0 || qp < 0 || sp < 0 || yp < 0) return R4D_NO(RAD_E_STRIDE);
    const int mode = act_of(a, 1);
    if (mode < 0) return R4D_NO(RAD_E_UNSUPPORTED);
    const int e = iq8r_launch(2, mode, g->data, x->data, y ? y->data : nullptr, q->data, sc->data,
                              (int)M, (int)K, (int)gp, (int)xp, (int)yp, (int)qp, (int)sp, stream);
    return e == 0 ? RAD_OK : R4D_NO(e == -4 ? RAD_E_DEVICE : RAD_E_SHAPE);
}
