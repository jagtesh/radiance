/* delta_gpu.h -- the delta weights of delta.h built on the card: one launch sums a pool's adapters
 * and encodes the sum as canonical OCP-MXFP4 planes. Same arithmetic as dense_delta, add_kron and
 * mxfp4_encode; the sum's order differs, so a code at a rounding tie may too. */
#pragma once
#include <cstdint>

namespace rad::lora {

enum { kDeltaKronMax = 4 };

struct DeltaKron {
    const float*    w1;      /* [A, B] f32, the strength folded in */
    const uint16_t* w2;      /* [C, E] bf16 */
    int32_t A, B, C, E;
    int32_t y_col;           /* the first row of the weight this module takes */
};

struct DeltaBuildArgs {
    const float*    bs;      /* [N, r] f32: B's rows times the row's scale */
    const uint16_t* a;       /* [r, K] bf16, rows `a_stride` elements apart */
    int32_t N, K, r, a_stride;
    int32_t n_kron;
    DeltaKron kron[kDeltaKronMax];
    uint8_t* codes;          /* [N][K / 2] */
    uint8_t* exps;           /* [N][K / 32] */
    float*   stats;          /* [2 * delta_build_groups(N, K)]: each workgroup's squared error, then
                              * its sum of squares */
};

enum { kDeltaTileCols = 256, kDeltaTileRows = 8, kDeltaRankMax = 1536 };
inline int64_t delta_build_groups(int64_t N, int64_t K) {
    return ((K + kDeltaTileCols - 1) / kDeltaTileCols) * ((N + kDeltaTileRows - 1) / kDeltaTileRows);
}

}  /* namespace rad::lora */

/* 0, or -1 if the launch failed. `stream` is a RadStream. */
extern "C" int rad_lora_delta_build_launch(const rad::lora::DeltaBuildArgs* a, void* stream);
