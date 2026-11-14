/* delta_gpu.hip -- see delta_gpu.h. A workgroup is 256 columns of 8 rows: a thread owns a column,
 * keeps the eight rows' sums in registers and reads each A[j, k] once for all of them; the rows of
 * B are in shared memory. Then, a row at a time, the column sums go to shared memory and the
 * first thread of each block of 32 encodes its block. */
#include <hip/hip_runtime.h>

#include "delta_gpu.h"

namespace {

using rad::lora::DeltaBuildArgs;
using rad::lora::DeltaKron;
constexpr int kCols = rad::lora::kDeltaTileCols, kRows = rad::lora::kDeltaTileRows,
              kRankMax = rad::lora::kDeltaRankMax;

__device__ __forceinline__ float bf16(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

/* One block of 32 at exponent byte e8: the codes (sign in bit 3) and the squared error. */
__device__ __forceinline__ float encode_block(const float* v, int e8, uint8_t* c) {
    const float up = __uint_as_float((uint32_t)(254 - e8) << 23);
    const float down = __uint_as_float((uint32_t)e8 << 23);
    float err = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = fabsf(v[i]);
        const float m = a * up;
        const int h = (m > 0.25f) + (m >= 0.75f) + (m > 1.25f) + (m >= 1.75f);
        const int w = (m > 2.5f) + (m >= 3.5f);
        const int t = m > 5.0f;
        const int k = h + w + t;
        c[i] = (uint8_t)(k | (((v[i] < 0.0f) & (k != 0)) << 3));
        const float d = a - (0.5f * (float)h + (float)w + 2.0f * (float)t) * down;
        err += d * d;
    }
    return err;
}

__global__ __launch_bounds__(kCols) void rad_lora_delta_build(DeltaBuildArgs p) {
    __shared__ float sb[kRows * kRankMax];
    __shared__ float sv[kCols];
    __shared__ float serr[kCols / 32], stot[kCols / 32];
    const int tid = (int)threadIdx.x;
    const int k = (int)blockIdx.x * kCols + tid;
    const int n0 = (int)blockIdx.y * kRows;
    const int r = p.r;
    for (int i = tid; i < kRows * r; i += kCols) {
        const int n = n0 + i / r;
        sb[i] = n < p.N ? p.bs[(int64_t)n * r + i % r] : 0.0f;
    }
    if (tid < kCols / 32) { serr[tid] = 0.0f; stot[tid] = 0.0f; }
    __syncthreads();

    float acc[kRows];
    for (int i = 0; i < kRows; ++i) acc[i] = 0.0f;
    if (k < p.K) {
        const uint16_t* col = p.a + k;
        for (int j = 0; j < r; ++j) {
            const float a = bf16(col[(int64_t)j * p.a_stride]);
            for (int i = 0; i < kRows; ++i) acc[i] += sb[i * r + j] * a;
        }
        for (int t = 0; t < p.n_kron; ++t) {
            const DeltaKron& q = p.kron[t];
            const int j = k / q.E, e = k % q.E;
            if (j >= q.B) continue;
            for (int i = 0; i < kRows; ++i) {
                const int n = n0 + i - q.y_col;
                if (n < 0 || n >= q.A * q.C) continue;
                acc[i] += q.w1[(n / q.C) * q.B + j] * bf16(q.w2[(int64_t)(n % q.C) * q.E + e]);
            }
        }
    }

    const bool lead = tid % 32 == 0 && k < p.K;
    float err = 0.0f, tot = 0.0f;
    for (int i = 0; i < kRows; ++i) {
        const int n = n0 + i;
        sv[tid] = acc[i];
        __syncthreads();
        if (lead && n < p.N) {
            const float* v = sv + tid;
            float amax = 0.0f, ss = 0.0f;
            for (int x = 0; x < 32; ++x) {
                const float a = fabsf(v[x]);
                amax = a > amax ? a : amax;
                ss += v[x] * v[x];
            }
            tot += ss;
            uint8_t* cb = p.codes + (int64_t)n * (p.K / 2) + k / 2;
            uint8_t* eb = p.exps + (int64_t)n * (p.K / 32) + k / 32;
            if (!(amax > 0.0f) || amax > 3.0e38f) {
                *eb = 0;
                for (int x = 0; x < 16; ++x) cb[x] = 0;
            } else {
                /* floor(log2(amax)) - 2, biased: the float's own exponent field less 2. */
                int e8 = (int)((__float_as_uint(amax) >> 23) & 0xff) - 2;
                e8 = e8 < 0 ? 0 : (e8 > 253 ? 253 : e8);
                uint8_t c0[32], c1[32];
                const float e0 = encode_block(v, e8, c0);
                const float e1 = encode_block(v, e8 + 1, c1);
                const bool up = e1 < e0;
                const uint8_t* c = up ? c1 : c0;
                err += up ? e1 : e0;
                *eb = (uint8_t)(up ? e8 + 1 : e8);
                for (int x = 0; x < 16; ++x) cb[x] = (uint8_t)(c[2 * x] | (c[2 * x + 1] << 4));
            }
        }
        __syncthreads();
    }
    if (lead) { serr[tid / 32] = err; stot[tid / 32] = tot; }
    __syncthreads();
    if (tid == 0) {
        float e = 0.0f, t = 0.0f;
        for (int x = 0; x < kCols / 32; ++x) { e += serr[x]; t += stot[x]; }
        const int64_t g = (int64_t)blockIdx.y * gridDim.x + blockIdx.x;
        p.stats[2 * g] = e;
        p.stats[2 * g + 1] = t;
    }
}

}  // namespace

extern "C" int rad_lora_delta_build_launch(const DeltaBuildArgs* a, void* stream) {
    if (!a || a->N <= 0 || a->K <= 0 || a->r < 0 || a->r > kRankMax || a->n_kron < 0 ||
        a->n_kron > rad::lora::kDeltaKronMax)
        return -1;
    const unsigned gx = (unsigned)((a->K + kCols - 1) / kCols), gy = (unsigned)((a->N + kRows - 1) / kRows);
    hipLaunchKernelGGL(rad_lora_delta_build, dim3(gx, gy), dim3(kCols), 0, (hipStream_t)stream, *a);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
