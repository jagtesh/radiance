// Inkling's depth attention, message controllers, causal convolutions and
// relative attention. Matrix projections and expert GEMMs use the normal rows.
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#if defined(__HIP__)
#include "r4d_gdn_wmma.h"
#include "r4d_gemm_args.h"
#include "r4d_q8.h"
#include <hip/hip_bf16.h>
#endif
#include <algorithm>
#include <cmath>

namespace {
using B = uint16_t;
struct Rows {
    B* p;
    long ld;
};
Rows rows(const RadTensor* t) { return {t ? (B*)t->data : nullptr, t ? long(t->stride[0]) : 0}; }
__device__ float get(Rows a, int row, int col) { return bf16_to_f32(a.p[row * a.ld + col]); }
__device__ void put(Rows a, int row, int col, float x) { a.p[row * a.ld + col] = f32_to_bf16(x); }
constexpr int threads = 128;
__device__ float reduce(float x, float* scratch) {
    int i = threadIdx.x % threads;
    scratch[i] = x;
    __syncthreads();
    // Preserve the serial tree's addition order. The first two stages fold
    // the four waves together; the remaining five are register shuffles.
    int lane = i & 31;
    float sum = (scratch[lane] + scratch[lane + 64]) + (scratch[lane + 32] + scratch[lane + 96]);
    __syncthreads();
    for (int d = 16; d; d /= 2)
        sum += __shfl_xor(sum, d, 32);
    return sum;
}
struct Bank {
    Rows state[5];
};
// One 128-thread group per depth entry computes its two statistics. The
// subsequent channel pass reuses all entries' scores across the block.
//
// A thread's loads are issued a batch at a time, before the first is used: read one a column, a
// lane waits out a memory round trip per column, eighteen of them at 2304 channels, and the
// kernel took 12 to 18 us against a 4 us launch. The arithmetic and its order are unchanged
// (lane l still sums columns l, l + 128, ... in order, then the tree). N is the entry count, so
// the channel pass loads exactly N rows a column.
template <int N>
__device__ __forceinline__ void mix(Bank bank, const float* query, Rows out, int width) {
    constexpr int U = 18, V = 5;
    int row = blockIdx.x, tid = threadIdx.x, lane = tid % threads, j = tid / threads;
    __shared__ float tmp[N][threads], tmq[N][threads], inv[N], score[N];
    float sq = 0, dot = 0;
    const B* src = bank.state[j].p + row * bank.state[j].ld;
    for (int c0 = lane; c0 < width; c0 += U * threads) {
        B raw[U];
        float qv[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int c = c0 + u * threads < width ? c0 + u * threads : c0;
            raw[u] = src[c];
            qv[u] = N > 1 ? query[c] : 0.f;
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (c0 + u * threads < width) {
                float v = bf16_to_f32(raw[u]);
                sq += v * v;
                if (N > 1)
                    dot += v * qv[u];
            }
    }
    // Both sums behind one barrier, each folded as reduce() folds it.
    tmp[j][lane] = sq;
    tmq[j][lane] = dot;
    __syncthreads();
    const int l = lane & 31;
    float ssq = (tmp[j][l] + tmp[j][l + 64]) + (tmp[j][l + 32] + tmp[j][l + 96]);
    float sdot = (tmq[j][l] + tmq[j][l + 64]) + (tmq[j][l + 32] + tmq[j][l + 96]);
    for (int d = 16; d; d /= 2) {
        ssq += __shfl_xor(ssq, d, 32);
        sdot += __shfl_xor(sdot, d, 32);
    }
    float norm = rsqrtf(ssq / width + 1e-6f);
    if (N == 1) {
        B* dst = out.p + row * out.ld;
        for (int c0 = lane; c0 < width; c0 += U * threads) {
            B raw[U];
#pragma unroll
            for (int u = 0; u < U; ++u)
                raw[u] = src[c0 + u * threads < width ? c0 + u * threads : c0];
#pragma unroll
            for (int u = 0; u < U; ++u)
                if (c0 + u * threads < width)
                    dst[c0 + u * threads] = f32_to_bf16(bf16_to_f32(raw[u]) * norm);
        }
        return;
    }
    float logit = sdot * norm * rsqrtf(float(width));
    if (!lane) {
        inv[j] = norm;
        score[j] = logit;
    }
    __syncthreads();
    float peak = score[0], total = 0, probs[N];
    for (int i = 1; i < N; ++i)
        peak = fmaxf(peak, score[i]);
    for (int i = 0; i < N; ++i) {
        probs[i] = expf(score[i] - peak);
        total += probs[i];
    }
    const int step = blockDim.x;
    for (int c0 = tid; c0 < width; c0 += V * step) {
        B raw[V][N];
#pragma unroll
        for (int u = 0; u < V; ++u) {
            const int c = c0 + u * step < width ? c0 + u * step : c0;
#pragma unroll
            for (int i = 0; i < N; ++i)
                raw[u][i] = bank.state[i].p[row * bank.state[i].ld + c];
        }
#pragma unroll
        for (int u = 0; u < V; ++u)
            if (c0 + u * step < width) {
                float v = 0;
                for (int i = 0; i < N; ++i)
                    v += bf16_to_f32(raw[u][i]) * inv[i] * probs[i];
                put(out, row, c0 + u * step, v / total);
            }
    }
}
#if defined(__HIP__)
#include "r4d_inkling_front.cuh"
#endif
__device__ __forceinline__ void clip_head(Rows x, const B* gain, const int* pos, int head, int dim,
                                           float clip_norm, float alpha, float floor, float* tmp) {
    int row = blockIdx.y, off = head * dim, lane = threadIdx.x;
    float v = lane < dim ? get(x, row, off + lane) : 0;
    if (gain && lane < dim)
        v *= bf16_to_f32(gain[off + lane]);
    float norm = sqrtf(reduce(v * v, tmp));
    float scale = fminf(1.0f, clip_norm / (norm + 1e-6f));
    if (alpha)
        scale *= 1 + alpha * logf(fmaxf(1.0f, (pos[row] + 1) / floor));
    if (lane < dim)
        put(x, row, off + lane, v * scale);
}
__device__ __forceinline__ void clip(Rows x, const B* gain, const int* pos, int heads, int dim, float clip_norm,
                     float alpha, float floor) {
    __shared__ float tmp[threads];
    clip_head(x, gain, pos, blockIdx.x, dim, clip_norm, alpha, floor, tmp);
}
// Two clips of one position scaling in a launch: the grid's first `heads` columns are the first
// tensor's heads, the rest the second's. Each block is clip's.
__device__ __forceinline__ void clip_pair(Rows x, const B* gain, Rows x2, const B* gain2, const int* pos,
                                           int heads, int dim, int dim2, float clip_norm,
                                           float clip_norm2, float alpha, float floor) {
    __shared__ float tmp[threads];
    const int h = blockIdx.x;
    if (h < heads)
        clip_head(x, gain, pos, h, dim, clip_norm, alpha, floor, tmp);
    else
        clip_head(x2, gain2, pos, h - heads, dim2, clip_norm2, alpha, floor, tmp);
}
// The key and value path's last three launches as one, a block a (kv head, row): the key's clip
// (clip, no gain, no position scaling), the value's gainless rmsnorm over the head (rmsnorm_body's
// sum: a lane a column, the wave sums added in order), then kv_store of both into the paged
// cache. k and v are left as the separate launches left them.
__device__ __forceinline__ void kv_finish(Rows k, Rows v, const int* slot, B* kv, int dim,
                                           float clip_norm, float eps, int block_size, int n_blocks,
                                           int kv_heads) {
    __shared__ float tmp[threads];
    __shared__ float wsum[threads / 32];
    const int row = blockIdx.y, head = blockIdx.x, off = head * dim, lane = threadIdx.x;
    const float kx = lane < dim ? get(k, row, off + lane) : 0;
    const float norm = sqrtf(reduce(kx * kx, tmp));
    const float scale = fminf(1.0f, clip_norm / (norm + 1e-6f));
    const B kb = f32_to_bf16(kx * scale);
    const float vx = lane < dim ? get(v, row, off + lane) : 0;
    float ss = 0.0f;
    ss += vx * vx;
    ss = r4d_wave_sum(ss);
    if (!(lane & 31))
        wsum[lane >> 5] = ss;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < threads / 32; ++w)
        sum += wsum[w];
    const float rs = rsqrtf(sum / (float)dim + eps);
    const B vb = f32_to_bf16(vx * rs);
    if (lane >= dim)
        return;
    k.p[row * k.ld + off + lane] = kb;
    v.p[row * v.ld + off + lane] = vb;
    const int s = slot[row];
    if (s < 0 || s / block_size >= n_blocks)
        return;
    B* c = kv + ((size_t)(s / block_size) * kv_heads * block_size + (size_t)(s % block_size)) * 2 * dim +
           (size_t)head * block_size * 2 * dim;
    c[lane] = kb;
    c[dim + lane] = vb;
}
__device__ __forceinline__ void control(Rows x, Rows msg, Rows gain, Rows forget, Rows out, int width) {
    int row = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < width)
        put(out, row, c,
            (1 - tanhf(get(forget, row, c))) * get(x, row, c) +
                tanhf(get(gain, row, c)) * get(msg, row, c));
}
__device__ __forceinline__ void situ(Rows gu, Rows out, int width, float gc, float uc) {
    int row = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < width) {
        float gate = get(gu, row, c), up = get(gu, row, c + width);
        put(out, row, c, gc * tanhf(gate / gc) / (1 + expf(-gate)) * uc * tanhf(up / uc));
    }
}
// situ, then quant_act_fp8 over its product, in one launch: a wave per (row, 128 columns), four
// columns a lane, as the quantiser maps them. Each element is situ's expression, rounded to bf16
// and read back before the absmax because the separate quantiser reads the stored bf16 bytes; each
// group is quant_act_fp8_kernel's. Between the two expert launches the pair cost two waits of the
// packet processor (situ over the routed rows took the plain form), about 10 us a visit.
__device__ __forceinline__ void situ_quant(const B* gu, B* y, uint8_t* q, float* s, long gp, long yp,
                                           long qp, long sp, int n, int nkb, float gc, float uc) {
    const long r = blockIdx.x;
    const int lane = threadIdx.x & 31, kb = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (kb >= nkb)
        return;
    const int c0 = kb * 128 + lane * 4;
    uint64_t graw, uraw;
    __builtin_memcpy(&graw, gu + r * gp + c0, 8);
    __builtin_memcpy(&uraw, gu + r * gp + n + c0, 8);
    float v[4], m = 0.0f;
    uint64_t packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float gate = bf16_to_f32(B(graw >> (16 * j))), up = bf16_to_f32(B(uraw >> (16 * j)));
        const B h = f32_to_bf16(gc * tanhf(gate / gc) / (1 + expf(-gate)) * uc * tanhf(up / uc));
        packed |= uint64_t(h) << (16 * j);
        v[j] = bf16_to_f32(h);
    }
    if (y)
        __builtin_memcpy(y + r * yp + c0, &packed, 8);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        m = fmaxf(m, fabsf(v[j]));
    m = r4d_wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
    if (!lane)
        s[r * sp + kb] = sc;
    const float inv = 1.0f / sc;
    int pk = 0;
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk, true);
    *(uint32_t*)(q + r * qp + c0) = (uint32_t)pk;
}
// The convolution's store. With a residual the output is `add` of the residual and the rounded
// convolution (the bf16 the separate launch stored and `add` read back), written in one launch.
__device__ __forceinline__ void conv_put(Rows out, Rows res, int t, int c, float v) {
    if (res.p)
        v = get(res, t, c) + bf16_to_f32(f32_to_bf16(v));
    put(out, t, c, v);
}
// One lane owns a sequence/channel and its three cached inputs. A cold slot
// starts at zero. All four convolution sites have distinct state groups.
__device__ __forceinline__ void conv(Rows x, const B* weights, Rows dyn, B* state, long slot_stride,
                     long chan_stride, long time_stride, const int* cu, const int* slots, int pitch,
                     const int* ctx, Rows out, int width, int head_dim, const int* accepted,
                     int depth, Rows res) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y;
    if (c >= width || slots[s * pitch] < 0)
        return;
    B* cache = state + slots[s * pitch] * slot_stride + c * chan_stride;
    float history[4] = {};
    const int offset = accepted ? min(max(accepted[s] - 1, 0), depth - 3) : 0;
    for (int lag = 1; lag < 4; ++lag)
        history[lag] = ctx[s] ? bf16_to_f32(cache[(offset + 3 - lag) * time_stride]) : 0;
    if (accepted) {
        // Slot k-1 begins the three inputs after accepting k rows of this verify.
        cache[0] = f32_to_bf16(history[2]);
        cache[time_stride] = f32_to_bf16(history[1]);
    }
    for (int t = cu[s]; t < cu[s + 1]; ++t) {
        history[0] = get(x, t, c);
        if (accepted && t - cu[s] + 2 < depth)
            cache[(t - cu[s] + 2) * time_stride] = f32_to_bf16(history[0]);
        float v = history[0];
        for (int lag = 0; lag < 4; ++lag) {
            float tap = bf16_to_f32(weights[dyn.p ? lag * width + c : c * 4 + 3 - lag]);
            if (dyn.p)
                tap += get(dyn, t, (c / head_dim) * 4 + lag);
            v += history[lag] * tap;
        }
        conv_put(out, res, t, c, v * (dyn.p ? 1.f / 3.f : 0.4472135954999579f));
        for (int lag = 3; lag; --lag)
            history[lag] = history[lag - 1];
    }
    if (accepted)
        return;
    for (int lag = 1; lag < 4; ++lag)
        cache[(3 - lag) * time_stride] = f32_to_bf16(history[lag]);
}
// In a tree, the speculative window stores inputs by physical node row. Rebuild the
// three committed inputs from the previous path before reusing that window.
__device__ __forceinline__ void conv_tree(Rows x, const B* weights, Rows dyn, B* state, long slot_stride,
                          long chan_stride, long time_stride, const int* cu, const int* slots,
                          int pitch, const int* ctx, Rows out, int width, int hd,
                          const int* accepted, const int* parents, const int* path, int path_pitch,
                          Rows res) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y;
    if (c >= width || slots[s * pitch] < 0) return;
    B* cache = state + slots[s * pitch] * slot_stride + c * chan_stride;
    const int* previous = path ? path + s * path_pitch : nullptr;
    float prior[3];
    for (int i = 0; i < 3; ++i) {
        int index = accepted[s] - 1 + i;
        if (index > 2 && previous && previous[0] > 0)
            index = 2 + previous[index - 3];
        prior[i] = ctx[s] ? bf16_to_f32(cache[index * time_stride]) : 0.f;
    }
    cache[0] = f32_to_bf16(prior[1]);
    cache[time_stride] = f32_to_bf16(prior[2]);
    const int start = cu[s];
    for (int t = start; t < cu[s + 1]; ++t) {
        int node = t - start;
        float v = get(x, t, c);
        cache[(2 + node) * time_stride] = f32_to_bf16(v);
        for (int lag = 0; lag < 4; ++lag) {
            float sample = node < 0 ? prior[3 + node] : bf16_to_f32(cache[(2 + node) * time_stride]);
            float tap = bf16_to_f32(weights[dyn.p ? lag * width + c : c * 4 + 3 - lag]);
            if (dyn.p) tap += get(dyn, t, (c / hd) * 4 + lag);
            v += sample * tap;
            node = node < 0 || !parents || parents[start + node] == -2 ? node - 1 : parents[start + node];
        }
        conv_put(out, res, t, c, v * (dyn.p ? 1.f / 3.f : 0.4472135954999579f));
    }
}
// For a chunked prefill, waves own different times of the same channels.
// Snapshot the prior state before writing the last three inputs. Short and
// empty sequences in a mixed batch preserve the same history as decode.
__device__ __forceinline__ void conv_prefill(Rows x, const B* weights, Rows dyn, B* state, long slot_stride,
                             long chan_stride, long time_stride, const int* cu, const int* slots,
                             int pitch, const int* ctx, Rows out, int width, int head_dim,
                             const int*, int, Rows res) {
    int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    int c = blockIdx.x * 32 + lane, s = blockIdx.y, slot = slots[s * pitch];
    if (slot < 0)
        return;
    __shared__ B prior[3][32];
    int begin = cu[s], end = cu[s + 1];
    B* cache = state + slot * slot_stride + min(c, width - 1) * chan_stride;
    if (wave < 3 && c < width)
        prior[wave][lane] = ctx[s] ? cache[wave * time_stride] : 0;
    __syncthreads();
    if (c >= width)
        return;
    float taps[4];
    for (int lag = 0; lag < 4; ++lag)
        taps[lag] = bf16_to_f32(weights[dyn.p ? lag * width + c : c * 4 + 3 - lag]);
    for (int t = begin + wave; t < end; t += blockDim.x / 32) {
        float v = get(x, t, c);
        for (int lag = 0; lag < 4; ++lag) {
            float sample = t - lag >= begin ? get(x, t - lag, c)
                                            : bf16_to_f32(prior[3 + t - lag - begin][lane]);
            float tap = taps[lag];
            if (dyn.p)
                tap += get(dyn, t, (c / head_dim) * 4 + lag);
            v += sample * tap;
        }
        conv_put(out, res, t, c, v * (dyn.p ? 1.f / 3.f : 0.4472135954999579f));
    }
    if (wave < 3) {
        int t = end - 3 + wave;
        cache[wave * time_stride] = t >= begin ? x.p[t * x.ld + c] : prior[3 + t - begin][lane];
    }
}
// Each wave accumulates a disjoint stripe of keys. Merge the online softmax
// states at a common maximum. Only the first stripe includes the learned sink.
constexpr int attn_waves = 4, split_cap = 32, split_rows = 16;
struct Partial {
    float value[128], peak, den;
};
template <bool Cooperate, bool Draft = false>
__device__ __forceinline__ void attention(Rows q, Rows rel, Rows sinks, const B* table, const B* cache,
                          long block_stride, long head_stride, const int* blocks, int pitch,
                          const int* used, const int* cu, int seqs, Rows out, int window, int hd,
                          int ratio, int rd, int extent, int page, Partial* partial) {
    int t = blockIdx.y, h = blockIdx.x, lane = threadIdx.x % 32, wave = threadIdx.x / 32, s = 0;
    while (s + 1 < seqs && cu[s + 1] <= t)
        ++s;
    int last = used[s] - (cu[s + 1] - t), first = window ? max(0, last - window + 1) : 0;
    if constexpr (Draft) {
        last = used[s] - 1;
        first = window ? max(0, used[s] - (cu[s + 1] - cu[s]) - window) : 0;
    }
    float query[4], acc[4] = {};
    for (int i = 0; i < 4; ++i)
        query[i] = get(q, t, h * hd + 32 * i + lane);
    float rv = lane < rd ? get(rel, t, h * rd + lane) : 0,
          peak = Draft ? -INFINITY : get(sinks, t, h), den = 0;
    // A finite initial maximum matters only once a stripe has a contribution.
    if (!Draft && (!Cooperate || (blockIdx.z == 0 && wave == 0)))
        den = 1;
    else
        peak = -INFINITY;
    for (int k = first + (Cooperate ? blockIdx.z * attn_waves + wave : 0); k <= last;
         k += Cooperate ? gridDim.z * attn_waves : 1) {
        int block = blocks[s * pitch + k / page];
        if (block < 0)
            continue;
        auto p = cache + block * block_stride + (h / ratio) * head_stride + (k % page) * 2 * hd;
        int dist = last - k;
        float dot = 0;
        for (int i = 0; i < 4; ++i)
            dot += query[i] * bf16_to_f32(p[32 * i + lane]);
        dot *= rsqrtf(float(hd));
        if (lane < rd && dist < extent)
            dot += rv * bf16_to_f32(table[lane * extent + dist]);
        for (int d = 16; d; d /= 2)
            dot += __shfl_xor(dot, d, 32);
        float m = fmaxf(peak, dot), a = expf(peak - m), b = expf(dot - m);
        for (int i = 0; i < 4; ++i)
            acc[i] = acc[i] * a + b * bf16_to_f32(p[hd + 32 * i + lane]);
        peak = m;
        den = den * a + b;
    }
    if constexpr (!Cooperate) {
        for (int i = 0; i < 4; ++i)
            put(out, t, h * hd + 32 * i + lane, acc[i] / den);
        return;
    }
    __shared__ Partial stripes[attn_waves];
    if (!lane) {
        stripes[wave].peak = peak;
        stripes[wave].den = den;
    }
    for (int i = 0; i < 4; ++i)
        stripes[wave].value[32 * i + lane] = acc[i];
    __syncthreads();
    if (wave)
        return;
    peak = stripes[0].peak;
    for (int j = 1; j < attn_waves; ++j)
        peak = fmaxf(peak, stripes[j].peak);
    float sum[4] = {};
    den = 0;
    for (int j = 0; j < attn_waves; ++j) {
        float scale = stripes[j].den ? expf(stripes[j].peak - peak) : 0;
        den += scale * stripes[j].den;
        for (int i = 0; i < 4; ++i)
            sum[i] += stripes[j].value[32 * i + lane] * scale;
    }
    if (partial) {
        auto& dst = partial[(t * gridDim.x + h) * gridDim.z + blockIdx.z];
        if (!lane) {
            dst.peak = peak;
            dst.den = den;
        }
        for (int i = 0; i < 4; ++i)
            dst.value[32 * i + lane] = sum[i];
    } else {
        for (int i = 0; i < 4; ++i)
            put(out, t, h * hd + 32 * i + lane, sum[i] / den);
    }
}
// A thread's loads go out a batch at a time: read one stripe after another, each waited for the
// one before it. The sums run over the stripes in the same order.
__device__ __forceinline__ void merge_attention(const Partial* partial, Rows out, int splits) {
    constexpr int U = 8;
    int t = blockIdx.y, h = blockIdx.x, c = threadIdx.x;
    const Partial* src = partial + (t * gridDim.x + h) * splits;
    float peak = src[0].peak, sum = 0, den = 0;
    for (int j0 = 1; j0 < splits; j0 += U) {
        float p[U];
#pragma unroll
        for (int u = 0; u < U; ++u)
            p[u] = src[j0 + u < splits ? j0 + u : 0].peak;
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (j0 + u < splits)
                peak = fmaxf(peak, p[u]);
    }
    for (int j0 = 0; j0 < splits; j0 += U) {
        float p[U], v[U], d[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const Partial& part = src[j0 + u < splits ? j0 + u : 0];
            p[u] = part.peak;
            v[u] = part.value[c];
            d[u] = part.den;
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (j0 + u < splits) {
                float scale = expf(p[u] - peak);
                sum += scale * v[u];
                den += scale * d[u];
            }
    }
    put(out, t, h * 128 + c, sum / den);
}
// The attention's epilogue in one launch, a block a (head, row): merge_attention when there are
// partials (else the attention's stored row), times sigmoid of the gate, then quant_act_fp8 of the
// product; a head is one 128-column group. Each step rounds to bf16 as the launches it replaces
// (`sigmoid`, `mul`, `quant_act_fp8`) stored and read back.
__device__ __forceinline__ void attention_gate_quant(const Partial* partial, Rows out, Rows gate,
                                                      uint8_t* q, float* s, long qp, long sp,
                                                      int splits) {
    constexpr int U = 8;
    int t = blockIdx.y, h = blockIdx.x, c = threadIdx.x;
    B head;
    if (partial) {
        const Partial* src = partial + (t * gridDim.x + h) * splits;
        float peak = src[0].peak, sum = 0, den = 0;
        for (int j0 = 1; j0 < splits; j0 += U) {
            float p[U];
#pragma unroll
            for (int u = 0; u < U; ++u)
                p[u] = src[j0 + u < splits ? j0 + u : 0].peak;
#pragma unroll
            for (int u = 0; u < U; ++u)
                if (j0 + u < splits)
                    peak = fmaxf(peak, p[u]);
        }
        for (int j0 = 0; j0 < splits; j0 += U) {
            float p[U], v[U], d[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const Partial& part = src[j0 + u < splits ? j0 + u : 0];
                p[u] = part.peak;
                v[u] = part.value[c];
                d[u] = part.den;
            }
#pragma unroll
            for (int u = 0; u < U; ++u)
                if (j0 + u < splits) {
                    float scale = expf(p[u] - peak);
                    sum += scale * v[u];
                    den += scale * d[u];
                }
        }
        head = f32_to_bf16(sum / den);
    } else
        head = out.p[t * out.ld + h * 128 + c];
    const B g = f32_to_bf16(1.0f / (1.0f + expf(-get(gate, t, h * 128 + c))));
    const B y = f32_to_bf16(bf16_to_f32(head) * bf16_to_f32(g));
    out.p[t * out.ld + h * 128 + c] = y;
    const float v = bf16_to_f32(y);
    __shared__ float top[4];
    float m = r4d_wave_max(fabsf(v));
    if (!(c & 31))
        top[c >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(top[0], top[1]), fmaxf(top[2], top[3]));
    const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
    if (!c)
        s[t * sp + h] = sc;
    const float inv = 1.0f / sc;
    const int pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v * inv, -448.0f), 448.0f), 0.0f, 0, false);
    q[t * qp + h * 128 + c] = (uint8_t)pk;
}
// One RDNA4 wave computes 16 queries by 16 paged keys. The score fragment
// indexes queries by lane and keys by accumulator element, exactly the
// orientation needed to feed probabilities into the second matrix product.
using B8 = short __attribute__((ext_vector_type(8)));
using F8 = float __attribute__((ext_vector_type(8)));
__device__ F8 attn_mma(B8 a, B8 b, F8 acc) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
}
template <bool Draft = false, bool Split = Draft, bool Tree = false>
__device__ __forceinline__ void attention_prefill(Rows q, Rows rel, Rows sinks, const B* table, const B* cache,
                                  long block_stride, long head_stride, const int* blocks,
                                  const int* used, Rows out, int count, int ratio, int extent,
                                  int window, int page_size, Partial* partial, const int* parents) {
    int h = blockIdx.x, lane = threadIdx.x, col = lane % 16, half = lane / 16;
    int t0 = int(blockIdx.y) * 16, t = min(t0 + col, count - 1);
    int past = used[0] - count, last = past + t;
    // KV rows after past are stored by physical row. Each query's mask gives its
    // visible nodes; their ordinal on the path gives their true relative distance.
    unsigned ancestors = 0;
    if constexpr (Tree) {
        for (int row = t; row >= 0; row = parents[row] == -2 ? row-1 : parents[row])
            ancestors |= 1u << row;
        last = past + __builtin_popcount(ancestors) - 1;
    }
    int first = window ? max(0, last - window + 1) : 0;
    int oldest = window ? max(0, past + t0 - window + 1) : 0;
    if constexpr (Draft) {
        last = used[0] - 1;
        first = oldest = window ? max(0, past - window) : 0;
    }
    int begin = oldest / 16;
    int newest = past + min(t0 + 15, count - 1);
    if constexpr (Draft)
        newest = last;
    int end = newest / 16;
    B8 query[8];
    float rv[16];
    F8 values[8] = {};
    for (int i = 0; i < 8; ++i)
        __builtin_memcpy(&query[i], q.p + t * q.ld + h * 128 + i * 16 + half * 8, 16);
    if constexpr (!Draft)
        for (int d = 0; d < 16; ++d)
            rv[d] = get(rel, t, h * 16 + d);
    const bool sink = !Draft && (!Split || blockIdx.z == 0);
    float peak = sink ? get(sinks, t, h) : -INFINITY, den = sink ? 1 : 0;
    for (int page = begin + blockIdx.z; page <= end; page += gridDim.z) {
        int key0 = page * 16;
        int physical = blocks[key0 / page_size];
        if (physical < 0)
            continue;
        const B* kv = cache + physical * block_stride + (h / ratio) * head_stride +
                      (key0 % page_size) * 256;
        F8 scores = {};
        for (int i = 0; i < 8; ++i) {
            B8 k{};
            if (key0 + col >= oldest && key0 + col <= newest)
                __builtin_memcpy(&k, kv + col * 256 + i * 16 + half * 8, 16);
            scores = attn_mma(k, query[i], scores);
        }
        float m = peak;
        for (int j = 0; j < 8; ++j) {
            int key = page * 16 + half * 8 + j, dist = last - key;
            bool visible = key >= first && key <= last;
            if constexpr (Tree) {
                if (key >= past) {
                    const int row = key - past;
                    visible = row < count && ((ancestors >> row) & 1u);
                    dist = visible ? __builtin_popcount(ancestors >> (row + 1)) : 0;
                    if (window && dist >= window) visible = false;
                }
            }
            float dot = scores[j] * 0.08838834764831844f;
            if (!Draft && dist >= 0 && dist < extent) {
                for (int d = 0; d < 16; ++d)
                    dot += rv[d] * bf16_to_f32(table[d * extent + dist]);
            }
            scores[j] = visible ? dot : -INFINITY;
            m = fmaxf(m, scores[j]);
        }
        m = fmaxf(m, __shfl_xor(m, 16, 32));
        float scale = Split && den == 0 ? 0 : expf(peak - m), sum = 0;
        B8 high, low;
        for (int j = 0; j < 8; ++j) {
            float prob = Split && m == -INFINITY ? 0 : expf(scores[j] - m);
            sum += prob;
            high[j] = f32_to_bf16(prob);
            low[j] = f32_to_bf16(prob - bf16_to_f32(high[j]));
        }
        den = den * scale + (sum + __shfl_xor(sum, 16, 32));
        peak = m;
        for (int i = 0; i < 8; ++i) {
            B8 v;
            for (int j = 0; j < 8; ++j)
                v[j] = key0 + half * 8 + j >= oldest && key0 + half * 8 + j <= newest
                           ? kv[(half * 8 + j) * 256 + 128 + i * 16 + col] : 0;
            // The residual term retains FP32 softmax precision even when a
            // probability is too small to represent in FP16.
            auto prod = attn_mma(v, low, F8{});
            values[i] = attn_mma(v, high, values[i] * scale + prod);
        }
    }
    if (t0 + col >= count)
        return;
    if constexpr (Split) {
        if (partial) {
            Partial& p = partial[(t * gridDim.x + h) * gridDim.z + blockIdx.z];
            if (!half) {
                p.peak = peak;
                p.den = den;
            }
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 8; ++j)
                    p.value[i * 16 + half * 8 + j] = values[i][j];
            return;
        }
    }
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j)
            put(out, t, h * 128 + i * 16 + half * 8 + j, values[i][j] / den);
}
bool matrix(const RadTensor* t, int n) {
    return t && t->dtype == RAD_BF16 && t->rank == 2 && t->shape[0] > 0 && t->shape[1] == n &&
           t->stride[1] == 1 && t->stride[0] >= n;
}
bool ints(const RadTensor* t) { return t && t->dtype == RAD_I32 && r4d_contig(t); }
} // namespace

extern "C" int r4d_rad_inkling_mix(const RadArgs* a, RadStream stream) {
    const auto *y = r4d_opt(a, 6), *q = r4d_opt(a, 5);
    int n = r4d_geti_or(a, "n", 0), qr = r4d_geti_or(a, "query", 0);
    if (!matrix(y, n) || !q || q->dtype != RAD_F32 || qr < 0 || r4d_numel(q) < (qr + 1) * n)
        return RAD_E_SHAPE;
    Bank bank{};
    int count = 0;
    for (int i = 0; i < 5; ++i)
        if (const auto* t = r4d_opt(a, i)) {
            if (!matrix(t, n) || t->shape[0] != y->shape[0])
                return RAD_E_SHAPE;
            bank.state[count++] = rows(t);
        }
    if (!count)
        return RAD_E_SHAPE;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(y->shape[0]);
#define R4D_INKLING_MIX(N)                                                                          \
    R4dKernel<&mix<N>>::launch(chain, dim3(y->shape[0]), dim3(N * threads), (hipStream_t)stream,     \
                               bank, (const float*)q->data + qr * n, rows(y), n)
    switch (count) {
    case 1: R4D_INKLING_MIX(1); break;
    case 2: R4D_INKLING_MIX(2); break;
    case 3: R4D_INKLING_MIX(3); break;
    case 4: R4D_INKLING_MIX(4); break;
    default: R4D_INKLING_MIX(5); break;
    }
#undef R4D_INKLING_MIX
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
/* One or two decoder input sites (r4d_inkling_front.cuh). Operands: the residual and up to four
 * saved blocks, the previous pass's output and block (with the cross-pass controller), then a
 * site at a time: the depth query, the mixture, the message query, the bottleneck, gain and
 * forget weights, the message, the controller's [unit pair | bottleneck] row, the input norm's
 * gain and its bf16 row, codes and scales. */
extern "C" int r4d_rad_inkling_front(const RadArgs* a, RadStream stream) {
#if defined(__HIP__)
    enum { CUR = 0, PREV_OUT = 5, PREV_BLOCK, SITE, PER_SITE = 12 };
    enum { QUERY = 0, MIXED, MQUERY, WDOWN, WGAIN, WFORGET, MESSAGE, CTL, GAIN, Y, Q, S };
    if (!a || a->n_t < SITE + PER_SITE)
        return RAD_E_INVAL;
    const int n = r4d_geti_or(a, "n", 0), nkb = (n + 127) / 128;
    const int rank = r4d_geti_or(a, "rank", 0);
    const auto *po = r4d_opt(a, PREV_OUT), *pb = r4d_opt(a, PREV_BLOCK);
    const bool fb = po != nullptr;
    if (n < 16 || n % 16 || r4d_geti_or(a, "group", 128) != 128)
        return RAD_E_SHAPE;
    Front f{};
    int count = 0, sites = 0;
    long M = 0;
    for (int i = 0; i < 5; ++i)
        if (const auto* t = r4d_opt(a, CUR + i)) {
            if (!matrix(t, n) || (count && t->shape[0] != M))
                return RAD_E_SHAPE;
            M = t->shape[0];
            f.bank.state[count++] = rows(t);
        }
    if (count < 2)
        return RAD_E_SHAPE;
    if (fb) {
        /* One row tile of the projections; the controller's rank is four k steps. */
        if (M > 16 || rank != 64 || !matrix(po, n) || !matrix(pb, n) || po->shape[0] != M ||
            pb->shape[0] != M)
            return M > 16 ? RAD_E_UNSUPPORTED : RAD_E_SHAPE;
        f.prev_out = rows(po);
        f.prev_block = rows(pb);
    }
    for (int k = 0; k < 2; ++k) {
        const int at = SITE + k * PER_SITE;
        if (a->n_t < at + PER_SITE || !r4d_opt(a, at + MIXED))
            break;
        const auto *query = r4d_opt(a, at + QUERY), *mixed = r4d_opt(a, at + MIXED),
                   *gain = r4d_opt(a, at + GAIN), *y = r4d_opt(a, at + Y), *q = r4d_opt(a, at + Q),
                   *sc = r4d_opt(a, at + S);
        const int qr = r4d_geti_or(a, k ? "query1" : "query0", 0);
        if (!matrix(mixed, n) || mixed->shape[0] != M || !query || query->dtype != RAD_F32 ||
            qr < 0 || r4d_numel(query) < (qr + 1) * long(n) || !gain ||
            (gain->dtype != RAD_F32 && gain->dtype != RAD_BF16) || r4d_numel(gain) != n || !q ||
            !sc || q->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32 || q->rank != 2 ||
            sc->rank != 2 || q->shape[0] != M || q->shape[1] != n || sc->shape[0] != M ||
            sc->shape[1] != nkb || q->stride[1] != 1 || sc->stride[1] != 1 || q->stride[0] < n ||
            sc->stride[0] < nkb || (y && (!matrix(y, n) || y->shape[0] != M)))
            return RAD_E_SHAPE;
        FrontSite& fs = f.site[k];
        fs.query = (const float*)query->data + long(qr) * n;
        fs.mixed = rows(mixed);
        fs.gain = gain->data;
        fs.gain_f32 = gain->dtype == RAD_F32;
        fs.y = y ? (B*)y->data : nullptr;
        fs.y_ld = y ? long(y->stride[0]) : 0;
        fs.q = (uint8_t*)q->data;
        fs.q_ld = q->stride[0];
        fs.s = (float*)sc->data;
        fs.s_ld = sc->stride[0];
        if (fb) {
            const auto *mq = r4d_opt(a, at + MQUERY), *wd = r4d_opt(a, at + WDOWN),
                       *wg = r4d_opt(a, at + WGAIN), *wf = r4d_opt(a, at + WFORGET),
                       *msg = r4d_opt(a, at + MESSAGE), *ctl = r4d_opt(a, at + CTL);
            const int mqr = r4d_geti_or(a, k ? "mquery1" : "mquery0", -1);
            auto dense = [&](const RadTensor* t, long rows_, long cols) {
                return t && t->dtype == RAD_BF16 && r4d_contig(t) && r4d_numel(t) == rows_ * cols;
            };
            if (!matrix(msg, n) || !matrix(ctl, 2 * n + rank) || msg->shape[0] != M ||
                ctl->shape[0] != M || ctl->stride[0] % 4 || !mq || mq->dtype != RAD_F32 ||
                mqr < 0 || r4d_numel(mq) < (mqr + 1) * long(n) || !dense(wd, rank, 2L * n) ||
                !dense(wg, n, rank) || !dense(wf, n, rank))
                return RAD_E_SHAPE;
            fs.mquery = (const float*)mq->data + long(mqr) * n;
            fs.message = rows(msg);
            fs.ctl = rows(ctl);
            fs.wdown = (const B*)wd->data;
            fs.wgain = (const B*)wg->data;
            fs.wforget = (const B*)wf->data;
        }
        ++sites;
    }
    if (!sites)
        return RAD_E_SHAPE;
    f.width = n;
    f.rows = (int)M;
    f.eps = (float)r4d_getf(a, "eps", 1e-6);
    f.wadd = (float)r4d_getf(a, "wadd", 0.0);
    if (fb) {
        /* The splits gemm_bf16_nt_m64 takes for these two shapes, by the same law. */
        Cfg down, gate;
        int rc = cfg_for(a, 2LL * n, M, 16, BR_FLAT, &down, rank / 16);
        if (rc == RAD_OK)
            rc = cfg_for(a, rank, M, 16, BR_FLAT, &gate, n / 16);
        if (rc != RAD_OK)
            return rc;
        if (down.wv != 1 || gate.wv != 1 || down.sk > 16 || (2 * n) % (down.sk * 16) ||
            rank % (gate.sk * 16))
            return RAD_E_UNSUPPORTED;
        f.rank = rank;
        f.skd = down.sk;
        f.skg = gate.sk;
    }
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    const hipStream_t st = (hipStream_t)stream;
    const dim3 by_row(M, sites);
#define R4D_INKLING_FRONT(N)                                                                        \
    do {                                                                                            \
        if (fb)                                                                                     \
            R4dKernel<&front_mix<N, true>>::launch(chain, by_row, dim3(front_threads), st, f);      \
        else                                                                                        \
            R4dKernel<&front_mix<N, false>>::launch(chain, by_row, dim3(front_threads), st, f);     \
    } while (0)
    /* `stage` 1 to 4 (with the controller): only that launch of the four, so a caller with
     * several site groups can issue a stage across the groups and have its launches overlap. */
    const int stage = r4d_geti_or(a, "stage", 0);
    if (stage < 0 || stage > 4 || (stage && !fb))
        return RAD_E_INVAL;
    if (stage <= 1)
        switch (count) {
        case 2: R4D_INKLING_FRONT(2); break;
        case 3: R4D_INKLING_FRONT(3); break;
        case 4: R4D_INKLING_FRONT(4); break;
        default: R4D_INKLING_FRONT(5); break;
        }
#undef R4D_INKLING_FRONT
    if (fb) {
        if (!stage || stage == 2)
            R4dKernel<&front_down>::launch(chain, dim3(rank / 16, sites), dim3(f.skd * 32), st, f);
        if (!stage || stage == 3)
            R4dKernel<&front_gate>::launch(chain,
                                           dim3((n / 16 + front_tiles - 1) / front_tiles, sites),
                                           dim3(front_tiles * 32), st, f);
        if (!stage || stage == 4)
            R4dKernel<&front_norm>::launch(chain, by_row, dim3(front_threads), st, f);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
#else
    (void)a;
    (void)stream;
    return RAD_E_UNSUPPORTED;
#endif
}
extern "C" int r4d_rad_inkling_clip(const RadArgs* a, RadStream s) {
    auto *x = r4d_opt(a, 0), *g = r4d_opt(a, 1), *p = r4d_opt(a, 2);
    int n = r4d_geti_or(a, "n", 0), d = r4d_geti_or(a, "dim", 0);
    if (!matrix(x, n) || d <= 0 || d > threads || n % d || !ints(p) || r4d_numel(p) < x->shape[0] ||
        (g && (g->dtype != RAD_BF16 || r4d_numel(g) != n)))
        return RAD_E_SHAPE;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(x->shape[0]);
    if (auto* x2 = r4d_opt(a, 3)) {
        auto* g2 = r4d_opt(a, 4);
        int n2 = r4d_geti_or(a, "n2", 0), d2 = r4d_geti_or(a, "dim2", 0);
        if (!matrix(x2, n2) || x2->shape[0] != x->shape[0] || d2 <= 0 || d2 > threads || n2 % d2 ||
            (g2 && (g2->dtype != RAD_BF16 || r4d_numel(g2) != n2)))
            return RAD_E_SHAPE;
        R4dKernel<&clip_pair>::launch(chain, dim3(n / d + n2 / d2, x->shape[0]), dim3(threads),
                                      (hipStream_t)s, rows(x), (const B*)r4d_p(g), rows(x2),
                                      (const B*)r4d_p(g2), (const int*)p->data, n / d, d, d2,
                                      float(r4d_getf(a, "cap", 0)), float(r4d_getf(a, "cap2", 0)),
                                      float(r4d_getf(a, "alpha", 0)), float(r4d_getf(a, "floor", 1)));
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    R4dKernel<&clip>::launch(chain, dim3(n / d, x->shape[0]), dim3(threads), (hipStream_t)s, rows(x),
                       (const B*)r4d_p(g), (const int*)p->data, n / d, d,
                       float(r4d_getf(a, "cap", 0)), float(r4d_getf(a, "alpha", 0)),
                       float(r4d_getf(a, "floor", 1)));
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
/* Operands: k [M, n] and v [M, n] (both rewritten), slot_mapping [M] i32, the paged cache
 * [blocks, kv heads, block_size, 2 * dim] bf16. */
extern "C" int r4d_rad_inkling_kv_finish(const RadArgs* a, RadStream s) {
    auto *k = r4d_opt(a, 0), *v = r4d_opt(a, 1), *sm = r4d_opt(a, 2), *kv = r4d_opt(a, 3);
    const int n = r4d_geti_or(a, "n", 0), d = r4d_geti_or(a, "dim", 0);
    const int bs = r4d_geti_or(a, "block_size", 0);
    if (!matrix(k, n) || !matrix(v, n) || k->shape[0] != v->shape[0] || d <= 0 || d > threads ||
        n % d || !ints(sm) || r4d_numel(sm) < k->shape[0] || !kv || kv->dtype != RAD_BF16 ||
        kv->rank != 4 || !r4d_contig(kv) || kv->shape[1] != n / d || bs <= 0 || kv->shape[2] != bs ||
        kv->shape[3] != 2 * d)
        return RAD_E_SHAPE;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(k->shape[0]);
    R4dKernel<&kv_finish>::launch(chain, dim3(n / d, k->shape[0]), dim3(threads), (hipStream_t)s,
                                  rows(k), rows(v), (const int*)sm->data, (B*)kv->data, d,
                                  float(r4d_getf(a, "cap", 0)), float(r4d_getf(a, "eps", 1e-6)), bs,
                                  int(kv->shape[0]), n / d);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int r4d_rad_inkling_control(const RadArgs* a, RadStream s) {
    int n = r4d_geti_or(a, "n", 0);
    Rows r[5];
    long m = 0;
    for (int i = 0; i < 5; ++i) {
        auto* t = r4d_opt(a, i);
        if (!matrix(t, n) || (i && t->shape[0] != m))
            return RAD_E_SHAPE;
        m = t->shape[0];
        r[i] = rows(t);
    }
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(m);
    R4dKernel<&control>::launch(chain, dim3((n + 127) / 128, m), dim3(128), (hipStream_t)s, r[0], r[1],
                       r[2], r[3], r[4], n);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int r4d_rad_situ(const RadArgs* a, RadStream s) {
    int n = r4d_geti_or(a, "n", 0);
    auto *x = r4d_opt(a, 0), *y = r4d_opt(a, 1);
    float gc = r4d_getf(a, "gate_cap", 0), uc = r4d_getf(a, "up_cap", 0);
    if (!matrix(x, 2 * n) || !matrix(y, n) || x->shape[0] != y->shape[0] || gc <= 0 || uc <= 0)
        return RAD_E_SHAPE;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(y->shape[0]);
    R4dKernel<&situ>::launch(chain, dim3((n + 127) / 128, y->shape[0]), dim3(128), (hipStream_t)s,
                       rows(x), rows(y), n, gc, uc);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
/* Operands: gate_up [M, 2n], q [M, n] E4M3, scale [M, n/128] f32, out_bf16 [M, n] optional. The
 * rows are routed rows (tokens x top-k), so the chained form is taken to eight times the token
 * bound: the grid is rows x a block or two. */
extern "C" int r4d_rad_situ_quant_fp8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3)
        return RAD_E_INVAL;
    const auto *gu = r4d_opt(a, 0), *q = r4d_opt(a, 1), *sc = r4d_opt(a, 2), *y = r4d_opt(a, 3);
    const int n = r4d_geti_or(a, "n", 0), nkb = n / 128;
    const float gc = r4d_getf(a, "gate_cap", 0), uc = r4d_getf(a, "up_cap", 0);
    if (n < 128 || n % 128 || r4d_geti_or(a, "group", 128) != 128 || !matrix(gu, 2 * n) || !q ||
        !sc || q->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32 || !q->data || !sc->data ||
        q->rank != 2 || sc->rank != 2 || q->shape[0] != gu->shape[0] || q->shape[1] != n ||
        sc->shape[0] != gu->shape[0] || sc->shape[1] != nkb || q->stride[1] != 1 ||
        sc->stride[1] != 1 || q->stride[0] < n || sc->stride[0] < nkb ||
        (y && (!matrix(y, n) || y->shape[0] != gu->shape[0])) || !(gc > 0) || !(uc > 0))
        return RAD_E_SHAPE;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok((gu->shape[0] + 7) / 8);
    const int waves = nkb < 8 ? nkb : 8;
    R4dKernel<&situ_quant>::launch(chain, dim3(gu->shape[0], (nkb + waves - 1) / waves),
                                   dim3(32 * waves), (hipStream_t)s, (const B*)gu->data,
                                   y ? (B*)y->data : nullptr, (uint8_t*)q->data, (float*)sc->data,
                                   long(gu->stride[0]), y ? long(y->stride[0]) : 0L,
                                   long(q->stride[0]), long(sc->stride[0]), n, nkb, gc, uc);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int r4d_rad_inkling_conv(const RadArgs* a, RadStream s) {
    auto *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *d = r4d_opt(a, 2), *st = r4d_opt(a, 3),
         *cu = r4d_opt(a, 4), *idx = r4d_opt(a, 5), *ctx = r4d_opt(a, 6), *y = r4d_opt(a, 7);
    int n = r4d_geti_or(a, "n", 0), hd = r4d_geti_or(a, "dim", 0);
    if (!matrix(x, n) || !matrix(y, n) || x->shape[0] != y->shape[0] || !w ||
        w->dtype != RAD_BF16 || r4d_numel(w) != 4 * n || !st || st->rank != 3 ||
        st->dtype != RAD_BF16 || st->shape[1] != n || st->shape[2] < 3 || !ints(cu) || !ints(idx) ||
        !ints(ctx) || hd <= 0 || (d && (!matrix(d, 4 * (n / hd)) || d->shape[0] != x->shape[0])))
        return RAD_E_SHAPE;
    int ns = r4d_numel(cu) - 1;
    if (ns <= 0 || r4d_numel(idx) < ns || r4d_numel(ctx) < ns)
        return RAD_E_SHAPE;
    auto* accepted = r4d_opt(a, 8);
    if (accepted && (!ints(accepted) || r4d_numel(accepted) < ns))
        return RAD_E_SHAPE;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(x->shape[0]);
    auto* parent = r4d_opt(a, 9);
    auto* path = r4d_opt(a, 10);
    auto* res = r4d_opt(a, 11);
    if (res && (!matrix(res, n) || res->shape[0] != x->shape[0]))
        return RAD_E_SHAPE;
    if (parent || path) {
        if (!accepted || ns != 1 || st->shape[2] < x->shape[0] + 2 ||
            (parent && (!ints(parent) || r4d_numel(parent) != x->shape[0])) ||
            (path && (!ints(path) || path->rank != 2 || path->shape[0] != ns ||
                      path->shape[1] < st->shape[2] - 3)))
            return RAD_E_SHAPE;
#define R4D_INKLING_CONV_TREE(body)                                                                 \
    R4dKernel<&body>::launch(chain, dim3((n + 127) / 128, ns), dim3(128), (hipStream_t)s, rows(x),   \
                             (const B*)w->data, rows(d), (B*)st->data, st->stride[0], st->stride[1], \
                             st->stride[2], (const int*)cu->data, (const int*)idx->data,             \
                             int(r4d_numel(idx) / ns), (const int*)ctx->data, rows(y), n, hd,        \
                             (const int*)accepted->data,                                             \
                             parent ? (const int*)parent->data : nullptr,                            \
                             path ? (const int*)path->data : nullptr, path ? int(path->shape[1]) : 0, \
                             rows(res))
        R4D_INKLING_CONV_TREE(conv_tree);
#undef R4D_INKLING_CONV_TREE
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    const bool parallel = !accepted && x->shape[0] >= 16 && x->data != y->data;
    const int channels = parallel ? 32 : 128;
    const dim3 grid((n + channels - 1) / channels, ns), block(parallel ? 256 : 128);
#define R4D_INKLING_CONV(body)                                                                      \
    R4dKernel<&body>::launch(chain, grid, block, (hipStream_t)s, rows(x), (const B*)w->data, rows(d), \
                             (B*)st->data, st->stride[0], st->stride[1], st->stride[2],              \
                             (const int*)cu->data, (const int*)idx->data, int(r4d_numel(idx) / ns),  \
                             (const int*)ctx->data, rows(y), n, hd,                                  \
                             accepted ? (const int*)accepted->data : nullptr, int(st->shape[2]),     \
                             rows(res))
    if (parallel)
        R4D_INKLING_CONV(conv_prefill);
    else
        R4D_INKLING_CONV(conv);
#undef R4D_INKLING_CONV
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int64_t r4d_rad_inkling_attention_scratch(const RadArgs* a) {
    return split_rows * r4d_geti_or(a, "heads", 0) * split_cap * int64_t(sizeof(Partial));
}
extern "C" int r4d_rad_inkling_attention(const RadArgs* a, RadStream s) {
    auto *q = r4d_opt(a, 0), *r = r4d_opt(a, 1), *t = r4d_opt(a, 2), *b = r4d_opt(a, 3),
         *kv = r4d_opt(a, 4), *bt = r4d_opt(a, 5), *used = r4d_opt(a, 6), *cu = r4d_opt(a, 7),
         *y = r4d_opt(a, 8);
    int h = r4d_geti_or(a, "heads", 0), rd = r4d_geti_or(a, "rel", 0),
        extent = r4d_geti_or(a, "extent", 0);
    if (h <= 0 || rd <= 0 || rd > 32 || extent < 1 || !matrix(q, h * 128) || !matrix(r, h * rd) ||
        !matrix(t, h) || !matrix(y, h * 128) || q->shape[0] != r->shape[0] ||
        q->shape[0] != t->shape[0] || q->shape[0] != y->shape[0] || !b || b->dtype != RAD_BF16 ||
        r4d_numel(b) != rd * extent || !kv || kv->rank != 4 || kv->dtype != RAD_BF16 ||
        kv->shape[2] <= 0 || kv->shape[1] <= 0 || h % kv->shape[1] || kv->shape[3] != 256 || kv->stride[2] != 256 ||
        !bt || bt->dtype != RAD_I32 || bt->rank != 2 || !ints(cu) || !ints(used) ||
        r4d_numel(cu) != r4d_numel(used) + 1)
        return RAD_E_SHAPE;
    const auto* parents = r4d_opt(a, 9);
    if (parents && (!ints(parents) || r4d_numel(parents) != q->shape[0] || q->shape[0] > 16 ||
                    r4d_numel(used) != 1 || rd != 16 || kv->shape[2] % 16)) return RAD_E_SHAPE;
    int window = r4d_geti_or(a, "window", 0), splits = 1;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(q->shape[0]);
    /* With the gate and the codes' operands the op ends in attention_gate_quant: y is the gated
     * value and (codes, scale) its quantisation. */
    const auto *gate = r4d_opt(a, 10), *yq = r4d_opt(a, 11), *ys = r4d_opt(a, 12);
    if (gate && (!matrix(gate, h * 128) || gate->shape[0] != q->shape[0] || !yq || !ys ||
                 yq->dtype != RAD_F8E4M3 || ys->dtype != RAD_F32 || yq->rank != 2 || ys->rank != 2 ||
                 yq->shape[0] != q->shape[0] || ys->shape[0] != q->shape[0] ||
                 yq->shape[1] != h * 128 || ys->shape[1] != h || yq->stride[1] != 1 ||
                 ys->stride[1] != 1 || yq->stride[0] < h * 128 || ys->stride[0] < h))
        return RAD_E_SHAPE;
    auto finish = [&](const Partial* part) {
        if (hipGetLastError() != hipSuccess)
            return int(RAD_E_DEVICE);
        if (gate)
            R4dKernel<&attention_gate_quant>::launch(chain, dim3(h, q->shape[0]), dim3(128),
                                                     (hipStream_t)s, part, rows(y), rows(gate),
                                                     (uint8_t*)yq->data, (float*)ys->data,
                                                     long(yq->stride[0]), long(ys->stride[0]), splits);
        else if (part)
            R4dKernel<&merge_attention>::launch(chain, dim3(h, q->shape[0]), dim3(128),
                                                (hipStream_t)s, part, rows(y), splits);
        return hipGetLastError() == hipSuccess ? int(RAD_OK) : int(RAD_E_DEVICE);
    };
    if (q->shape[0] >= 32 && r4d_numel(used) == 1 && kv->shape[2] > 0 && kv->shape[2] % 16 == 0 && rd == 16) {
        R4dKernel<&attention_prefill<false>>::launch(chain, dim3(h, (q->shape[0] + 15) / 16), dim3(32),
                           (hipStream_t)s, rows(q), rows(r), rows(t), (const B*)b->data,
                           (const B*)kv->data, kv->stride[0], kv->stride[1], (const int*)bt->data,
                           (const int*)used->data, rows(y), int(q->shape[0]), h / int(kv->shape[1]),
                           extent, window, int(kv->shape[2]), nullptr, nullptr);
        return finish(nullptr);
    }
    if (q->shape[0] <= split_rows && a->scratch) {
        int keys = a->kv_used_max_h;
        if (window > 0 && (keys <= 0 || window < keys))
            keys = window;
        splits = keys <= 0 ? split_cap : std::min(split_cap, 1 + (keys - 1) / 32);
        if (a->scratch_bytes < int64_t(q->shape[0] * h * splits * sizeof(Partial)))
            splits = 1;
    }
    auto* partial = splits > 1 ? static_cast<Partial*>(a->scratch) : nullptr;
    // A verify has up to sixteen consecutive queries. Matrix cores reuse a
    // key/value tile across these rows; independent stripes fill the GPU
    // even for a single sequence. Only stripe zero owns the attention sink.
    if (parents || (q->shape[0] >= 5 && q->shape[0] <= split_rows && r4d_numel(used) == 1 &&
                    kv->shape[2] % 16 == 0 && rd == 16 && partial)) {
#define R4D_INKLING_VERIFY(body)                                                                    \
    R4dKernel<&body>::launch(chain, dim3(h, 1, splits), dim3(32), (hipStream_t)s, rows(q), rows(r),  \
                             rows(t), (const B*)b->data, (const B*)kv->data, kv->stride[0],          \
                             kv->stride[1], (const int*)bt->data, (const int*)used->data, rows(y),   \
                             int(q->shape[0]), h / int(kv->shape[1]), extent, window,                \
                             int(kv->shape[2]), partial,                                             \
                             parents ? (const int*)parents->data : nullptr)
        if (parents)
            R4D_INKLING_VERIFY((attention_prefill<false, true, true>));
        else
            R4D_INKLING_VERIFY((attention_prefill<false, true>));
#undef R4D_INKLING_VERIFY
        return finish(partial);
    }
    bool cooperate = q->shape[0] < 32;
#define R4D_INKLING_ATTN(body)                                                                      \
    R4dKernel<&body>::launch(chain, dim3(h, q->shape[0], splits),                                    \
                             dim3(cooperate ? 32 * attn_waves : 32), (hipStream_t)s, rows(q),        \
                             rows(r), rows(t), (const B*)b->data, (const B*)kv->data, kv->stride[0], \
                             kv->stride[1], (const int*)bt->data, int(bt->stride[0]),                \
                             (const int*)used->data, (const int*)cu->data, int(r4d_numel(used)),     \
                             rows(y), window, 128, h / int(kv->shape[1]), rd, extent,                \
                             int(kv->shape[2]), partial)
    if (cooperate)
        R4D_INKLING_ATTN(attention<true>);
    else
        R4D_INKLING_ATTN(attention<false>);
#undef R4D_INKLING_ATTN
    return finish(partial);
}

namespace {
// Insert one CLS per packed image. Patch rows are already ordered by 2x2
// merge cell. Positions use bilinear interpolation with align_corners=false.
__global__ void image_stem(Rows x, const int* coords, const int* cu, int segs, int P, const B* cls,
                           const B* cls_pos, const B* table, Rows y, int* with_cls, int* indices,
                           int* xy, int width, int side) {
    int p = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width)
        return;
    int s = 0;
    while (s + 1 < segs && cu[s + 1] <= p)
        ++s;
    int j = p + s + 1, r = coords[p], col = coords[P + p], height = coords[2 * P + p],
        w = coords[3 * P + p];
    float sy = fminf(side - 1, fmaxf(0, (r + .5f) * side / height - .5f));
    float sx = fminf(side - 1, fmaxf(0, (col + .5f) * side / w - .5f));
    int y0 = int(sy), y1 = min(y0 + 1, side - 1), x0 = int(sx), x1 = min(x0 + 1, side - 1);
    float fy = sy - y0, fx = sx - x0;
    float pos = (1 - fy) * ((1 - fx) * bf16_to_f32(table[(y0 * side + x0) * width + c]) +
                            fx * bf16_to_f32(table[(y0 * side + x1) * width + c])) +
                fy * ((1 - fx) * bf16_to_f32(table[(y1 * side + x0) * width + c]) +
                      fx * bf16_to_f32(table[(y1 * side + x1) * width + c]));
    put(y, j, c, get(x, p, c) + bf16_to_f32(f32_to_bf16(pos)));
    if (!c) {
        indices[p] = j;
        xy[2 * j] = col + 1;
        xy[2 * j + 1] = r + 1;
    }
    if (p == cu[s]) {
        put(y, j - 1, c, bf16_to_f32(cls[c]) + bf16_to_f32(cls_pos[c]));
        if (!c) {
            xy[2 * j - 2] = xy[2 * j - 1] = 0;
            with_cls[s] = cu[s] + s;
            if (s == segs - 1)
                with_cls[segs] = P + segs;
        }
    }
}
__global__ void image_rope(Rows qkv, const int* xy, int width) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (pair >= width)
        return;
    int c = pair * 2, offset = c % 64;
    float angle = xy[2 * t + offset / 32] * powf(10000.f, -float(offset % 32) / 32.f);
    float a = get(qkv, t, c), b = get(qkv, t, c + 1);
    float co = cosf(angle), si = sinf(angle);
    put(qkv, t, c, a * co - b * si);
    put(qkv, t, c + 1, b * co + a * si);
}
__global__ void scaled_residual(Rows x, Rows delta, const B* gain, int width) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c < width)
        put(x, t, c, get(x, t, c) + get(delta, t, c) * bf16_to_f32(gain[c]));
}
} // namespace
extern "C" int r4d_rad_inkling_image_stem(const RadArgs* a, RadStream s) {
    auto *x = r4d_opt(a, 0), *coords = r4d_opt(a, 1), *cu = r4d_opt(a, 2), *cls = r4d_opt(a, 3),
         *cp = r4d_opt(a, 4), *pos = r4d_opt(a, 5), *y = r4d_opt(a, 6), *ext = r4d_opt(a, 7),
         *ids = r4d_opt(a, 8), *xy = r4d_opt(a, 9);
    int n = r4d_geti_or(a, "n", 0), side = r4d_geti_or(a, "side", 0);
    if (!matrix(x, n) || !matrix(y, n) || side <= 0 || !ints(coords) || !ints(cu) || !ints(ext) ||
        !ints(ids) || !ints(xy))
        return RAD_E_SHAPE;
    int P = x->shape[0], segs = r4d_numel(cu) - 1;
    if (segs < 1 || y->shape[0] != P + segs || r4d_numel(xy) != 2 * (P + segs) ||
        r4d_numel(ids) != P || r4d_numel(ext) != segs + 1 || r4d_numel(coords) != 4 * P)
        return RAD_E_SHAPE;
    for (auto* w : {cls, cp, pos})
        if (!w || w->dtype != RAD_BF16)
            return RAD_E_DTYPE;
    if (r4d_numel(cls) != n || r4d_numel(cp) != n || r4d_numel(pos) != n * side * side)
        return RAD_E_SHAPE;
    hipLaunchKernelGGL(image_stem, dim3((n + 127) / 128, P), dim3(128), 0, (hipStream_t)s, rows(x),
                       (const int*)coords->data, (const int*)cu->data, segs, P, (const B*)cls->data,
                       (const B*)cp->data, (const B*)pos->data, rows(y), (int*)ext->data,
                       (int*)ids->data, (int*)xy->data, n, side);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int r4d_rad_inkling_image_rope(const RadArgs* a, RadStream s) {
    auto *x = r4d_opt(a, 0), *pos = r4d_opt(a, 1);
    int n = r4d_geti_or(a, "n", 0);
    if (n <= 0 || n % 64 || !matrix(x, 3 * n) || !ints(pos) || r4d_numel(pos) != 2 * x->shape[0])
        return RAD_E_SHAPE;
    hipLaunchKernelGGL(image_rope, dim3((n + 127) / 128, x->shape[0]), dim3(128), 0, (hipStream_t)s,
                       rows(x), (const int*)pos->data, n);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int r4d_rad_scaled_residual(const RadArgs* a, RadStream s) {
    auto *x = r4d_opt(a, 0), *d = r4d_opt(a, 1), *w = r4d_opt(a, 2);
    int n = r4d_geti_or(a, "n", 0);
    if (!matrix(x, n) || !matrix(d, n) || x->shape[0] != d->shape[0] || !w ||
        w->dtype != RAD_BF16 || r4d_numel(w) != n)
        return RAD_E_SHAPE;
    hipLaunchKernelGGL(scaled_residual, dim3((n + 127) / 128, x->shape[0]), dim3(128), 0,
                       (hipStream_t)s, rows(x), rows(d), (const B*)w->data, n);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

#include "r4d_inkling_dspark.cuh"

/* ------------------------------------------------------------------ gemm_int4 (block-scaled int4)
 * y = a . W^T with both operands as 4-bit integers on v_wmma_i32_16x16x32_iu4, which takes sixteen
 * nibbles of K a lane and twice the K of the 8-bit forms an instruction.
 *
 *   W   packed nibbles, [N, K / 2] bytes, value k of a row in bits 4 * (k & 1) of byte k / 2,
 *       two's complement -7..7, with one power-of-two exponent byte a 32 of K ([N, K / 32]).
 *   a   arrives bf16 and is packed once to the same layout in scratch, with an f32 scale a 32
 *       of K (the largest magnitude over 7).
 *
 * A lane holds sixteen K of one row of each operand, so it loads eight bytes of its activation
 * row and eight of its weight row a 32 of K, as stored: nothing is unpacked or widened before the
 * matrix op. The op's int32 sums of a 32-wide block are converted and folded with the two
 * scales, the only arithmetic outside int4. Rows in tiles of 16, columns in tiles of 64 (four
 * waves), K in steps of 256 with the next step's loads issued ahead. A long K (4608 and up) is
 * split over four workgroups a tile, which write f32 partial sums that a second launch adds:
 * otherwise a few waves each walk the whole of K and the card sits mostly idle. */
#if defined(__HIP__)
namespace {
__global__ void int4_quant_kernel(const B* x, long x_ld, uint8_t* q, float* qs, int K, int M) {
    const long per = K / 32, b = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= per * M) return;
    const long m = b / per, g = b % per;
    const B* xr = x + m * x_ld + g * 32;
    float v[32], mx = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) { v[i] = bf16_to_f32(xr[i]); mx = fmaxf(mx, fabsf(v[i])); }
    const float s = mx > 0 ? mx / 7.0f : 1.0f, inv = 1.0f / s;
    uint32_t w[4] = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int c = (int)fminf(fmaxf(rintf(v[i] * inv), -7.0f), 7.0f);
        w[i >> 3] |= (uint32_t)(c & 15) << (4 * (i & 7));
    }
    uint32_t* out = (uint32_t*)(q + m * (K / 2) + g * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = w[i];
    qs[m * per + g] = s;
}

using I4v2 = int __attribute__((ext_vector_type(2)));
using I4v8 = int __attribute__((ext_vector_type(8)));
constexpr int kInt4Blocks = 288;   // 32-wide blocks of K a block's LDS holds activation scales for
__global__ __launch_bounds__(128) void int4_gemm_kernel(
    const uint8_t* a4, const float* as, const uint8_t* w4, const int8_t* we, B* y, long y_ld,
    int M, int N, int K, int f32out, int parts, float* partial) {
    __shared__ __align__(16) float sa[16 * kInt4Blocks];
    const int kp = K / parts, kbeg = (int)blockIdx.z * kp, kend = kbeg + kp;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, half = lane >> 4, c = lane & 15;
    const int r0 = blockIdx.y * 16, n = blockIdx.x * 64 + wave * 16 + c, nb = K / 32;
    const long a_pitch = K / 2;
    for (int j = tid; j < 16 * nb; j += 128) {
        const int m = r0 + (j & 15);
        sa[j] = m < M ? as[(long)m * nb + (j >> 4)] : 0;
    }
    lds_barrier();
    const bool avalid = r0 + c < M, wvalid = n < N;
    const uint8_t* const ap = a4 + (long)(avalid ? r0 + c : 0) * a_pitch + half * 8;
    const uint8_t* const wp = w4 + (long)(wvalid ? n : 0) * a_pitch + half * 8;
    const int8_t* const ep = we + (long)(wvalid ? n : 0) * nb;
    const uint64_t amask = avalid ? ~0ull : 0ull, wmask = wvalid ? ~0ull : 0ull;
    struct Regs { uint64_t a[8], w[8], e; };
    auto load = [&](Regs& g, int k0) {
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            __builtin_memcpy(&g.a[st], ap + k0 / 2 + st * 16, 8);
            __builtin_memcpy(&g.w[st], wp + k0 / 2 + st * 16, 8);
        }
        __builtin_memcpy(&g.e, ep + k0 / 32, 8);
    };
    float total[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    Regs cur, next;
    load(cur, kbeg);
    for (int k0 = kbeg; k0 < kend; k0 += 256) {
        if (k0 + 256 < kend) load(next, k0 + 256);
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            const int blk = (k0 >> 5) + st;
            float sar[8];
            __builtin_memcpy(sar, __builtin_assume_aligned(&sa[blk * 16 + half * 8], 16), 16);
            __builtin_memcpy(sar + 4, __builtin_assume_aligned(&sa[blk * 16 + half * 8 + 4], 16), 16);
            const uint64_t av = cur.a[st] & amask, wv = cur.w[st] & wmask;
            const I4v2 af{ (int)(uint32_t)av, (int)(uint32_t)(av >> 32) };
            const I4v2 bf{ (int)(uint32_t)wv, (int)(uint32_t)(wv >> 32) };
            const I4v8 raw = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                true, af, true, bf, (I4v8)(0), false);
            const int e = (int)(int8_t)(cur.e >> (8 * st));
            const float scale = __uint_as_float((uint32_t)(e + 127) << 23);
#pragma unroll
            for (int row = 0; row < 8; ++row) total[row] += (float)raw[row] * sar[row] * scale;
        }
        cur = next;
    }
#pragma unroll
    for (int row = 0; row < 8; ++row) {
        const int m = r0 + half * 8 + row;
        if (m < M && wvalid) {
            if (parts > 1) partial[((long)blockIdx.z * M + m) * N + n] = total[row];
            else if (f32out) ((float*)y)[(long)m * y_ld + n] = total[row];
            else y[(long)m * y_ld + n] = f32_to_bf16(total[row]);
        }
    }
}
__global__ void int4_reduce_kernel(const float* partial, B* y, long y_ld, int M, int N, int parts,
                                   int f32out) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)M * N) return;
    float t = 0;
    for (int p = 0; p < parts; ++p) t += partial[(long)p * M * N + i];
    const long m = i / N, n = i % N;
    if (f32out) ((float*)y)[m * y_ld + n] = t;
    else y[m * y_ld + n] = f32_to_bf16(t);
}
inline int int4_parts(long long K) { return K >= 4608 && K % 1024 == 0 ? 4 : 1; }
inline long long int4_a_bytes(long long M, long long K) {
    return ((M * K / 2 + 63) & ~63ll) + ((M * (K / 32) * 4 + 63) & ~63ll);
}
} // namespace

extern "C" int64_t r4d_rad_gemm_int4_scratch(const RadArgs* a) {
    const int64_t M = r4d_geti_or(a, "M", 0), K = r4d_geti_or(a, "K", 0),
                  N = r4d_geti_or(a, "N", 0);
    return int4_a_bytes(M, K) + (int4_parts(K) > 1 ? int4_parts(K) * M * N * 4 : 0);
}
extern "C" int r4d_rad_gemm_int4(const RadArgs* a, RadStream s) {
    auto *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *we = r4d_opt(a, 2), *y = r4d_opt(a, 3);
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    if (!x || !w || !we || !y || N <= 0 || K <= 0 || K % 256 || K / 32 > kInt4Blocks)
        return R4D_NO(RAD_E_SHAPE);
    if (x->dtype != RAD_BF16 || (y->dtype != RAD_BF16 && y->dtype != RAD_F32))
        return R4D_NO(RAD_E_DTYPE);
    /* The packed weight is u8 and its exponents i8; an older container carries both as
     * bf16-typed planes of the same bytes. */
    const auto bytes = [](const RadTensor* t) {
        return r4d_numel(t) * (t->dtype == RAD_U8 || t->dtype == RAD_I8 ? 1 : 2);
    };
    if ((w->dtype != RAD_U8 && w->dtype != RAD_BF16) || (we->dtype != RAD_I8 && we->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (bytes(w) != N * K / 2 || bytes(we) != N * K / 32) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, K, &M), y_ld = r4d_rows_pitch(y, N, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);
    const long long a_bytes = (M * K / 2 + 63) & ~63ll;
    const int parts = int4_parts(K);
    const long long need = int4_a_bytes(M, K) + (parts > 1 ? parts * M * N * 4 : 0);
    if (!a->scratch || a->scratch_bytes < need) return R4D_NO(RAD_E_INVAL);
    float* partial = (float*)((uint8_t*)a->scratch + int4_a_bytes(M, K));
    uint8_t* a4 = (uint8_t*)a->scratch;
    float* as = (float*)(a4 + a_bytes);
    const long long blocks = M * (K / 32);
    hipLaunchKernelGGL(int4_quant_kernel, dim3((uint32_t)((blocks + 255) / 256)), dim3(256), 0,
                       (hipStream_t)s, (const B*)r4d_addr(x), (long)x_ld, a4, as, (int)K, (int)M);
    const int f32out = y->dtype == RAD_F32;
    hipLaunchKernelGGL(int4_gemm_kernel,
                       dim3((uint32_t)((N + 63) / 64), (uint32_t)((M + 15) / 16), (uint32_t)parts),
                       dim3(128), 0, (hipStream_t)s, (const uint8_t*)a4, (const float*)as,
                       (const uint8_t*)r4d_addr(w), (const int8_t*)r4d_addr(we), (B*)r4d_addr(y),
                       (long)y_ld, (int)M, (int)N, (int)K, f32out, parts, partial);
    if (parts > 1)
        hipLaunchKernelGGL(int4_reduce_kernel, dim3((uint32_t)((M * N + 255) / 256)), dim3(256), 0,
                           (hipStream_t)s, (const float*)partial, (B*)r4d_addr(y), (long)y_ld,
                           (int)M, (int)N, parts, f32out);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
#else
extern "C" int64_t r4d_rad_gemm_int4_scratch(const RadArgs*) { return 0; }
extern "C" int r4d_rad_gemm_int4(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
#endif
