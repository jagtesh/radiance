// r4d_inkling_front.cuh -- a decoder input site in one launch. Included by r4d_inkling.hip, inside
// its namespace, after mix().
//
// A site's input was a run of small launches: inkling_mix (the depth mixture), then on a second or
// third pass over the middle layers inkling_mix again (the cross-pass message), rmsnorm twice (the
// controller's unit pair), three gemm_bf16_nt_m64 (the rank-64 bottleneck, gain and forget),
// inkling_control, and last rmsnorm_quant_fp8: two launches a site, or nine. Each is a few
// microseconds of work behind a wait of the packet processor, and a queue takes about one launch
// every 3.6 us on an R9700, so three sites' inputs cost a feedback visit about 95 us against some
// 220 us in the experts.
//
// Here the op is one launch a site without the controller and four with it, and one op takes two
// sites (the key and value inputs of a visit) in the same launches. Every stage is the arithmetic
// of the kernel it replaces, in that kernel's order, and each value the run stored as bf16 is
// stored at the same point, so the bytes are the run's:
//
//   mix            mix<N> above: an entry's two sums over lanes of 128, its fold, the channel pass
//   rmsnorm        r4d_lanes_sumsq's partition and block_sum's order (r4d_model_bf16.hip)
//   gemm_bf16_nt   the m64 kernel's splits of K, each accumulated from zero by WMMA and added in
//                  split order (r4d_gemm_bf16_nt_m64.hip); the split is the launcher's (cfg_for)
//   control        control() above
//   rmsnorm_quant  rmsnorm_quant_fp8_kernel's two passes (r4d_fused_quant_fp8.hip)
//
//   front_mix      a block a (row, site): mix; then the norm and quantiser (no controller), or
//                  the message's mix and the unit pair
//   front_down     the bottleneck projection, a block a (column tile, site)
//   front_gate     gain, forget and control, a wave a column tile
//   front_norm     the norm and quantiser, a block a (row, site)
//
// A first version ran the whole run in one block a row, its fragments carrying that row sixteen
// times: one launch, and 20 us of it, because a row then pays for a whole tile of WMMA on the two
// SIMDs its block has. The projections stay tiles over all the rows.

struct FrontSite {
    const float *query, *mquery;
    Rows mixed, message, ctl;       // ctl: [unit(mixture) | unit(message) | bottleneck]
    const B *wdown, *wgain, *wforget;
    const void* gain;               // the input norm's
    B* y;
    uint8_t* q;
    float* s;
    long y_ld, q_ld, s_ld;
    int gain_f32;
};
struct Front {
    Bank bank;                      // state[0] the residual, then the saved blocks
    Rows prev_out, prev_block;
    FrontSite site[2];
    int width, rows, rank, skd, skg;
    float eps, wadd;
};

constexpr int front_threads = 1024, front_tiles = 8;
typedef __attribute__((address_space(1))) const unsigned long long* front_gu2;

// gemm_bf16_nt_m64's fragU: sixteen k of a row, the lane's half of them.
__device__ __forceinline__ v8bf front_frag(front_gu2 p) {
    union {
        unsigned long long w[2];
        v8bf f;
    } x;
    x.w[0] = p[0];
    x.w[1] = p[2];
    return x.f;
}
__device__ __forceinline__ front_gu2 front_at(const B* p) {
    return (front_gu2)(const unsigned long long*)p;
}
// The GEMM's store: the language's conversion.
__device__ __forceinline__ B front_bits(float v) {
    const __hip_bfloat16 h = (__hip_bfloat16)v;
    B bits;
    __builtin_memcpy(&bits, &h, 2);
    return bits;
}

// rmsnorm_quant_fp8 of a row: the sum of squares, then a wave a 128-column group.
__device__ __forceinline__ void front_norm_row(const Front& a, const FrontSite& f, int row) {
    __shared__ float wsum[32];
    const int tid = threadIdx.x, wave = tid >> 5, ln = tid & 31, width = a.width;
    const B* const mixed = f.mixed.p + row * f.mixed.ld;
    float ss = r4d_lanes_sumsq(mixed, (uint32_t)width, [](B h) { return bf16_to_f32(h); });
    ss = r4d_wave_sum(ss);
    if (!ln)
        wsum[wave] = ss;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 32; ++w)
        sum += wsum[w];
    const float rs = rsqrtf(sum / (float)width + a.eps);
    B* const yr = f.y ? f.y + row * f.y_ld : nullptr;
    uint8_t* const qr = f.q + row * f.q_ld;
    const int nkb = (width + 127) / 128;
    for (int kb = wave; kb < nkb; kb += front_threads / 32) {
        const int c0 = kb * 128 + ln * 4;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (c0 < width) {
            float g[4];
            B x[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                g[k] = f.gain_f32 ? ((const float*)f.gain)[c0 + k]
                                  : bf16_to_f32(((const B*)f.gain)[c0 + k]);
                x[k] = mixed[c0 + k];
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const B h = f32_to_bf16(bf16_to_f32(x[k]) * rs * (g[k] + a.wadd));
                if (yr)
                    yr[c0 + k] = h;
                v[k] = bf16_to_f32(h);
            }
        }
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<false>()) : 1.0f;
        if (ln == 0)
            f.s[row * f.s_ld + kb] = sc;
        const float inv_sc = 1.0f / sc;
        const uint32_t pk = q8_pack4<false>(v[0], v[1], v[2], v[3], inv_sc);
        if (c0 < width)
            *(uint32_t*)(qr + c0) = pk;
    }
}

template <int N, bool FB>
__device__ __forceinline__ void front_mix(Front a) {
    constexpr int U = 18, V = 3, E = N + (FB ? 2 : 0);
    static_assert(E <= front_threads / threads, "an entry is a lane group of 128");
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid % threads, j = tid / threads;
    const int wave = tid >> 5, ln = tid & 31, width = a.width;
    const FrontSite& f = a.site[blockIdx.y];
    __shared__ float tmp[front_threads / threads][threads], tmq[front_threads / threads][threads];
    __shared__ float inv[front_threads / threads], score[front_threads / threads], usum[32];

    // ---- mix: an entry's sum of squares and its dot with the query, a lane group an entry.
    float sq = 0, dot = 0;
    if (j < E) {
        const Rows st = j < N ? a.bank.state[j < N ? j : 0] : j == N ? a.prev_out : a.prev_block;
        const B* src = st.p + row * st.ld;
        const float* query = j < N ? f.query : f.mquery;
        for (int c0 = lane; c0 < width; c0 += U * threads) {
            B raw[U];
            float qv[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int c = c0 + u * threads < width ? c0 + u * threads : c0;
                raw[u] = src[c];
                qv[u] = query[c];
            }
#pragma unroll
            for (int u = 0; u < U; ++u)
                if (c0 + u * threads < width) {
                    float v = bf16_to_f32(raw[u]);
                    sq += v * v;
                    dot += v * qv[u];
                }
        }
    }
    tmp[j][lane] = sq;
    tmq[j][lane] = dot;
    __syncthreads();
    {
        const int l = lane & 31;
        float ssq = (tmp[j][l] + tmp[j][l + 64]) + (tmp[j][l + 32] + tmp[j][l + 96]);
        float sdot = (tmq[j][l] + tmq[j][l + 64]) + (tmq[j][l + 32] + tmq[j][l + 96]);
        for (int d = 16; d; d /= 2) {
            ssq += __shfl_xor(ssq, d, 32);
            sdot += __shfl_xor(sdot, d, 32);
        }
        float norm = rsqrtf(ssq / width + 1e-6f);
        float logit = sdot * norm * rsqrtf(float(width));
        if (!lane) {
            inv[j] = norm;
            score[j] = logit;
        }
    }
    __syncthreads();
    // ---- mix: the channel pass, for the mixture and (FB) the message.
    {
        float peak = score[0], total = 0, probs[N];
        for (int i = 1; i < N; ++i)
            peak = fmaxf(peak, score[i]);
        for (int i = 0; i < N; ++i) {
            probs[i] = expf(score[i] - peak);
            total += probs[i];
        }
        float mpeak = 0, mtotal = 0, mprobs[2] = {};
        if constexpr (FB) {
            mpeak = score[N];
            mpeak = fmaxf(mpeak, score[N + 1]);
            for (int i = 0; i < 2; ++i) {
                mprobs[i] = expf(score[N + i] - mpeak);
                mtotal += mprobs[i];
            }
        }
        B raw[V][N], mraw[V][2];
#pragma unroll
        for (int u = 0; u < V; ++u) {
            const int c = tid + u * front_threads < width ? tid + u * front_threads : tid;
#pragma unroll
            for (int i = 0; i < N; ++i)
                raw[u][i] = a.bank.state[i].p[row * a.bank.state[i].ld + c];
            if constexpr (FB) {
                mraw[u][0] = a.prev_out.p[row * a.prev_out.ld + c];
                mraw[u][1] = a.prev_block.p[row * a.prev_block.ld + c];
            }
        }
#pragma unroll
        for (int u = 0; u < V; ++u)
            if (tid + u * front_threads < width) {
                float v = 0;
                for (int i = 0; i < N; ++i)
                    v += bf16_to_f32(raw[u][i]) * inv[i] * probs[i];
                put(f.mixed, row, tid + u * front_threads, v / total);
                if constexpr (FB) {
                    float w = 0;
                    for (int i = 0; i < 2; ++i)
                        w += bf16_to_f32(mraw[u][i]) * inv[N + i] * mprobs[i];
                    put(f.message, row, tid + u * front_threads, w / mtotal);
                }
            }
    }
    __syncthreads();
    if constexpr (!FB) {
        front_norm_row(a, f, row);
    } else {
        // ---- rmsnorm twice: [unit(mixture) | unit(message)]. Threads 0..255 fold the mixture
        // and 256..511 the message, each as lanes 0..255 of its own norm.
        const B* const mixed = f.mixed.p + row * f.mixed.ld;
        const B* const message = f.message.p + row * f.message.ld;
        B* const pair = f.ctl.p + row * f.ctl.ld;
        const int grp = tid >> 8;
        float ss = 0.0f;
        if (grp < 2) {
            const B* r = grp ? message : mixed;
            uint32_t i = tid & 255;
            for (; i + 7 * 256 < (uint32_t)width; i += 8 * 256) {
                float v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    v[k] = bf16_to_f32(r[i + k * 256]);
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    ss += v[k] * v[k];
            }
            for (; i < (uint32_t)width; i += 256) {
                const float v = bf16_to_f32(r[i]);
                ss += v * v;
            }
        }
        ss = r4d_wave_sum(ss);
        if (!ln)
            usum[wave] = ss;
        __syncthreads();
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            s0 += usum[w];
#pragma unroll
        for (int w = 8; w < 16; ++w)
            s1 += usum[w];
        const float u0 = rsqrtf(s0 / (float)width + a.eps), u1 = rsqrtf(s1 / (float)width + a.eps);
        constexpr int P = 5;   // 2 * 2304 columns over 1024 threads
        B raw[P];
#pragma unroll
        for (int u = 0; u < P; ++u) {
            const int c = tid + u * front_threads < 2 * width ? tid + u * front_threads : tid;
            raw[u] = c < width ? mixed[c] : message[c - width];
        }
#pragma unroll
        for (int u = 0; u < P; ++u) {
            const int c = tid + u * front_threads;
            if (c < 2 * width)
                pair[c] = f32_to_bf16(bf16_to_f32(raw[u]) * (c < width ? u0 : u1));
        }
    }
}

// gemm_bf16_nt_m64 at one row tile, N = rank, K = 2 * width: a block a column tile, a wave a split
// of K; the splits are added in order through LDS.
__device__ __forceinline__ void front_down(Front a) {
    constexpr int KU = 8;
    __shared__ float red[16 * 256];
    const FrontSite& f = a.site[blockIdx.y];
    const int tid = threadIdx.x, ksplit = tid >> 5, lane = tid & 31, nt = blockIdx.x;
    const int K = 2 * a.width, N = a.rank, M = a.rows, Ks = K / a.skd, ksteps = Ks / 16;
    const int wr = nt * 16 + (lane & 15), ar = (lane & 15) < M - 1 ? (lane & 15) : M - 1;
    front_gu2 pw = front_at(f.wdown + (long)(wr < N - 1 ? wr : N - 1) * K + 4 * (lane >> 4) +
                            ksplit * Ks);
    front_gu2 pa = front_at(f.ctl.p + ar * f.ctl.ld + 4 * (lane >> 4) + ksplit * Ks);
    v8f acc = (v8f)(0.f);
    int s = 0;
    for (; s + KU <= ksteps; s += KU) {
#pragma unroll
        for (int u = 0; u < KU; u++)
            acc = mma(front_frag(pa + 4 * u), front_frag(pw + 4 * u), acc);
        pw += KU * 4;
        pa += KU * 4;
    }
    for (; s < ksteps; s++) {
        acc = mma(front_frag(pa), front_frag(pw), acc);
        pw += 4;
        pa += 4;
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; e++)
        red[ksplit * 256 + e * 32 + lane] = acc[e];
    __syncthreads();
    if (tid < 256) {
        float v = 0.f;
        for (int sp = 0; sp < a.skd; sp++)
            v += red[sp * 256 + tid];
        const int l = tid & 31, n = nt * 16 + (l & 15), m = 8 * (l >> 4) + (tid >> 5);
        if (n < N && m < M)
            f.ctl.p[m * f.ctl.ld + K + n] = front_bits(v);
    }
}

// gemm_bf16_nt_m64 twice (N = width, K = rank) and control: a wave a column tile over all the
// rows, each split accumulated from zero and the splits added in order.
__device__ __forceinline__ void front_gate(Front a) {
    const FrontSite& f = a.site[blockIdx.y];
    const int lane = threadIdx.x & 31, tile = blockIdx.x * front_tiles + (threadIdx.x >> 5);
    const int width = a.width, M = a.rows, R = a.rank, Ks = R / a.skg, ksteps = Ks / 16;
    if (tile * 16 >= width)
        return;
    const int c = tile * 16 + (lane & 15), ar = (lane & 15) < M - 1 ? (lane & 15) : M - 1;
    const B* const low = f.ctl.p + ar * f.ctl.ld + 2 * width + 4 * (lane >> 4);
    const long woff = (long)c * R + 4 * (lane >> 4);
    v8bf fa[4], fg[4], ff[4];   // rank 64 is four k steps
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        fa[st] = front_frag(front_at(low + 16 * st));
        fg[st] = front_frag(front_at(f.wgain + woff + 16 * st));
        ff[st] = front_frag(front_at(f.wforget + woff + 16 * st));
    }
    // Row 8 * (lane >> 4) + e of the tile is in element e.
    B xraw[8], mraw[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int m = 8 * (lane >> 4) + e < M ? 8 * (lane >> 4) + e : M - 1;
        xraw[e] = f.mixed.p[m * f.mixed.ld + c];
        mraw[e] = f.message.p[m * f.message.ld + c];
    }
    v8f gv = (v8f)(0.f), fv = (v8f)(0.f);
    for (int sp = 0; sp < a.skg; ++sp) {
        v8f ag = (v8f)(0.f), af = (v8f)(0.f);
        for (int st = 0; st < ksteps; ++st) {
            ag = mma(fa[sp * ksteps + st], fg[sp * ksteps + st], ag);
            af = mma(fa[sp * ksteps + st], ff[sp * ksteps + st], af);
        }
        gv += ag;
        fv += af;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int m = 8 * (lane >> 4) + e;
        if (m < M) {
            const float gain = bf16_to_f32(front_bits(gv[e])), forget = bf16_to_f32(front_bits(fv[e]));
            f.mixed.p[m * f.mixed.ld + c] = f32_to_bf16(
                (1 - tanhf(forget)) * bf16_to_f32(xraw[e]) + tanhf(gain) * bf16_to_f32(mraw[e]));
        }
    }
}

__device__ __forceinline__ void front_norm(Front a) {
    front_norm_row(a, a.site[blockIdx.y], blockIdx.x);
}
