// Manual semantic reconstruction of MC 1.38 selector_walk PTX, NOT original source.
// Derived from MegaCapybara, Copyright (c) 2026 Perkel's Software Corner.
// MIT: ../recovered-v1.38/LICENSE.MegaCapybara.txt
#include "selector_pairs.hip"
#include <cstddef>

struct alignas(8) WalkSettings {
    float temperature, top_p;
    std::uint64_t key;
    std::uint32_t bypass, unobserved;
};
static_assert(sizeof(WalkSettings) == 24);
static_assert(offsetof(WalkSettings,key) == 8);
static_assert(offsetof(WalkSettings,bypass) == 16);

static __device__ float walk_uniform(std::uint64_t key, int round) {
    std::uint64_t v = (key ^ (std::uint64_t(round)*std::uint64_t(-3335678366873096957LL)))
                       + std::uint64_t(-7046029254386353131LL);
    v = (v ^ (v >> 30))*std::uint64_t(-4658895280553007687LL);
    v = (v ^ (v >> 27))*std::uint64_t(-7723592293110705685LL);
    return float(v >> 40)*0x1p-24f;
}

__global__ __launch_bounds__(256) void walk(
    const float* base, const int* ids, const float* features,
    const std::uint16_t* predecessor, const std::uint16_t* candidate,
    const int* mapping, const int* anchors, const WalkSettings* settings,
    int* path, float* q, int* mapped, float* unit_temperature_mass) {
    const int seq = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const auto cfg = settings[seq];
    if (cfg.bypass) {
        if (tid < 112) mapped[seq*112+tid] = mapping[ids[seq*112+tid]];
        return;
    }
    __shared__ float products[256], scores[16];
    __shared__ int prev;
    if (tid == 0) prev = anchors[seq];
    __syncthreads();
    for (int pos = 0; pos < 7; ++pos) {
        products[tid] = features[seq*2048+(pos+1)*256+tid]*expand(predecessor[prev*256+tid]);
        __syncthreads();
        for (int k = wave; k < 16; k += 8) {
            const int token = ids[seq*112+pos*16+k];
            float v = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                v = __fmaf_rn(products[lane+32*j],expand(candidate[token*256+lane+32*j]),v);
            #pragma unroll
            for (int mask = 16; mask; mask >>= 1) v += __shfl_xor(v,mask,32);
            if (lane == 0) scores[k] = v+base[seq*112+pos*16+k];
        }
        __syncthreads();
        if (tid < 16) mapped[seq*112+pos*16+tid] = mapping[ids[seq*112+pos*16+tid]];
        if (tid == 0) {
            int best = 0;
            for (int k = 1; k < 16; ++k) if (scores[k] > scores[best]) best = k;
            if (!(cfg.temperature > 0)) {
                for (int k = 0; k < 16; ++k) q[seq*112+pos*16+k] = float(k == best);
            } else {
                float w[16], total = 0;
                for (int k = 0; k < 16; ++k) {
                    const float delta = __fdiv_rn(scores[k]-scores[best],cfg.temperature);
                    // Match PTX's explicit exp2(log2(e)*delta), allowing approximation ULPs.
                    w[k] = __builtin_amdgcn_exp2f(delta*__uint_as_float(0x3fb8aa3b));
                    total += w[k];
                }
                if (cfg.top_p < 1) {
                    bool used[16] = {};
                    const float threshold = total*cfg.top_p;
                    total = 0;
                    while (total < threshold) {
                        int next = -1;
                        for (int k = 0; k < 16; ++k)
                            if (!used[k] && (next < 0 || w[k] > w[next])) next = k;
                        if (next < 0) break;
                        used[next] = true;
                        total += w[next];
                    }
                    for (int k = 0; k < 16; ++k) if (!used[k]) w[k] = 0;
                }
                const float cut = total*walk_uniform(cfg.key,pos+1);
                float sum = 0;
                best = 15;
                bool found = false;
                for (int k = 0; k < 16; ++k) {
                    sum += w[k];
                    if (!found && cut < sum) { best = k; found = true; }
                    q[seq*112+pos*16+k] = w[k]/total;
                }
            }
            if (unit_temperature_mass) {
                float total = 0;
                for (int k = 0; k < 16; ++k)
                    total += __builtin_amdgcn_exp2f((scores[k]-scores[best])*__uint_as_float(0x3fb8aa3b));
                unit_temperature_mass[seq*7+pos] = 1.0f/total;
            }
            prev = mapping[ids[seq*112+pos*16+best]];
            path[seq*8+pos] = prev;
        }
        __syncthreads();
    }
}

extern "C" int mc_walk_launch(const std::uint64_t* p, unsigned sequences, void* stream) {
    hipLaunchKernelGGL(walk,dim3(sequences),dim3(256),0,reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const float*>(p[0]),reinterpret_cast<const int*>(p[1]),
        reinterpret_cast<const float*>(p[2]),reinterpret_cast<const std::uint16_t*>(p[3]),
        reinterpret_cast<const std::uint16_t*>(p[4]),reinterpret_cast<const int*>(p[5]),
        reinterpret_cast<const int*>(p[6]),reinterpret_cast<const WalkSettings*>(p[7]),
        reinterpret_cast<int*>(p[8]),reinterpret_cast<float*>(p[9]),
        reinterpret_cast<int*>(p[10]),reinterpret_cast<float*>(p[11]));
    return static_cast<int>(hipGetLastError());
}
