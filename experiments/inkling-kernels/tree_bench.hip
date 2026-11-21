// Benchmark-only RDNA4 DSpark proposer. The target verifier is outside this benchmark.
#include "r4d_common.h"
#include "rad_plugin.h"

extern "C" int r4d_rad_inkling_markov(const RadArgs*, RadStream);
extern "C" int64_t r4d_rad_inkling_markov_scratch(const RadArgs*);
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int Depth = 7, Nodes = 15, Width = 4, Groups = 256;
constexpr int E = 2304, R = 256, V = 200058;
using B = uint16_t;
struct Candidate { float score; int token; };
using List = Candidate[Width];
struct Work {
    float raw[3 * R];
    B state[Nodes + 1][R], latent[R];
    List partial[Groups];
    Candidate frontier[Nodes][Width];
    int token[Nodes + 1], parent[Nodes + 1], depth[Nodes + 1];
    float logp[Nodes + 1];
};

__device__ float rounded(float x) { return bf16_to_f32(f32_to_bf16(x)); }
__device__ Candidate empty() { return {-INFINITY, INT_MAX}; }
__device__ bool better(Candidate a, Candidate b) {
    return a.score > b.score || (a.score == b.score && a.token < b.token);
}
__device__ void insert(List& list, Candidate item) {
    if (!better(item, list[Width - 1])) return;
    #pragma unroll
    for (int i = 0; i < Width; ++i) {
        if (better(item, list[i])) {
            Candidate swap = list[i];
            list[i] = item;
            item = swap;
        }
    }
}

__global__ void project(Work* w, const B* hidden, const B* context, const B* embed,
                        const B* proj, const B* bias, int node, int anchor) {
    const int depth = node ? w->depth[node] : 0;
    if (depth == Depth) return;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    const int prev = node ? w->token[node] : anchor;
    const B* weight = proj + row * (2 * R + 2 * E);
    float history = 0, fixed = 0;
    for (int i = lane; i < R; i += 32) {
        if (node)
            history += bf16_to_f32(w->state[w->parent[node]][i]) * bf16_to_f32(weight[i]);
        history += bf16_to_f32(embed[prev * R + i]) * bf16_to_f32(weight[R + i]);
    }
    weight += 2 * R;
    for (int i = lane; i < E; i += 32) {
        fixed += bf16_to_f32(hidden[depth * E + i]) * bf16_to_f32(weight[i]);
        fixed += bf16_to_f32(context[i]) * bf16_to_f32(weight[E + i]);
    }
    for (int d = 16; d; d >>= 1) {
        history += __shfl_xor(history, d, 32);
        fixed += __shfl_xor(fixed, d, 32);
    }
    if (!lane) w->raw[row] = rounded(bf16_to_f32(bias[row]) + fixed + history);
}
__global__ void gate(Work* w, int node) {
    if (node && w->depth[node] == Depth) return;
    const int i = threadIdx.x;
    float g = rounded(1.f / (1.f + expf(-w->raw[i])));
    float update = rounded(rounded(1.f - g) * rounded(tanhf(w->raw[R + i])));
    float keep = node ? rounded(g * bf16_to_f32(w->state[w->parent[node]][i])) : 0;
    w->state[node][i] = f32_to_bf16(keep + update);
    w->latent[i] = f32_to_bf16(tanhf(w->raw[2 * R + i]));
}

// Same accumulation and BF16 ties as the chain. Keep four candidates while the
// complete folded vocabulary matrix is resident in this pass.
__global__ void score(Work* w, const B* fold, const B* bias, const float* base, int node) {
    const int depth = node ? w->depth[node] : 0;
    if (depth == Depth) return;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    __shared__ List wave_best[8];
    uint4 x = reinterpret_cast<const uint4*>(w->latent)[lane];
    List best;
    for (auto& c : best) c = empty();
    for (int t = blockIdx.x * 8 + wave; t < V; t += Groups * 8) {
        uint4 row = reinterpret_cast<const uint4*>(fold + t * R)[lane];
        float dot = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            dot += bf16_to_f32(reinterpret_cast<const B*>(&row)[j]) *
                   bf16_to_f32(reinterpret_cast<const B*>(&x)[j]);
        for (int d = 16; d; d >>= 1) dot += __shfl_xor(dot, d, 32);
        if (!lane) {
            float s = rounded(rounded(base[depth * V + t]) + rounded(dot + bf16_to_f32(bias[t])));
            insert(best, {rounded(30.f * tanhf(s / 30.f)), t});
        }
    }
    if (!lane) for (int i = 0; i < Width; ++i) wave_best[wave][i] = best[i];
    __syncthreads();
    if (!threadIdx.x) {
        for (int j = 1; j < 8; ++j)
            for (auto c : wave_best[j]) insert(best, c);
        for (int i = 0; i < Width; ++i) w->partial[blockIdx.x][i] = best[i];
    }
}

__global__ void choose(Work* w, int node, float inverse_temperature) {
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    __shared__ List wave_best[8], children;
    if (!node || w->depth[node] < Depth) {
        int index = 0;
        for (int i = 0; i < Width; ++i) {
            Candidate c = w->partial[tid][index];
            for (int d = 16; d; d >>= 1) {
                Candidate other{__shfl_xor(c.score, d, 32), __shfl_xor(c.token, d, 32)};
                if (better(other, c)) c = other;
            }
            if (c.token == w->partial[tid][index].token) ++index;
            if (!lane) wave_best[wave][i] = c;
        }
        __syncthreads();
        if (!tid) {
            for (auto& c : children) c = empty();
            for (auto& list : wave_best)
                for (auto c : list) insert(children, c);
            float sum = 0;
            for (auto c : children) sum += expf((c.score - children[0].score) * inverse_temperature);
            float normalizer = logf(sum);
            for (int i = 0; i < Width; ++i)
                w->frontier[node][i] = {
                    (node ? w->logp[node] : 0.f) + (children[i].score - children[0].score) * inverse_temperature - normalizer,
                    children[i].token};
        }
    } else if (!tid) {
        for (auto& c : w->frontier[node]) c = empty();
    }
    // Earlier insertion wins equal path scores. The parent row is already in the tree.
    if (!tid) {
        float high = -INFINITY;
        int parent = 0, child = 0;
        for (int p = 0; p <= node; ++p)
            for (int j = 0; j < Width; ++j)
                if (w->frontier[p][j].score > high) {
                    high = w->frontier[p][j].score;
                    parent = p;
                    child = j;
                }
        auto& c = w->frontier[parent][child];
        w->parent[node+1] = parent;
        w->depth[node+1] = 1 + (parent ? w->depth[parent] : 0);
        w->token[node+1] = c.token;
        w->logp[node+1] = high;
        c = empty();
    }
}

void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
template<typename T> class Buffer {
  public:
    T* ptr;
    size_t count;
    explicit Buffer(size_t n) : count(n) { check(hipMalloc(&ptr, n * sizeof(T))); }
    ~Buffer() { (void)hipFree(ptr); }
    void read(const std::string& path, int64_t offset = 0) {
        std::ifstream in(path, std::ios::binary);
        std::vector<T> host(count);
        if (!in.seekg(offset).read(reinterpret_cast<char*>(host.data()), count * sizeof(T)))
            throw std::runtime_error("short input: " + path);
        check(hipMemcpy(ptr, host.data(), count * sizeof(T), hipMemcpyHostToDevice));
    }
};

RadTensor tensor(void* ptr, uint32_t dtype, std::initializer_list<int> shape) {
    RadTensor t{};
    t.data = ptr;
    t.dtype = dtype;
    t.rank = shape.size();
    int stride = 1;
    for (int i = t.rank-1; i >= 0; --i) {
        t.shape[i] = shape.begin()[i];
        t.stride[i] = stride;
        stride *= t.shape[i];
    }
    return t;
}
} // namespace

// Manifest on stdin: archive, five plane offsets, then one row per recorded query:
// request, path prefix of dump files (through "-query-"), step, anchor position, anchor ID.
// TSV on stdout: request, step, microseconds (chain, 7/11/15 nodes), then 15 (parent,token) pairs.
int main(int argc, char** argv) try {
    if (argc > 2) throw std::runtime_error("usage: tree-bench [proposal-temperature]");
    float temperature = argc == 2 ? std::stof(argv[1]) : 1.f;
    if (!(temperature > 0) || !std::isfinite(temperature))
        throw std::runtime_error("proposal temperature must be positive and finite");
    std::string archive;
    int64_t wo[5];
    if (!(std::cin >> archive >> wo[0] >> wo[1] >> wo[2] >> wo[3] >> wo[4])) return 1;
    Buffer<B> embed(V*R), proj(3*R*(2*E+2*R)), bias(3*R), fold(V*R), fb(V);
    embed.read(archive, wo[0]); proj.read(archive, wo[1]); bias.read(archive, wo[2]);
    fold.read(archive, wo[3]); fb.read(archive, wo[4]);
    Buffer<B> hidden(Depth*E), context(16*E);
    Buffer<float> base(Depth*V);
    Buffer<Work> work(1);
    Buffer<int> position(1), anchor_id(1), output(Depth);
    RadTensor tensors[] = {
        tensor(hidden.ptr, RAD_BF16, {Depth,E}), tensor(context.ptr, RAD_BF16, {16,E}),
        tensor(base.ptr, RAD_F32, {Depth,V}), tensor(position.ptr, RAD_I32, {1}),
        tensor(anchor_id.ptr, RAD_I32, {1}), tensor(embed.ptr, RAD_BF16, {V,R}),
        tensor(proj.ptr, RAD_BF16, {3*R,2*(E+R)}), tensor(bias.ptr, RAD_BF16, {3*R}),
        tensor(fold.ptr, RAD_BF16, {V,R}), tensor(fb.ptr, RAD_BF16, {V}),
        tensor(output.ptr, RAD_I32, {1,Depth})};
    RadParam params[] = {RAD_INT("n", E), RAD_INT("vocab", V), RAD_F64("cap", 30)};
    RadArgs args{};
    args.t = tensors;
    args.n_t = std::size(tensors);
    args.p = params;
    args.n_p = std::size(params);
    args.scratch_bytes = r4d_rad_inkling_markov_scratch(&args);
    Buffer<uint8_t> scratch(args.scratch_bytes);
    args.scratch = scratch.ptr;
    hipEvent_t start, stop;
    check(hipEventCreate(&start)); check(hipEventCreate(&stop));
    std::string request, prefix;
    int step, pos, anchor;
    while (std::cin >> request >> prefix >> step >> pos >> anchor) {
        if (anchor < 0 || anchor >= V) throw std::runtime_error("invalid anchor");
        hidden.read(prefix+"output_hidden.bin");
        context.read(prefix+"dspark.conditioning.bin");
        check(hipMemcpy(position.ptr,&pos,sizeof(pos),hipMemcpyHostToDevice));
        check(hipMemcpy(anchor_id.ptr,&anchor,sizeof(anchor),hipMemcpyHostToDevice));
        base.read(prefix+"dspark.base_logits.bin");
        // Alternate the order across anchors. Each mode gets one warm-up and three samples.
        const int budgets[] = {0, 7, 11, Nodes};
        float times[4][3]{};
        int tree_tokens[Nodes], tree_parents[Nodes];
        for (int i = -1; i < 3; ++i) {
            for (int trial = 0; trial < 4; ++trial) {
                int mode = (step + i + 1 + trial) % 4;
                check(hipEventRecord(start));
                if (!budgets[mode]) {
                    if (r4d_rad_inkling_markov(&args, nullptr) != RAD_OK)
                        throw std::runtime_error("production chain failed");
                } else {
                    for (int n = 0; n < budgets[mode]; ++n) {
                        project<<<96,256>>>(work.ptr, hidden.ptr, context.ptr + ((pos-1) & 15)*E,
                                            embed.ptr, proj.ptr, bias.ptr, n, anchor);
                        gate<<<1,R>>>(work.ptr,n);
                        score<<<Groups,256>>>(work.ptr,fold.ptr,fb.ptr,base.ptr,n);
                        choose<<<1,Groups>>>(work.ptr, n, 1.f/temperature);
                    }
                }
                check(hipGetLastError());
                check(hipEventRecord(stop));
                check(hipEventSynchronize(stop));
                if (i >= 0) check(hipEventElapsedTime(&times[mode][i], start, stop));
                if (budgets[mode] == Nodes && i == 2) {
                    check(hipMemcpy(tree_tokens, work.ptr->token+1, sizeof(tree_tokens), hipMemcpyDeviceToHost));
                    check(hipMemcpy(tree_parents, work.ptr->parent+1, sizeof(tree_parents), hipMemcpyDeviceToHost));
                }
            }
        }
        for (auto& samples : times) std::sort(samples, samples+3);
        int ids[Depth], expected[Depth];
        std::ifstream captured(prefix+"dspark.tokens.bin", std::ios::binary);
        if (!captured.read(reinterpret_cast<char*>(expected),sizeof(expected)))
            throw std::runtime_error("missing GPU proposals");
        check(hipMemcpy(ids,output.ptr,sizeof(ids),hipMemcpyDeviceToHost));
        if (!std::equal(ids, ids+Depth, expected)) throw std::runtime_error("chain mismatch");
        std::cout << request << '\t' << step;
        for (auto& samples : times) std::cout << '\t' << samples[1] * 1000;
        for (int n = 0; n < Nodes; ++n)
            std::cout << '\t' << tree_parents[n] << '\t' << tree_tokens[n];
        std::cout << '\n';
    }
    check(hipEventDestroy(start)); check(hipEventDestroy(stop));
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
