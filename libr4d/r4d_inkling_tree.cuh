// Best-first DSpark tree over seven mask rows. A child inherits only its parent's RNN state.
#pragma once
namespace inkling_tree {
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
__device__ Candidate empty() { return {-INFINITY, 0x7fffffff}; }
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
                        const B* proj, const B* bias, int node, const int* anchor, const int* pos, int ring) {
    const int depth = node ? w->depth[node] : 0;
    if (depth == Depth) return;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    const int id = node ? w->token[node] : *anchor;
    const int prev = (unsigned)id < V ? id : 0;
    context += ((*pos - 1) & (ring - 1)) * E;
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

__global__ void choose(Work* w, int node, float inverse_temperature, int* tokens, int* parents) {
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
        tokens[node] = w->token[node+1] = c.token;
        parents[node] = parent;
        w->logp[node+1] = high;
        c = empty();
    }
}

} // namespace inkling_tree
