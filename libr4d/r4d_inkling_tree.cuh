// Best-first DSpark tree over seven mask rows. A child inherits only its parent's RNN state.
#pragma once
namespace inkling_tree {
constexpr int Depth = 7, Nodes = 15, Width = 4, Groups = 256, Short = 2;
constexpr int E = 2304, R = 256, V = 200058;
// Scores are softcapped into [-Cap, Cap], so exp(score - Cap) neither overflows nor, for any
// token that matters, underflows: the softmax needs no running maximum.
constexpr float Cap = 30.f;
using B = uint16_t;
struct Candidate { float score; int token; };
using List = Candidate[Width];
struct Work {
    float raw[3 * R];
    B state[Nodes + 1][R], latent[R];
    List partial[Groups];
    float mass[Groups];   // each group's sum of exp(score - Cap), temperature 1
    Candidate frontier[Nodes][Width];
    int token[Nodes + 1], parent[Nodes + 1], depth[Nodes + 1];
    // logp ranks the expansions (top four, tree temperature). q is the drafter's own path
    // log-probability over the whole vocabulary at temperature 1, read only by the floor.
    float logp[Nodes + 1], q[Nodes + 1], frontier_q[Nodes][Width];
    // The shortlist (tree_short): for every depth, the best `Short` tokens of each of the
    // Groups * 8 token classes by base score plus bias, the part of a score no parent changes.
    int shortlist[Depth][Groups][8][Short];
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
// complete folded vocabulary matrix is resident in this pass. With `mass`, also
// each group's softmax denominator over the same scores (the floor's normaliser).
__global__ void score(Work* w, const B* fold, const B* bias, const float* base, int node,
                      bool mass) {
    const int depth = node ? w->depth[node] : 0;
    if (depth == Depth) return;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    __shared__ List wave_best[8];
    __shared__ float wave_mass[8];
    uint4 x = reinterpret_cast<const uint4*>(w->latent)[lane];
    List best;
    for (auto& c : best) c = empty();
    float total = 0;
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
            const float capped = rounded(Cap * tanhf(s / Cap));
            insert(best, {capped, t});
            if (mass) total += expf(capped - Cap);
        }
    }
    if (!lane) for (int i = 0; i < Width; ++i) wave_best[wave][i] = best[i];
    if (!lane) wave_mass[wave] = total;
    __syncthreads();
    if (!threadIdx.x) {
        for (int j = 1; j < 8; ++j)
            for (auto c : wave_best[j]) insert(best, c);
        for (int i = 0; i < Width; ++i) w->partial[blockIdx.x][i] = best[i];
        if (mass) {
            for (int j = 1; j < 8; ++j) total += wave_mass[j];
            w->mass[blockIdx.x] = total;
        }
    }
}

// The shortlist of one depth and group: wave w owns tokens t = group * 8 + w (mod Groups * 8),
// the class the full scan gives it, and keeps its best Short by base + bias. A lane holds every
// 32nd token of the class; the best is taken across the wave Short times.
__global__ void shortlist(Work* w, const B* bias, const float* base) {
    const int depth = blockIdx.y, lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    Candidate own[Short];
    for (auto& c : own) c = empty();
    int i = 0;
    for (int t = blockIdx.x * 8 + wave + lane * Groups * 8; t < V; t += 32 * Groups * 8, ++i) {
        Candidate c{rounded(base[depth * V + t]) + bf16_to_f32(bias[t]), t};
        #pragma unroll
        for (int k = 0; k < Short; ++k)
            if (better(c, own[k])) { Candidate swap = own[k]; own[k] = c; c = swap; }
    }
    int taken = 0;
    for (int k = 0; k < Short; ++k) {
        Candidate c = taken < Short ? own[taken] : empty();
        for (int d = 16; d; d >>= 1) {
            Candidate other{__shfl_xor(c.score, d, 32), __shfl_xor(c.token, d, 32)};
            if (better(other, c)) c = other;
        }
        if (taken < Short && c.token == own[taken].token) ++taken;
        if (!lane) w->shortlist[depth][blockIdx.x][wave][k] = c.score > -INFINITY ? c.token : -1;
    }
}
// score() over the shortlist of the node's depth: the same sums, ties and softcap for the tokens
// it reads, Short a class instead of the class's hundred. The softmax mass is the shortlist's.
__global__ void score_short(Work* w, const B* fold, const B* bias, const float* base, int node,
                            bool mass) {
    const int depth = node ? w->depth[node] : 0;
    if (depth == Depth) return;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    __shared__ List wave_best[8];
    __shared__ float wave_mass[8];
    uint4 x = reinterpret_cast<const uint4*>(w->latent)[lane];
    List best;
    for (auto& c : best) c = empty();
    float total = 0;
    #pragma unroll
    for (int k = 0; k < Short; ++k) {
        const int t = w->shortlist[depth][blockIdx.x][wave][k];
        if (t < 0) continue;
        uint4 row = reinterpret_cast<const uint4*>(fold + t * R)[lane];
        float dot = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            dot += bf16_to_f32(reinterpret_cast<const B*>(&row)[j]) *
                   bf16_to_f32(reinterpret_cast<const B*>(&x)[j]);
        for (int d = 16; d; d >>= 1) dot += __shfl_xor(dot, d, 32);
        if (!lane) {
            float s = rounded(rounded(base[depth * V + t]) + rounded(dot + bf16_to_f32(bias[t])));
            const float capped = rounded(Cap * tanhf(s / Cap));
            insert(best, {capped, t});
            if (mass) total += expf(capped - Cap);
        }
    }
    if (!lane) for (int i = 0; i < Width; ++i) wave_best[wave][i] = best[i];
    if (!lane) wave_mass[wave] = total;
    __syncthreads();
    if (!threadIdx.x) {
        for (int j = 1; j < 8; ++j)
            for (auto c : wave_best[j]) insert(best, c);
        for (int i = 0; i < Width; ++i) w->partial[blockIdx.x][i] = best[i];
        if (mass) {
            for (int j = 1; j < 8; ++j) total += wave_mass[j];
            w->mass[blockIdx.x] = total;
        }
    }
}

// `least` (a log-probability; -inf is off) is the floor: past the first node, the tree grows
// best-first among the candidates whose q reaches it, up to the node budget, and stops where
// none does. A child's q is never above its parent's, so a candidate under the floor has no
// descendant over it and is dropped with its whole subtree. Parent -1 ends the proposal.
__global__ void choose(Work* w, int node, float inverse_temperature, int* tokens, int* parents,
                       float least) {
    const bool floored = least > -INFINITY;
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
            if (floored) {
                float total = 0;
                for (float m : w->mass) total += m;
                const float lse = Cap + logf(total);
                for (int i = 0; i < Width; ++i)
                    w->frontier_q[node][i] = (node ? w->q[node] : 0.f) + children[i].score - lse;
            }
        }
    } else if (!tid) {
        for (auto& c : w->frontier[node]) c = empty();
    }
    // Earlier insertion wins equal path scores. The parent row is already in the tree. Under a
    // floor, only a candidate whose q reaches it may be taken (the first node always may).
    if (!tid) {
        float high = -INFINITY;
        int parent = 0, child = 0;
        for (int p = 0; p <= node; ++p)
            for (int j = 0; j < Width; ++j)
                if (w->frontier[p][j].score > high &&
                    (!floored || !node || w->frontier_q[p][j] >= least)) {
                    high = w->frontier[p][j].score;
                    parent = p;
                    child = j;
                }
        if (floored && high == -INFINITY) {
            // Nothing left reaches the floor: the proposal ends here. Marked at the last depth,
            // the node is never expanded, so the passes after it read no vocabulary.
            w->parent[node+1] = 0;
            w->depth[node+1] = Depth;
            tokens[node] = w->token[node+1] = 0;
            parents[node] = -1;
            w->logp[node+1] = w->q[node+1] = -INFINITY;
            return;
        }
        auto& c = w->frontier[parent][child];
        w->parent[node+1] = parent;
        w->depth[node+1] = 1 + (parent ? w->depth[parent] : 0);
        tokens[node] = w->token[node+1] = c.token;
        parents[node] = parent;
        w->logp[node+1] = high;
        if (floored) w->q[node+1] = w->frontier_q[parent][child];
        c = empty();
    }
}

} // namespace inkling_tree
