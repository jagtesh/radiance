// Native Inkling rows against scalar references. Splitting a prefill at each
// position must preserve the four-tap histories, including dynamic KV taps.
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using B = uint16_t;
RadTensor tensor(void* data, uint32_t type, std::initializer_list<int> shape) {
    RadTensor t{};
    t.data = data;
    t.dtype = type;
    t.rank = shape.size();
    int stride = 1;
    for (int i = int(t.rank) - 1; i >= 0; --i) {
        t.shape[i] = shape.begin()[i];
        t.stride[i] = stride;
        stride *= t.shape[i];
    }
    return t;
}
RadParam integer(const char* name, int value) {
    RadParam p{};
    p.key = name;
    p.kind = RAD_P_INT;
    p.ival = value;
    return p;
}
int dispatch(decltype(&r4d_rad_inkling_conv) fn, std::vector<RadTensor> tensors,
             std::vector<RadParam> params) {
    RadArgs a{};
    a.t = tensors.data();
    a.n_t = tensors.size();
    a.p = params.data();
    a.n_p = params.size();
    return fn(&a, nullptr);
}
float f(B x) { return rad_bf16_to_f32(x); }
B b(float x) { return rad_f32_to_bf16(x); }

bool conv(bool dynamic) {
    constexpr int rows = 19, width = 8, dim = 4, taps = 4;
    B x[rows][width], weights[taps * width], dyn[rows][taps * width / dim], result[rows][width];
    for (int c = 0; c < width; ++c) {
        for (int lag = 0; lag < taps; ++lag)
            weights[dynamic ? lag * width + c : c * taps + 3 - lag] = b((1 + c - lag) * .125f);
        for (int t = 0; t < rows; ++t)
            x[t][c] = b((t - 2 * c + 1) * .25f);
    }
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < taps * width / dim; ++j)
            dyn[t][j] = b((j - t) * .25f);
    for (int split = 1; split < rows; ++split) {
        B state[width][3]{};
        for (int pass = 0; pass < 2; ++pass) {
            int start = pass ? split : 0, len = pass ? rows - split : split;
            int cu[] = {0, len}, slot = 0;
            if (dispatch(r4d_rad_inkling_conv,
                         {tensor(x[start], RAD_BF16, {len, width}),
                          tensor(weights, RAD_BF16, {width, 4}),
                          dynamic ? tensor(dyn[start], RAD_BF16, {len, taps * width / dim})
                                  : RadTensor{},
                          tensor(state, RAD_BF16, {1, width, 3}), tensor(cu, RAD_I32, {2}),
                          tensor(&slot, RAD_I32, {1, 1}), tensor(&start, RAD_I32, {1}),
                          tensor(result[start], RAD_BF16, {len, width})},
                         {integer("n", width), integer("dim", dim)}) != RAD_OK)
                return false;
        }
        for (int t = 0; t < rows; ++t)
            for (int c = 0; c < width; ++c) {
                float sum = f(x[t][c]);
                for (int lag = 0; lag < taps && lag <= t; ++lag) {
                    float w = f(weights[dynamic ? lag * width + c : c * taps + 3 - lag]);
                    if (dynamic)
                        w += f(dyn[t][(c / dim) * taps + lag]);
                    sum += w * f(x[t - lag][c]);
                }
                if (result[t][c] != b(sum * (dynamic ? 1.f / 3 : 1.f / std::sqrt(5.f))))
                    return false;
            }
    }
    return true;
}

// Every possible accepted prefix must produce the same next convolution as
// replaying just that prefix, including when another partial verify follows.
template <int block> bool verify_conv() {
    constexpr int width = 8, depth = block + 2;
    B state[width][depth]{}, x[block][width], w[width][4], y[block][width];
    int slot = 0, past = 0, accepted = 1;
    for (int c = 0; c < width; ++c)
        for (int j = 0; j < 4; ++j)
            w[c][j] = b((j + 1) * .125f);
    for (int keep : {1, block, 4, 2, block - 1, 3, 5, 6, 1}) {
        int cu[] = {0, block};
        for (int t = 0; t < block; ++t)
            for (int c = 0; c < width; ++c)
                x[t][c] = b(past + t + c);
        if (dispatch(r4d_rad_inkling_conv,
                     {tensor(x, RAD_BF16, {block, width}),
                      tensor(w, RAD_BF16, {width, 4}),
                      {},
                      tensor(state, RAD_BF16, {1, width, depth}),
                      tensor(cu, RAD_I32, {2}),
                      tensor(&slot, RAD_I32, {1, 1}),
                      tensor(&past, RAD_I32, {1}),
                      tensor(y, RAD_BF16, {block, width}),
                      tensor(&accepted, RAD_I32, {1})},
                     {integer("n", width), integer("dim", 4)}) != RAD_OK)
            return false;
        for (int t = 0; t < block; ++t)
            for (int c = 0; c < width; ++c) {
                float z = past + t + c;
                for (int lag = 0; lag < 4 && lag <= past + t; ++lag)
                    z += (past + t - lag + c) * f(w[c][3 - lag]);
                if (y[t][c] != b(z / std::sqrt(5.f)))
                    return false;
            }
        accepted = keep;
        past += keep;
    }
    return true;
}

// Commit an off-spine path, then the root alone, then another branch. Compare each
// output against a scalar convolution over committed tokens and its own ancestors.
bool tree_conv(bool dynamic) {
    constexpr int T = 8, W = 4;
    int parent[T] = {-1,0,0,2,1,2,5,3}, path[T-1]{}, used = 0, keep = 1, slot = 0, cu[] = {0,T};
    B cache[W][2+T]{}, x[T][W], y[T][W], weights[4*W], taps[T][4];
    std::vector<int> history;
    for (int j = 0; j < 4*W; ++j) weights[j] = b((j+1)*.125f);
    for (int destination : {6,0,7,4}) {
        for (int t=0; t<T; ++t)
            for (int c=0; c<W; ++c) {
                x[t][c] = b(used*9+t+c);
                taps[t][c] = b((t-c)*.0625f);
            }
        if (dispatch(r4d_rad_inkling_conv,
                     {tensor(x,RAD_BF16,{T,W}), tensor(weights,RAD_BF16,{4,W}),
                      dynamic ? tensor(taps,RAD_BF16,{T,4}) : RadTensor{},
                      tensor(cache,RAD_BF16,{1,W,T+2}),tensor(cu,RAD_I32,{2}),
                      tensor(&slot,RAD_I32,{1}),tensor(&used,RAD_I32,{1}),tensor(y,RAD_BF16,{T,W}),
                      tensor(&keep,RAD_I32,{1}),tensor(parent,RAD_I32,{T}),tensor(path,RAD_I32,{1,T-1})},
                     {integer("n",W),integer("dim",W)}) != RAD_OK) return false;
        for (int t=0; t<T; ++t)
            for (int c=0; c<W; ++c) {
                float z=f(x[t][c]);
                int n=t;
                for (int j=0; j<4; ++j) {
                    float sample = n>=0 ? f(x[n][c]) : used+n>=0 ? history[used+n]+c : 0;
                    z += sample*(f(weights[dynamic ? j*W+c : c*4+3-j]) + (dynamic ? f(taps[t][j]) : 0));
                    n = n>=0 ? parent[n] : n-1;
                }
                if (y[t][c]!=b(z*(dynamic ? 1.f/3.f : .4472135954999579f))) return false;
            }
        std::vector<int> accepted;
        for (int n=destination; n>=0; n=parent[n]) accepted.push_back(n);
        std::reverse(accepted.begin(),accepted.end());
        std::fill_n(path,T-1,0);
        std::copy(accepted.begin()+1,accepted.end(),path);
        for (int n:accepted) history.push_back(used*9+n);
        keep=accepted.size();
        used+=keep;
    }
    return true;
}

template <int block> bool draft_mix() {
    constexpr int T = block + 4, W = 4;
    B taps[4][T][W], fuse[4][4]{}, gain[W], ring[block][W]{};
    int pos[T];
    for (int r = 0; r < T; ++r) {
        pos[r] = r + block - 1;
        for (int j = 0; j < W; ++j) {
            gain[j] = b(.5f + j);
            for (int k = 0; k < 4; ++k)
                taps[k][r][j] = b((k + 1) * (j + 1) - r);
        }
    }
    if (dispatch(r4d_rad_inkling_draft_mix,
                 {tensor(taps[0], RAD_BF16, {T, W}), tensor(taps[1], RAD_BF16, {T, W}),
                  tensor(taps[2], RAD_BF16, {T, W}), tensor(taps[3], RAD_BF16, {T, W}),
                  tensor(fuse, RAD_BF16, {4, 4}), tensor(gain, RAD_BF16, {W}),
                  tensor(pos, RAD_I32, {T}), tensor(ring, RAD_BF16, {block, W})},
                 {integer("n", W), integer("query", 3)}) != RAD_OK)
        return false;
    for (int r = T - block; r < T; ++r) {
        float sq = 0;
        for (int j = 0; j < W; ++j)
            sq += std::pow(2.5f * (j + 1) - r, 2);
        for (int j = 0; j < W; ++j)
            if (ring[pos[r] % block][j] !=
                b((2.5f * (j + 1) - r) * f(gain[j]) / std::sqrt(sq / W + 1e-6f)))
                return false;
    }
    return true;
}
template <int page, int block = 8> bool draft_attention(int window) {
    constexpr int H = 3, D = 128, K = 73, pages = (K + page - 1) / page;
    B q[block][H * D]{}, cache[pages][page][2 * D]{}, out[block][H * D]{};
    int bt[pages], used = K, cu[] = {0, block};
    for (int j = 0; j < pages; ++j)
        bt[j] = pages - 1 - j;
    for (int t = 0; t < block; ++t)
        for (int h = 0; h < H; ++h)
            q[t][h * D] = b(float(t + 1 - h) * .5f);
    for (int k = 0; k < K; ++k) {
        B* row = cache[bt[k / page]][k % page];
        row[0] = b(float(k % 9 - 4));
        for (int c = 0; c < D; ++c)
            row[D + c] = b(float((k + c) % 19 - 9) * .25f);
    }
    std::vector<RadTensor> t = {tensor(q, RAD_BF16, {block, H * D}),
                                tensor(cache, RAD_BF16, {pages, 1, page, 2 * D}),
                                tensor(bt, RAD_I32, {1, pages}),
                                tensor(&used, RAD_I32, {1}),
                                tensor(cu, RAD_I32, {2}),
                                tensor(out, RAD_BF16, {block, H * D})};
    RadParam p[] = {integer("heads", H), integer("window", window)};
    RadArgs a{};
    a.p = p;
    a.n_p = 2;
    a.t = t.data();
    a.n_t = t.size();
    a.kv_used_max_h = K;
    a.scratch_bytes = r4d_rad_inkling_block_attn_scratch(&a);
    std::vector<uint64_t> scratch((a.scratch_bytes + 7) / sizeof(uint64_t));
    a.scratch = scratch.data();
    if (r4d_rad_inkling_block_attn(&a, nullptr) != RAD_OK)
        return false;
    const int first = window ? std::max(0, K - block - window) : 0;
    for (int t = 0; t < block; ++t)
        for (int h = 0; h < H; ++h) {
            double den = 0, acc[D]{};
            for (int k = first; k < K; ++k) {
                const B* row = cache[bt[k / page]][k % page];
                double p = std::exp(f(q[t][h * D]) * f(row[0]) / std::sqrt(double(D)));
                den += p;
                for (int c = 0; c < D; ++c)
                    acc[c] += p * f(row[D + c]);
            }
            for (int c = 0; c < D; ++c)
                if (std::abs(f(out[t][h * D + c]) - acc[c] / den) > .007)
                    return false;
        }
    return true;
}
template <int block> bool draft_embedding() {
    constexpr int E = 16;
    int ids[block] = {1};
    B embeddings[2][E]{}, mask[E], gain[E], out[block][E];
    for (int i = 0; i < E; ++i) {
        embeddings[1][i] = b(i % 2 ? -2 : 2);
        mask[i] = b(i);
        gain[i] = b(.5f);
    }
    if (dispatch(r4d_rad_inkling_draft_embed,
                 {tensor(ids, RAD_I32, {block}), tensor(embeddings, RAD_BF16, {2, E}),
                  tensor(gain, RAD_BF16, {E}), tensor(mask, RAD_BF16, {E}),
                  tensor(out, RAD_BF16, {block, E})},
                 {integer("n", E)}) != RAD_OK)
        return false;
    for (int j = 0; j < block; ++j)
        for (int i = 0; i < E; ++i)
            if (out[j][i] != (j ? mask[i] : b(i % 2 ? -.5f : .5f)))
                return false;
    return true;
}

template <int block, int ring = block> bool draft_markov() {
    // Encode a bigram permutation in the actual rank-256 head. Each step
    // must use the previous proposal, including the wrap across token zero.
    constexpr int steps = block - 1, V = 13, E = 2, R = 256, K = 2 * (E + R);
    B hidden[steps][E]{}, context[ring][E]{}, embed[V][R]{}, bias[3 * R]{}, fold[V][R]{}, fb[V]{};
    std::vector<B> proj(3 * R * K);
    float logits[steps][V]{};
    int tokens[steps]{}, pos = 7, anchor = 10;
    for (int i = 0; i < V; ++i) {
        embed[i][i] = b(1);
        fold[i][i] = b(4);
        proj[(2 * R + (i + 1) % V) * K + R + i] = b(2);
    }
    std::vector<RadTensor> t = {tensor(hidden, RAD_BF16, {steps, E}),
                                tensor(context, RAD_BF16, {ring, E}),
                                tensor(logits, RAD_F32, {steps, V}),
                                tensor(&pos, RAD_I32, {1}),
                                tensor(&anchor, RAD_I32, {1}),
                                tensor(embed, RAD_BF16, {V, R}),
                                tensor(proj.data(), RAD_BF16, {3 * R, K}),
                                tensor(bias, RAD_BF16, {3 * R}),
                                tensor(fold, RAD_BF16, {V, R}),
                                tensor(fb, RAD_BF16, {V}),
                                tensor(tokens, RAD_I32, {1, steps})};
    RadParam p[] = {integer("vocab", V), integer("n", E), {}};
    p[2].key = "cap";
    p[2].kind = RAD_P_F64;
    p[2].dval = 30;
    RadArgs args{};
    args.t = t.data();
    args.n_t = t.size();
    args.p = p;
    args.n_p = 3;
    args.scratch_bytes = r4d_rad_inkling_markov_scratch(&args);
    std::vector<uint64_t> work((args.scratch_bytes + 7) / sizeof(uint64_t));
    args.scratch = work.data();
    if (r4d_rad_inkling_markov(&args, nullptr) != RAD_OK)
        return false;
    for (int i = 0; i < steps; ++i)
        if (tokens[i] != (anchor + i + 1) % V)
            return false;
    // Force token zero through a conditioning slot in the upper half of
    // the ring. A seven-token head can follow a fifteen-token CPU verify.
    pos = 2 * ring - 1;
    context[ring - 2][0] = b(1);
    proj[(2 * R + V) * K + 2 * R + E] = b(2);
    fold[0][V] = b(32);
    if (r4d_rad_inkling_markov(&args, nullptr) != RAD_OK)
        return false;
    for (int token : tokens)
        if (token != 0)
            return false;
    return true;
}

// The tree at full size with only the base logits live, so every expansion at a depth sees one
// distribution. Under a floor the tree grows best-first among nodes whose path probability under
// the full softmax reaches it (the first node always), up to the budget, and parent -1 ends it.
template <int nodes> bool tree_floor() {
    constexpr int D = 7, V = 200058, E = 2304, R = 256, K = 2 * (E + R);
    std::vector<B> hidden(D * E), context(8 * E), embed(size_t(V) * R), fold(size_t(V) * R),
        proj(3 * R * K), bias(3 * R), fb(V);
    std::vector<float> logits(size_t(D) * V);
    int pos = 9, anchor = 5;
    // Depth d: tokens 10 + d, 20 + d and 30 + d stand out; every other token scores 0.
    auto logit = [](int d, int t) {
        return t == 10 + d ? 12.f - .5f * d : t == 20 + d ? 10.f + .25f * d : t == 30 + d ? 9.f : 0.f;
    };
    auto capped = [](float s) { return f(b(30.f * std::tanh(f(b(f(b(s)) + f(b(0.f)))) / 30.f))); };
    std::vector<double> lse(D);
    for (int d = 0; d < D; ++d) {
        double sum = 0;
        for (int t = 0; t < V; ++t) {
            logits[size_t(d) * V + t] = logit(d, t);
            sum += std::exp(double(capped(logit(d, t))));
        }
        lse[d] = std::log(sum);
    }
    auto run = [&](double floor, int* tokens, int* parents) {
        std::vector<RadTensor> t = {tensor(hidden.data(), RAD_BF16, {D, E}),
                                    tensor(context.data(), RAD_BF16, {8, E}),
                                    tensor(logits.data(), RAD_F32, {D, V}),
                                    tensor(&pos, RAD_I32, {1}),
                                    tensor(&anchor, RAD_I32, {1}),
                                    tensor(embed.data(), RAD_BF16, {V, R}),
                                    tensor(proj.data(), RAD_BF16, {3 * R, K}),
                                    tensor(bias.data(), RAD_BF16, {3 * R}),
                                    tensor(fold.data(), RAD_BF16, {V, R}),
                                    tensor(fb.data(), RAD_BF16, {V}),
                                    tensor(tokens, RAD_I32, {1, nodes}),
                                    tensor(parents, RAD_I32, {1, nodes})};
        RadParam p[] = {integer("vocab", V), integer("n", E), {}, {}};
        p[2].key = "cap";
        p[2].kind = RAD_P_F64;
        p[2].dval = 30;
        p[3].key = "tree_floor";
        p[3].kind = RAD_P_F64;
        p[3].dval = floor;
        RadArgs args{};
        args.t = t.data();
        args.n_t = t.size();
        args.p = p;
        args.n_p = floor > 0 ? 4 : 3;
        args.scratch_bytes = r4d_rad_inkling_markov_scratch(&args);
        std::vector<uint64_t> work((args.scratch_bytes + 7) / sizeof(uint64_t));
        args.scratch = work.data();
        return r4d_rad_inkling_markov(&args, nullptr) == RAD_OK;
    };
    // Every expansion at depth d offers the same four children: the three standouts and token 0,
    // the lowest of the ties at 0. Path log-probabilities of every node of that complete tree.
    std::vector<double> all;
    auto grow = [&](auto&& self, int d, double q) -> void {
        if (d == D) return;
        for (int t : {10 + d, 20 + d, 30 + d, 0}) {
            const double c = q + capped(logit(d, t)) - lse[d];
            if (c < -12) continue;   // far under any floor below
            all.push_back(c);
            self(self, d + 1, c);
        }
    };
    grow(grow, 0, 0);
    std::sort(all.rbegin(), all.rend());
    // A floor under nothing that matters, then floors between neighbouring path probabilities:
    // some keep fewer nodes than the budget, some would keep more.
    std::vector<double> floors{1e-6};
    for (size_t i = 1; i + 1 < all.size() && floors.size() < 4; i += 5)
        if (all[i] - all[i + 1] > .01)
            floors.push_back(std::exp((all[i] + all[i + 1]) / 2));
    if (floors.size() < 3)
        return false;
    int tokens[nodes], parents[nodes];
    if (!run(0, tokens, parents))
        return false;
    for (double floor : floors) {
        int got[nodes], up[nodes], depth[nodes + 1] = {0}, kept = 0;
        double q[nodes + 1] = {0};
        if (!run(floor, got, up))
            return false;
        // A prefix of passing nodes, each under an earlier node, then the end.
        while (kept < nodes && up[kept] >= 0) {
            const int i = kept + 1, p = up[kept];
            if (p >= i)
                return false;
            depth[i] = depth[p] + 1;
            q[i] = q[p] + capped(logit(depth[i] - 1, got[kept])) - lse[depth[i] - 1];
            if (i > 1 && q[i] < std::log(floor))
                return false;
            ++kept;
        }
        for (int i = kept; i < nodes; ++i)
            if (up[i] != -1)
                return false;
        // As many as pass, up to the budget: best-first reaches every passing node.
        const int pass = int(std::count_if(all.begin(), all.end(),
                                           [&](double c) { return c >= std::log(floor); }));
        if (kept != std::max(1, std::min(nodes, pass)))
            return false;
        // Under a floor nothing reaches, the tree is the ungated one.
        if (floor == floors[0] && !(std::equal(got, got + nodes, tokens) &&
                                    std::equal(up, up + nodes, parents)))
            return false;
    }
    return true;
}

bool attention(int window) {
    // Two sequences, 2:1 GQA, nonidentity block table, past context for
    // sequence 0. Distances outside the learned table contribute zero bias.
    constexpr int T = 3, H = 2, D = 128, R = 16, extent = 2, page = 2;
    B q[T][H * D]{}, rel[T][H * R]{}, sink[T][H], table[R][extent]{}, kv[3][page][2 * D]{},
        out[T][H * D];
    int blocks[2][2] = {{1, 0}, {2, -1}}, used[] = {4, 1}, cu[] = {0, 2, 3};
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            q[t][h * D] = b(t + 1);
            rel[t][h * R + 1] = b(h + 1);
            sink[t][h] = b(float(t - h) / 2);
        }
    table[1][0] = b(1);
    table[1][1] = b(-.5f);
    for (int p = 0; p < 3; ++p)
        for (int j = 0; j < page; ++j) {
            kv[p][j][0] = b(2 * p - j);
            for (int i = 0; i < D; ++i)
                kv[p][j][D + i] = b((2 * p + j - i % 5) * .5f);
        }
    if (dispatch(r4d_rad_inkling_attention,
                 {tensor(q, RAD_BF16, {T, H * D}), tensor(rel, RAD_BF16, {T, H * R}),
                  tensor(sink, RAD_BF16, {T, H}), tensor(table, RAD_BF16, {R, extent}),
                  tensor(kv, RAD_BF16, {3, 1, page, 2 * D}), tensor(blocks, RAD_I32, {2, 2}),
                  tensor(used, RAD_I32, {2}), tensor(cu, RAD_I32, {3}),
                  tensor(out, RAD_BF16, {T, H * D})},
                 {integer("heads", H), integer("rel", R), integer("extent", extent),
                  integer("window", window)}) != RAD_OK)
        return false;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h)
            for (int c = 0; c < D; ++c) {
                int s = t >= 2, last = used[s] - (cu[s + 1] - t);
                double den = std::exp(double(f(sink[t][h]))), val = 0;
                for (int k = window ? std::max(0, last - window + 1) : 0; k <= last; ++k) {
                    auto cell = kv[blocks[s][k / page]][k % page];
                    double score = f(q[t][h * D]) * f(cell[0]) / std::sqrt(double(D));
                    if (last - k < extent)
                        score += f(rel[t][h * R + 1]) * f(table[1][last - k]);
                    den += std::exp(score);
                    val += std::exp(score) * f(cell[D + c]);
                }
                if (out[t][h * D + c] != b(float(val / den)))
                    return false;
            }
    return true;
}
// Check the split merge and the matrix prefill against the same scalar oracle.
// A non-aligned prefix, a missing physical page and a partial last tile make
// stale values, window off-by-ones and counting the sink twice visible.
bool attention_fast(int rows, int window, bool tree = false) {
    constexpr int H = 2, D = 128, R = 16, extent = 21, page = 32, pages = 4;
    int used = 97, cu[] = {0, rows}, blocks[] = {2, -1, 1, 0};
    std::vector<B> q(rows * H * D), rel(rows * H * R), sink(rows * H), table(R * extent),
        cache(pages * page * 2 * D), out(rows * H * D);
    for (auto* v : {&q, &rel, &sink, &table, &cache})
        for (size_t i = 0; i < v->size(); ++i)
            (*v)[i] = b(float(int((i * 53 + i / 7) % 127) - 63) * .018f);
    // The unused tail of the last physical page may contain any bits.
    for (int k = used; k < pages * page; ++k)
        std::fill_n(cache.data() + (blocks[k / page] * page + k % page) * 2 * D, 2 * D, 0x7fc0);
    std::vector<RadTensor> ts{tensor(q.data(), RAD_BF16, {rows, H * D}),
                              tensor(rel.data(), RAD_BF16, {rows, H * R}),
                              tensor(sink.data(), RAD_BF16, {rows, H}),
                              tensor(table.data(), RAD_BF16, {R, extent}),
                              tensor(cache.data(), RAD_BF16, {pages, 1, page, 2 * D}),
                              tensor(blocks, RAD_I32, {1, pages}),
                              tensor(&used, RAD_I32, {1}),
                              tensor(cu, RAD_I32, {2}),
                              tensor(out.data(), RAD_BF16, {rows, H * D})};
    std::vector<int> parents(rows);
    if (tree) {
        parents[0] = -1;
        for (int t = 1; t < rows; ++t) parents[t] = (t-1)/2;
        ts.push_back(tensor(parents.data(), RAD_I32, {rows}));
    }
    RadParam params[] = {integer("heads", H), integer("rel", R), integer("extent", extent),
                         integer("window", window)};
    RadArgs args{};
    args.t = ts.data();
    args.n_t = ts.size();
    args.p = params;
    args.n_p = 4;
    args.kv_used_max_h = used;
    args.scratch_bytes = r4d_rad_inkling_attention_scratch(&args);
    std::vector<float> scratch(args.scratch_bytes / sizeof(float));
    args.scratch = scratch.data();
    if (r4d_rad_inkling_attention(&args, nullptr) != RAD_OK)
        return false;
    for (int t = 0; t < rows; ++t)
        for (int h = 0; h < H; ++h) {
            std::vector<int> visible;
            for (int n=t; n>=0; n=tree ? parents[n] : n-1) visible.push_back(used-rows+n);
            for (int n=used-rows-1; n>=0; --n) visible.push_back(n);
            double den = std::exp(f(sink[t * H + h])), values[D]{};
            for (int dist = 0; dist < int(visible.size()) && (!window || dist < window); ++dist) {
                const int k = visible[dist];
                if (blocks[k / page] < 0)
                    continue;
                const B* kv = cache.data() + (blocks[k / page] * page + k % page) * 2 * D;
                double dot = 0;
                for (int c = 0; c < D; ++c)
                    dot += double(f(q[(t * H + h) * D + c])) * f(kv[c]);
                dot /= std::sqrt(double(D));
                if (dist < extent)
                    for (int d = 0; d < R; ++d)
                        dot +=
                            double(f(rel[(t * H + h) * R + d])) * f(table[d * extent + dist]);
                double prob = std::exp(dot);
                den += prob;
                for (int c = 0; c < D; ++c)
                    values[c] += prob * f(kv[D + c]);
            }
            for (int c = 0; c < D; ++c) {
                double want = values[c] / den, got = f(out[(t * H + h) * D + c]);
                if (!std::isfinite(got) || std::abs(got - want) > .004 * std::abs(want) + .000015)
                    return false;
            }
        }
    return true;
}
// Two differently sized images share one encoder batch. Each receives its
// own CLS, grid interpolation, and positions for the rotary coordinate pair.
bool vision_stem() {
    constexpr int P = 12, D = 2, side = 2, N = P + 2;
    B x[P][D]{}, cls[] = {b(1), b(2)}, cp[] = {b(3), b(4)}, table[4][D], y[N][D];
    int cu[] = {0, 4, P}, coord[4][P], ext[3]{}, idx[P]{}, xy[N][2]{};
    for (int p = 0; p < P; ++p) {
        int q = p < 4 ? p : p - 4;
        coord[0][p] = q % 4 / 2;
        coord[1][p] = 2 * (q / 4) + q % 2;
        coord[2][p] = 2;
        coord[3][p] = p < 4 ? 2 : 4;
        for (int c = 0; c < D; ++c)
            x[p][c] = b(2 * p - c);
    }
    for (int k = 0; k < 4; ++k)
        for (int c = 0; c < D; ++c)
            table[k][c] = b(4 * k + c);
    if (dispatch(r4d_rad_inkling_image_stem,
                 {tensor(x, RAD_BF16, {P, D}), tensor(coord, RAD_I32, {4, P}),
                  tensor(cu, RAD_I32, {3}), tensor(cls, RAD_BF16, {D}), tensor(cp, RAD_BF16, {D}),
                  tensor(table, RAD_BF16, {4, D}), tensor(y, RAD_BF16, {N, D}),
                  tensor(ext, RAD_I32, {3}), tensor(idx, RAD_I32, {P}),
                  tensor(xy, RAD_I32, {N, 2})},
                 {integer("n", D), integer("side", side)}) != RAD_OK)
        return false;
    if (ext[0] != 0 || ext[1] != 5 || ext[2] != 14)
        return false;
    for (int c = 0; c < D; ++c)
        for (int t : {0, 5})
            if (y[t][c] != b(f(cls[c]) + f(cp[c])) || xy[t][c] != 0)
                return false;
    for (int p = 0; p < P; ++p) {
        int t = p + 1 + (p >= 4), r = coord[0][p], col = coord[1][p];
        if (idx[p] != t || xy[t][0] != col + 1 || xy[t][1] != r + 1)
            return false;
        float fx = p < 4 ? col : std::clamp((col + .5f) / 2.f - .5f, 0.f, 1.f);
        for (int c = 0; c < D; ++c)
            if (y[t][c] != b(f(x[p][c]) + 8 * r + 4 * fx + c))
                return false;
    }
    return true;
}
} // namespace
int main(int argc, char** argv) {
    // The tree floor runs the proposer at its full vocabulary, minutes on the emulator: a case of
    // its own (ctest r4d_emu_inkling_tree_floor, label slow).
    if (argc > 1 && !std::strcmp(argv[1], "tree-floor")) {
        const bool ok = tree_floor<7>() && tree_floor<15>();
        std::puts(ok ? "Inkling tree floor passed" : "Inkling tree floor mismatch");
        return ok ? 0 : 1;
    }
    bool ok = tree_conv(false) && tree_conv(true) && attention_fast(8, 0, true) &&
              attention_fast(16, 3, true) && draft_embedding<8>() && draft_embedding<16>() && draft_attention<4, 16>(0) &&
              draft_attention<16, 16>(2) && draft_attention<4>(0) && draft_attention<16>(0) &&
              draft_attention<16>(2) && draft_mix<8>() && draft_mix<16>() && draft_markov<8>() &&
              draft_markov<16>() && draft_markov<8, 16>() && verify_conv<8>() &&
              verify_conv<16>() && conv(false) && conv(true) && attention(0) && attention(2) &&
              attention_fast(1, 0) && attention_fast(3, 19) && attention_fast(8, 0) &&
              attention_fast(8, 19) && attention_fast(15, 19) && attention_fast(16, 0) &&
              attention_fast(35, 0) && attention_fast(35, 19) && vision_stem();
    std::puts(ok ? "Inkling target, DSpark kernels and convolution rollback passed"
                 : "Inkling kernel mismatch");
    return ok ? 0 : 1;
}
