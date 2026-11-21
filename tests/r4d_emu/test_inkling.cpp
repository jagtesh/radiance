// Native Inkling rows against scalar references. Splitting a prefill at each
// position must preserve the four-tap histories, including dynamic KV taps.
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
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
bool attention_fast(int rows, int window) {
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
    std::vector<RadTensor> ts{
        tensor(q.data(), RAD_BF16, {rows, H * D}), tensor(rel.data(), RAD_BF16, {rows, H * R}),
        tensor(sink.data(), RAD_BF16, {rows, H}), tensor(table.data(), RAD_BF16, {R, extent}),
        tensor(cache.data(), RAD_BF16, {pages, 1, page, 2 * D}), tensor(blocks, RAD_I32, {1, pages}),
        tensor(&used, RAD_I32, {1}), tensor(cu, RAD_I32, {2}), tensor(out.data(), RAD_BF16, {rows, H * D})};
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
            int last = used - rows + t;
            double den = std::exp(f(sink[t * H + h])), values[D]{};
            for (int k = window ? std::max(0, last - window + 1) : 0; k <= last; ++k) {
                if (blocks[k / page] < 0)
                    continue;
                const B* kv = cache.data() + (blocks[k / page] * page + k % page) * 2 * D;
                double dot = 0;
                for (int c = 0; c < D; ++c)
                    dot += double(f(q[(t * H + h) * D + c])) * f(kv[c]);
                dot /= std::sqrt(double(D));
                if (last - k < extent)
                    for (int d = 0; d < R; ++d)
                        dot += double(f(rel[(t * H + h) * R + d])) * f(table[d * extent + last - k]);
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
int main() {
    bool ok = conv(false) && conv(true) && attention(0) && attention(2) &&
              attention_fast(1, 0) && attention_fast(3, 19) && attention_fast(35, 0) &&
              attention_fast(35, 19) && vision_stem();
    std::puts(ok ? "Inkling convolution, relative GQA, and image stem passed"
                 : "Inkling kernel mismatch");
    return ok ? 0 : 1;
}
