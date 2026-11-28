/* r4d_gguf_layout.cpp -- the stored form of GGUF block weights for gemm_nt_gguf and
 * embed_lookup_gguf: llama.cpp's own blocks, rebuilt at load from the container's exact planes.
 * Pure host C++.
 *
 * The planes are core/format/ggml_planes.h's and libquant's `ggml` quantiser's (lq_ggml.cpp's
 * header lists them); each row of every plane covers one weight row:
 *
 *   q4_K / q5_K  codes u4 / u5 [1x1]; scale u6 [1x32]; scale.1 f16 [1x256] = d;
 *                min u6 [1x32]; min.1 f16 [1x256] = dmin
 *   q6_K         codes i6 [1x1] = q - 32; scale i8 [1x16]; scale.1 f16 [1x256] = d
 *   q8_0         codes i8 [1x1]; scale f16 [1x32] = d
 *   iq4_xs       codes u4 [1x1]; table i8 {1x16}; scale i6 [1x32] = ls - 32; scale.1 f16 [1x256] = d
 *
 * Packed planes are bit streams, element i at bit i * width of its row, lowest bits first. The
 * rebuild is the inverse of ggml_planes' split_<type>: the same bits back in their blocks, so the
 * kernel reads exactly the numbers llama.cpp would.
 */
#include "r4d_gguf.h"

#include <rad_abi.h>
#include <rad_encoding.h>
#include <rad_plugin.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

/* R4D_GGUF_DEBUG=1: say why a layout was refused. */
int why(int rc, const char* what) {
    if (std::getenv("R4D_GGUF_DEBUG")) std::fprintf(stderr, "r4d gguf layout: %s\n", what);
    return rc;
}

/* Element i of a packed row, `bits` wide, lowest bits first. */
inline uint32_t bits_at(const uint8_t* row, int64_t i, int bits) {
    const int64_t bit = i * bits;
    uint64_t w = 0;
    std::memcpy(&w, row + (bit >> 3), (size_t)((bits + 7 + (bit & 7)) >> 3));
    return (uint32_t)((w >> (bit & 7)) & ((1u << bits) - 1u));
}

struct Planes {
    /* At declare the planes carry geometry and null data: presence is tracked apart. */
    bool has_codes = false, has_scale = false, has_s1 = false, has_mn = false, has_m1 = false;
    const uint8_t* codes = nullptr; int64_t codes_rb = 0; int codes_bits = 0;
    const uint8_t* scale = nullptr; int64_t scale_rb = 0; int scale_bits = 0;
    const uint8_t* s1 = nullptr;    int64_t s1_rb = 0;
    const uint8_t* mn = nullptr;    int64_t mn_rb = 0;
    const uint8_t* m1 = nullptr;    int64_t m1_rb = 0;
};

/* The roles each type's planes take, in the encoding, and their dtypes. */
bool type_matches(int t, const RadEncoding* e) {
    auto has = [&](const char* role, uint32_t dt) {
        const RadEncPlane* p = rad_enc_plane(e, role);
        return p && p->dtype == dt;
    };
    if (!rad_enc_is(e, "affine") || e->transform[0]) return false;
    switch (t) {
        case R4D_GGUF_Q4_K:
        case R4D_GGUF_Q5_K:
            return has("codes", t == R4D_GGUF_Q4_K ? RAD_U4 : RAD_U5) && has("scale", RAD_U6) &&
                   has("scale.1", RAD_F16) && has("min", RAD_U6) && has("min.1", RAD_F16);
        case R4D_GGUF_Q6_K:
            return has("codes", RAD_I6) && has("scale", RAD_I8) && has("scale.1", RAD_F16);
        case R4D_GGUF_Q8_0:
            return has("codes", RAD_I8) && has("scale", RAD_F16);
        case R4D_GGUF_IQ4_XS:
            return has("codes", RAD_U4) && has("scale", RAD_I6) && has("scale.1", RAD_F16);
    }
    return false;
}

/* (rows, K) from the op's geometry: gemm_nt_gguf's N x K, embed_lookup_gguf's n_vocab x n_embd. */
bool geometry(const RadParam* p, int n_p, int64_t* rows, int64_t* K) {
    *rows = rad_param_geti(p, n_p, "N", 0);
    *K = rad_param_geti(p, n_p, "K", 0);
    if (*rows <= 0) {
        *rows = rad_param_geti(p, n_p, "n_vocab", 0);
        *K = rad_param_geti(p, n_p, "n_embd", 0);
    }
    return *rows > 0 && *K > 0;
}

int describe(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
             const RadTensor* pl, int n, RadLayout* out, int* type, Planes* P, int64_t* rows_out,
             int64_t* k_out) {
    if (operand != 1) return RAD_E_UNSUPPORTED;
    const int t = r4d_gguf_type(rad_param_gets(p, n_p, "dtype", nullptr));
    if (t < 0) return why(RAD_E_DTYPE, "dtype param");
    if (!type_matches(t, enc)) return why(RAD_E_DTYPE, "encoding");
    int64_t rows = 0, K = 0;
    if (!geometry(p, n_p, &rows, &K) || K % r4d_gguf_qb(t)) return why(RAD_E_SHAPE, "geometry");
    if (!pl || !sel || n < 1) return why(RAD_E_SHAPE, "no planes");
    Planes Q;
    for (int i = 0; i < n; ++i) {
        const RadEncPlane& ep = enc->plane[sel[i]];
        const RadTensor& tp = pl[i];
        if (!std::strcmp(ep.role, "table")) {
            /* iq4_xs's levels: the block format implies them, so only llama.cpp's own are served */
            static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
            if (tp.data && std::memcmp(tp.data, kv, 16)) return why(RAD_E_UNSUPPORTED, "iq4 table is not kvalues_iq4nl");
            continue;
        }
        if (tp.rank != 2 || tp.shape[0] != rows) {
            char m[160]; std::snprintf(m, sizeof m, "plane %s rank %u shape %lld x %lld, rows %lld K %lld", ep.role, tp.rank, (long long)tp.shape[0], (long long)tp.shape[1], (long long)rows, (long long)K);
            return why(RAD_E_SHAPE, m);
        }
        const int64_t rb = rad_dtype_bytes(ep.dtype, tp.shape[1]);
        const uint8_t* d = (const uint8_t*)tp.data;
        const std::string role = ep.role;
        if (role == "codes") { Q.has_codes = true; Q.codes = d; Q.codes_rb = rb; Q.codes_bits = rad_dtype_bits(ep.dtype);
                               if (tp.shape[1] != K) return why(RAD_E_SHAPE, "codes cols"); }
        else if (role == "scale") { Q.has_scale = true; Q.scale = d; Q.scale_rb = rb; Q.scale_bits = rad_dtype_bits(ep.dtype); }
        else if (role == "scale.1") { Q.has_s1 = true; Q.s1 = d; Q.s1_rb = rb; }
        else if (role == "min") { Q.has_mn = true; Q.mn = d; Q.mn_rb = rb; }
        else if (role == "min.1") { Q.has_m1 = true; Q.m1 = d; Q.m1_rb = rb; }
        else return why(RAD_E_SHAPE, ep.role);
    }
    /* Every plane the type needs, selected: the plugin names them all for operand 1. */
    const bool kq = t == R4D_GGUF_Q4_K || t == R4D_GGUF_Q5_K;
    if (!Q.has_codes || !Q.has_scale || (t != R4D_GGUF_Q8_0 && !Q.has_s1) ||
        (kq && (!Q.has_mn || !Q.has_m1)))
    {
        std::string m = "missing plane; got " + std::to_string(n) + ":";
        for (int i = 0; i < n; ++i) m += std::string(" ") + enc->plane[sel[i]].role;
        return why(RAD_E_SHAPE, m.c_str());
    }
    if (out) {
        std::memset(out, 0, sizeof *out);
        static const char* const tags[R4D_GGUF_N] = { "r4d.gguf.q4_K", "r4d.gguf.q5_K",
                                                      "r4d.gguf.q6_K", "r4d.gguf.q8_0",
                                                      "r4d.gguf.iq4_xs" };
        out->tag = tags[t];
        out->dtype = RAD_U8;
        out->rank = 1;
        out->bytes = rows * r4d_gguf_row_bytes(t, K);
        out->shape[0] = out->bytes;
        out->align = 16;
    }
    if (type) *type = t;
    if (P) *P = Q;
    if (rows_out) *rows_out = rows;
    if (k_out) *k_out = K;
    return RAD_OK;
}

void put_f16(uint8_t* dst, const uint8_t* row, int64_t i) { dst[0] = row[2 * i]; dst[1] = row[2 * i + 1]; }

/* One row's blocks from its planes. */
void build_row(int t, const Planes& Q, int64_t r, int64_t K, uint8_t* dst) {
    const uint8_t* codes = Q.codes + r * Q.codes_rb;
    const uint8_t* scale = Q.scale + r * Q.scale_rb;
    const int64_t nb = K / r4d_gguf_qb(t);
    const int bb = r4d_gguf_bb(t);
    for (int64_t b = 0; b < nb; ++b) {
        uint8_t* o = dst + b * bb;
        std::memset(o, 0, (size_t)bb);
        const int64_t v0 = b * r4d_gguf_qb(t);
        if (t == R4D_GGUF_Q8_0) {
            put_f16(o, scale, b);
            std::memcpy(o + 2, codes + v0, 32);
            continue;
        }
        if (t == R4D_GGUF_Q4_K || t == R4D_GGUF_Q5_K) {
            put_f16(o, Q.s1 + r * Q.s1_rb, b);
            put_f16(o + 2, Q.m1 + r * Q.m1_rb, b);
            uint32_t sc[8], mn[8];
            for (int j = 0; j < 8; ++j) {
                sc[j] = bits_at(scale, 8 * b + j, 6);
                mn[j] = bits_at(Q.mn + r * Q.mn_rb, 8 * b + j, 6);
            }
            uint8_t* q = o + 4;   /* get_scale_min_k4's inverse */
            for (int j = 0; j < 4; ++j) {
                q[j] = (uint8_t)(sc[j] | ((sc[j + 4] >> 4) << 6));
                q[j + 4] = (uint8_t)(mn[j] | ((mn[j + 4] >> 4) << 6));
                q[j + 8] = (uint8_t)((sc[j + 4] & 0xF) | ((mn[j + 4] & 0xF) << 4));
            }
            const bool q5 = t == R4D_GGUF_Q5_K;
            uint8_t* qh = o + 16;
            uint8_t* qs = o + (q5 ? 48 : 16);
            for (int v = 0; v < 256; ++v) {
                const uint32_t c = bits_at(codes, v0 + v, q5 ? 5 : 4);
                const int chunk = v / 64, l = v % 32, hi = (v % 64) >= 32;
                qs[32 * chunk + l] |= (uint8_t)((c & 0xF) << (hi ? 4 : 0));
                if (q5 && (c & 16)) qh[l] |= (uint8_t)(1u << (2 * chunk + hi));
            }
            continue;
        }
        if (t == R4D_GGUF_Q6_K) {
            uint8_t *ql = o, *qh = o + 128;
            for (int k = 0; k < 256; ++k) {
                const uint32_t q = (bits_at(codes, v0 + k, 6) + 32u) & 63u;
                const int n = k / 128, tq = (k % 128) / 32, l = k % 32;
                ql[64 * n + l + 32 * (tq & 1)] |= (uint8_t)((q & 15) << (tq < 2 ? 0 : 4));
                qh[32 * n + l] |= (uint8_t)(((q >> 4) & 3) << (2 * tq));
            }
            std::memcpy(o + 192, scale + 16 * b, 16);
            put_f16(o + 208, Q.s1 + r * Q.s1_rb, b);
            continue;
        }
        /* iq4_xs */
        put_f16(o, Q.s1 + r * Q.s1_rb, b);
        uint16_t sh = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t ls = (bits_at(scale, 8 * b + ib, 6) + 32u) & 63u;
            o[4 + ib / 2] |= (uint8_t)((ls & 0xF) << (4 * (ib % 2)));
            sh |= (uint16_t)(((ls >> 4) & 3) << (2 * ib));
            for (int j = 0; j < 16; ++j)
                o[8 + 16 * ib + j] = (uint8_t)(bits_at(codes, v0 + 32 * ib + j, 4) |
                                               (bits_at(codes, v0 + 32 * ib + 16 + j, 4) << 4));
        }
        std::memcpy(o + 2, &sh, 2);
    }
}

}  // namespace

extern "C" int r4d_rad_layout_gguf(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                   const int* sel, const RadTensor* pl, int n, RadLayout* out) {
    return describe(p, n_p, operand, enc, sel, pl, n, out, nullptr, nullptr, nullptr, nullptr);
}

extern "C" int r4d_rad_relayout_gguf(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                     const int* sel, const RadTensor* pl, int n, void* dst,
                                     int64_t dst_bytes) {
    RadLayout L;
    int t = -1;
    Planes Q;
    int64_t rows = 0, K = 0;
    const int rc = describe(p, n_p, operand, enc, sel, pl, n, &L, &t, &Q, &rows, &K);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes) return RAD_E_SHAPE;
    const int64_t rb = r4d_gguf_row_bytes(t, K);
    for (int64_t r = 0; r < rows; ++r) build_row(t, Q, r, K, (uint8_t*)dst + r * rb);
    return RAD_OK;
}
