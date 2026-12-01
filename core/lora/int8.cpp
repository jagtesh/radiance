/* int8.cpp -- see int8.h. */
#include "int8.h"
#include "declare.h"
#include "build/rad_build.h"
#include "rad_internal.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace rad {
namespace lora {
namespace {

/* Compiled for AVX2 + FMA as well and picked at load, as mxfp4.cpp's encoder: a stack switch
 * encodes every LoKr factor it loads. */
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define RAD_I8_CLONES __attribute__((target_clones("arch=haswell", "default"), optimize("O3")))
#else
#define RAD_I8_CLONES
#endif

/* f32 -> bf16 rounding up in magnitude, so a scale never leaves a group's largest value past 127. */
uint16_t bf16_up(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if (u & 0xffffu) u += 0x10000u;
    return (uint16_t)(u >> 16);
}

RAD_I8_CLONES
float absmax(const float* v, int64_t n) {
    float m = 0.0f;
    for (int64_t i = 0; i < n; ++i) m = std::max(m, std::fabs(v[i]));
    return m;
}

/* One group's codes at scale `s` (> 0), and its squared error and energy added to *err, *tot. */
RAD_I8_CLONES
void quantise(const float* v, int64_t n, float s, int8_t* c, double* err, double* tot) {
    const float inv = 1.0f / s;
    float e = 0.0f, t = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float q = std::clamp(std::nearbyint(v[i] * inv), -127.0f, 127.0f);
        c[i] = (int8_t)q;
        const float d = v[i] - q * s;
        e += d * d;
        t += v[i] * v[i];
    }
    *err += e;
    *tot += t;
}

constexpr int64_t kRow128 = 128, kIq8r = 256;

}  /* namespace */

I8Grid i8_grid(const RadEncoding& enc) {
    if (!rad_enc_is(&enc, "affine") || std::strncmp(enc.transform, "fwht128", RAD_ENC_STR) != 0)
        return I8Grid::None;
    const int c = rad_enc_find(&enc, "codes"), s = rad_enc_find(&enc, "scale"), s2 = rad_enc_find(&enc, "scale.1");
    if (c < 0 || s < 0 || enc.plane[c].dtype != RAD_I8 || enc.plane[c].block[0] != 1 || enc.plane[c].block[1] != 1)
        return I8Grid::None;
    const RadEncPlane& ps = enc.plane[s];
    if (ps.kind != RAD_PLANE_TILED || ps.block[0] != 1) return I8Grid::None;
    if (enc.n_planes == 2 && ps.dtype == RAD_BF16 && ps.block[1] == kRow128) return I8Grid::Row128;
    if (enc.n_planes == 3 && s2 >= 0 && ps.dtype == RAD_U8 && ps.block[1] == kIq8r &&
        enc.plane[s2].dtype == RAD_BF16 && enc.plane[s2].kind == RAD_PLANE_TILED &&
        enc.plane[s2].block[0] == 1 && enc.plane[s2].block[1] == 0)
        return I8Grid::Iq8r256;
    return I8Grid::None;
}

namespace {

/* An IQR weight: rotated 128 wide, its codes narrower than int8 (a trellis, a table's or a grid's
 * indices), which the site's GEMM decodes to the int8 grid at a scale per (row, 128). */
bool iqr_form(const RadEncoding& enc) {
    const int c = rad_enc_find(&enc, "codes");
    return std::strncmp(enc.transform, "fwht128", RAD_ENC_STR) == 0 && c >= 0 &&
           rad_dtype_bits(enc.plane[c].dtype) > 0 && rad_dtype_bits(enc.plane[c].dtype) < 8;
}

}  /* namespace */

bool i8_form(const RadEncoding& enc, const int* sel, int n_sel, int which, I8Form* out) {
    *out = I8Form{};
    if (i8_grid(enc) != I8Grid::None) {
        out->enc = enc;
        out->n_sel = n_sel;
        for (int k = 0; k < n_sel && k < RAD_ENC_MAX_PLANES; ++k) out->sel[k] = sel[k];
        return n_sel > 0;
    }
    if (!iqr_form(enc)) return false;
    out->enc = rad_enc_affine(RAD_I8, RAD_BF16, 1, kRow128);
    rad_enc_copy_str(out->enc.transform, "fwht128");
    out->sel[0] = rad_enc_find(&out->enc, which == 0 ? "codes" : "scale");
    out->n_sel = 1;
    return out->sel[0] >= 0;
}

double i8_encode(I8Grid grid, const float* d, int64_t N, int64_t K, int8_t* codes, void* scale,
                 uint16_t* scale2) {
    const int64_t g = grid == I8Grid::Iq8r256 ? kIq8r : kRow128, ng = K / g;
    double err = 0.0, tot = 0.0;
    for (int64_t n = 0; n < N; ++n) {
        const float* row = d + n * K;
        int8_t* crow = codes + n * K;
        float s2 = 0.0f;
        if (grid == I8Grid::Iq8r256) {
            const float rmax = absmax(row, K);
            const uint16_t b = rmax > 0.0f && std::isfinite(rmax) ? bf16_up(rmax / (127.0f * 255.0f)) : 0;
            scale2[n] = b;
            s2 = rad_bf16_to_f32(b);
        }
        for (int64_t j = 0; j < ng; ++j) {
            const float* v = row + j * g;
            const float amax = absmax(v, g);
            float s = 0.0f;
            if (grid == I8Grid::Iq8r256) {
                float u = 0.0f;
                if (amax > 0.0f && s2 > 0.0f) u = std::clamp(std::ceil(amax / (127.0f * s2)), 1.0f, 255.0f);
                ((uint8_t*)scale)[n * ng + j] = (uint8_t)u;
                s = rad_bf16_to_f32(rad_f32_to_bf16(u * s2));   /* the product the kernels read */
            } else {
                const uint16_t b = amax > 0.0f && std::isfinite(amax) ? bf16_up(amax / 127.0f) : 0;
                ((uint16_t*)scale)[n * ng + j] = b;
                s = rad_bf16_to_f32(b);
            }
            if (s > 0.0f) {
                quantise(v, g, s, crow + j * g, &err, &tot);
            } else {
                std::memset(crow + j * g, 0, (size_t)g);
                for (int64_t i = 0; i < g; ++i) { err += (double)v[i] * v[i]; tot += (double)v[i] * v[i]; }
            }
        }
    }
    return tot > 0.0 ? err / tot : 0.0;
}

void i8_decode(I8Grid grid, const int8_t* codes, const void* scale, const uint16_t* scale2,
               int64_t N, int64_t K, float* out) {
    const int64_t g = grid == I8Grid::Iq8r256 ? kIq8r : kRow128, ng = K / g;
    for (int64_t n = 0; n < N; ++n)
        for (int64_t j = 0; j < ng; ++j) {
            const float s = grid == I8Grid::Iq8r256
                                ? rad_bf16_to_f32(rad_f32_to_bf16((float)((const uint8_t*)scale)[n * ng + j] *
                                                                  rad_bf16_to_f32(scale2[n])))
                                : rad_bf16_to_f32(((const uint16_t*)scale)[n * ng + j]);
            for (int64_t i = 0; i < g; ++i) out[n * K + j * g + i] = (float)codes[n * K + j * g + i] * s;
        }
}

namespace {

std::vector<const Resolved*> resolved_rows(const Program& P, uint32_t op) {
    std::vector<const Resolved*> v;
    if (op == 0 || op >= P.ops.size()) return v;
    for (const Band& bd : P.ops[op].bands) {
        const Resolved& r = bd.dom[RAD_DOMAIN_DEVICE] ? bd.dom[RAD_DOMAIN_DEVICE] : bd.dom[RAD_DOMAIN_HOST];
        if (r) v.push_back(&r);
    }
    return v;
}

/* A form's selected planes for an [N, K] matrix: codes [N, K], a scale per (row, group)
 * [N, K / group], a scale a row [N, 1]. */
bool planes_for(const I8Form& f, int64_t N, int64_t K, RadTensor* pt) {
    for (int k = 0; k < f.n_sel; ++k) {
        const RadEncPlane& pl = f.enc.plane[f.sel[k]];
        if (pl.kind != RAD_PLANE_TILED || pl.block[0] != 1) return false;
        pt[k] = RadTensor{};
        pt[k].dtype = pl.dtype;
        pt[k].rank = 2;
        pt[k].shape[0] = N;
        pt[k].shape[1] = pl.block[1] > 0 ? K / pl.block[1] : 1;
        pt[k].stride[0] = pt[k].shape[1];
        pt[k].stride[1] = 1;
    }
    return f.n_sel > 0;
}

/* The form of base weight `w` as the GEMM's operand `which` (0 b, 1 b_scale). */
bool form_of(const WeightInfo& w, int which, I8Form* f) {
    return w.enc_known && i8_form(w.enc, w.sel, w.n_sel, which, f);
}

}  /* namespace */

bool i8_gemm_at(const Program& P, uint32_t gemm) {
    if (gemm == 0 || gemm >= P.ops.size()) return false;
    const char* dt = P.ops[gemm].base.get_s("dtype");
    return P.ops[gemm].op == "gemm_nt_q" && dt && !std::strcmp(dt, "i8a8h");
}

bool i8_site(Builder& b, const Site& s, int64_t* group, std::string* why) {
    Program& P = b.program();
    auto no = [&](const std::string& w) { *why = w; return false; };
    if (P.ctx.world_size != 1) return no("the model is split over ranks");
    if (s.gemm == 0 || s.gemm >= P.ops.size() || !b.op_resolved(s.gemm)) return no("its GEMM did not resolve");
    const OpInfo& g = P.ops[s.gemm];
    const char* dt = g.base.get_s("dtype");
    long long pv = 0, gv = 0;
    if (g.op != "gemm_nt_q" || !dt || std::strcmp(dt, "i8a8h") || g.ranged_key != "M")
        return no("its GEMM is not gemm_nt_q at i8a8h");
    if (g.base.get_i("pb1", &pv) || g.base.get_i("pb2", &pv)) return no("its int8 weight carries a dense rotation");
    if (!g.base.get_i("group", &gv) || (gv != kRow128 && gv != kIq8r)) return no("its GEMM's group is not 128 or 256");
    if (s.fwht != 128) return no("its weight is not rotated 128 wide");
    const int ob = opd_index(g, "b"), obs = opd_index(g, "b_scale");
    rad_weight w[2] = { 0, 0 };
    for (size_t i = 0; i < g.weights.size() && i < g.weight_opd.size(); ++i) {
        if (g.weight_opd[i] == ob) w[0] = g.weights[i];
        else if (g.weight_opd[i] == obs) w[1] = g.weights[i];
    }
    if (!w[0] || !w[1]) return no("its weight has no b / b_scale");
    for (rad_weight x : w) {
        const WeightInfo& wi = P.weights[x];
        const I8Grid gr = wi.enc_known ? i8_grid(wi.enc) : I8Grid::None;
        /* An IQR weight: the adapter's matrix takes the plain 128 grid (i8_form). */
        if (gr == I8Grid::None && gv == kRow128 && wi.enc_known && iqr_form(wi.enc)) continue;
        if (gr != (gv == kIq8r ? I8Grid::Iq8r256 : I8Grid::Row128))
            return no("its weight is not int8 codes at its GEMM's scale grid");
    }
    const std::vector<rad_buf> reads = b.op_read_set(s.gemm), writes = b.op_write_set(s.gemm);
    if (reads.empty() || writes.empty()) return no("its GEMM declared no read or write set");
    const RadBufDecl& ad = P.buffers[reads[0]].decl;
    const RadBufDecl& yd = P.buffers[writes[0]].decl;
    if (ad.dtype != RAD_I8 || yd.dtype != RAD_BF16) return no("not an int8 activation and a bf16 output");
    if (ad.rank < 2 || ad.shape[ad.rank - 1] != s.K_r) return no("its activation is not a [rows, K] buffer");
    if (yd.rank < 2 || yd.shape[yd.rank - 1] != s.N_r) return no("its output is not a [rows, N] buffer");
    if (activation_grid(P, reads) != gv) return no("its activation is not scaled at its GEMM's group");
    for (size_t i = 1; i < reads.size(); ++i) {
        const RadBufDecl& sd = P.buffers[reads[i]].decl;
        if (sd.dtype == RAD_F32 && (sd.rank < 2 || sd.shape[sd.rank - 1] * gv != s.K_r))
            return no("its activation scale is not a [rows, K / group] buffer");
    }
    *group = gv;
    return true;
}

bool i8_gemm_declare(Builder& b, uint32_t gemm, int64_t N, int64_t K, int64_t m_lo, int64_t m_hi,
                     I8Gemm* out, std::string* why) {
    Program& P = b.program();
    auto no = [&](const std::string& w) { *why = w; return false; };
    *out = I8Gemm{};
    /* Copied out: decl_op below appends to P.ops. */
    const OpInfo& g = P.ops[gemm];
    const int ob = opd_index(g, "b"), obs = opd_index(g, "b_scale");
    for (size_t i = 0; i < g.weights.size() && i < g.weight_opd.size(); ++i) {
        if (g.weight_opd[i] == ob) out->base[0] = g.weights[i];
        else if (g.weight_opd[i] == obs) out->base[1] = g.weights[i];
    }
    if (!out->base[0] || !out->base[1]) return no("its weight has no b / b_scale");
    I8Form f[2];
    for (int i = 0; i < 2; ++i)
        if (!form_of(P.weights[out->base[i]], i, &f[i])) return no("its weight is neither int8 nor an IQR form");
    out->grid = i8_grid(f[0].enc);
    long long gv = 0;
    if (out->grid == I8Grid::None || !g.base.get_i("group", &gv) || K % gv) return no("its K is not a whole number of scale groups");
    Geometry gg = g.base;
    gg.set_i("N", N);
    gg.set_i("K", K);
    std::vector<RadParam> gp;
    for (int i = 0; i < gg.n_params(); ++i) {
        const RadParam& q = gg.params()[i];
        if (!std::strcmp(q.key, "split_n") || !std::strcmp(q.key, "w_rb") || !std::strcmp(q.key, "M")) continue;
        gp.push_back(q);
    }
    gp.push_back(RAD_RANGE("M", m_lo, m_hi));
    const rad_op dg = b.decl_op_detached("gemm_nt_q", gp.data(), (int)gp.size());
    if (!dg || !b.op_resolved(dg))
        return no(fmt("no kernel resolves its int8 GEMM at N %lld, K %lld", (long long)N, (long long)K));
    P.ops[dg].anchor = (int32_t)gemm;
    const std::vector<const Resolved*> rs = resolved_rows(P, dg);
    if (rs.empty()) return no("its int8 GEMM has no resolved row");
    const int opd[2] = { opd_index(P.ops[dg], "b"), opd_index(P.ops[dg], "b_scale") };
    for (int i = 0; i < 2; ++i) {
        RadTensor pt[RAD_ENC_MAX_PLANES];
        if (!planes_for(f[i], N, K, pt)) return no("its weight's planes do not reshape");
        std::string tag;
        for (const Resolved* r : rs) {
            const RadKernelInfo* ki = r->row->info;
            RadLayout L{};
            if (!ki->layout || !ki->relayout ||
                ki->layout(r->geom.params(), r->geom.n_params(), opd[i], &f[i].enc, f[i].sel, pt, f[i].n_sel, &L) != RAD_OK)
                return no(std::string("kernel ") + ki->name + " has no stored form for the matrix");
            if (L.align > 256) return no("the stored form wants more than 256-byte alignment");
            if (tag.empty()) { tag = L.tag ? L.tag : "?"; out->bytes[i] = L.bytes; }
            else if (tag != (L.tag ? L.tag : "?") || out->bytes[i] != L.bytes)
                return no("its GEMM's bands store the matrix differently");
        }
    }
    out->op = dg;
    return true;
}

int i8_gemm_store(const Program& P, uint32_t op, const rad_weight base[2], const int64_t bytes[2],
                  const float* d, int64_t N, int64_t K, std::vector<uint8_t> out[2], double* rel,
                  std::string* err) {
    const std::vector<const Resolved*> rs = resolved_rows(P, op);
    if (rs.empty()) { *err = "its int8 GEMM has no resolved row"; return RAD_E_STATE; }
    I8Form f[2];
    for (int k = 0; k < 2; ++k)
        if (!form_of(P.weights[base[k]], k, &f[k])) { *err = "its base weight is neither int8 nor an IQR form"; return RAD_E_STATE; }
    const I8Grid grid = i8_grid(f[0].enc);
    if (grid == I8Grid::None) { *err = "its base weight is not int8"; return RAD_E_STATE; }
    const int64_t g = grid == I8Grid::Iq8r256 ? kIq8r : kRow128;
    std::vector<int8_t> codes((size_t)(N * K));
    std::vector<uint8_t> scale((size_t)(N * (K / g) * (grid == I8Grid::Iq8r256 ? 1 : 2)));
    std::vector<uint16_t> scale2(grid == I8Grid::Iq8r256 ? (size_t)N : 0);
    const double e = i8_encode(grid, d, N, K, codes.data(), scale.data(), scale2.data());
    if (rel) *rel = e;
    const Resolved& r = *rs[0];
    const OpInfo& o = P.ops[op];
    const int opd[2] = { opd_index(o, "b"), opd_index(o, "b_scale") };
    for (int k = 0; k < 2; ++k) {
        const I8Form& wi = f[k];
        RadTensor pt[RAD_ENC_MAX_PLANES];
        if (!planes_for(wi, N, K, pt)) { *err = "its weight's planes do not reshape"; return RAD_E_STATE; }
        for (int q = 0; q < wi.n_sel; ++q) {
            const char* role = wi.enc.plane[wi.sel[q]].role;
            pt[q].data = !std::strcmp(role, "codes")     ? (void*)codes.data()
                       : !std::strcmp(role, "scale")     ? (void*)scale.data()
                       : !std::strcmp(role, "scale.1")   ? (void*)scale2.data()
                                                         : nullptr;
            if (!pt[q].data) { *err = std::string("its weight has a plane '") + role + "' the encoder does not write"; return RAD_E_STATE; }
        }
        out[k].assign((size_t)bytes[k], 0);
        const int rc = r.row->info->relayout(r.geom.params(), r.geom.n_params(), opd[k], &wi.enc, wi.sel, pt,
                                             wi.n_sel, out[k].data(), bytes[k]);
        if (rc != RAD_OK) { *err = fmt("the relayout of its plane %d failed: %s", k, rad_strerror(rc)); return rc; }
    }
    return RAD_OK;
}

}  /* namespace lora */
}  /* namespace rad */
