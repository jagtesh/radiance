/* lora/gemm.cpp -- see gemm.h (krea2_lora_gemm). */
#include "gemm.h"
#include "declare.h"
#include "int8.h"
#include "util/simd.h"
#include "build/rad_build.h"
#include "rad_device.h"
#include "rad_encoding.h"
#include "rad_internal.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace rad::lora {
namespace {

constexpr int64_t kBlk = 128;   /* the fp8 row's scale tile, and its N and K step */

std::vector<const Resolved*> resolved_rows(const Program& P, uint32_t op) {
    std::vector<const Resolved*> v;
    if (op == 0 || op >= P.ops.size()) return v;
    for (const Band& bd : P.ops[op].bands) {
        const Resolved& r = bd.dom[RAD_DOMAIN_DEVICE] ? bd.dom[RAD_DOMAIN_DEVICE] : bd.dom[RAD_DOMAIN_HOST];
        if (r) v.push_back(&r);
    }
    return v;
}

rad_buf persist(Builder& b, const std::string& name, uint32_t dt, int64_t n) {
    RadBufDecl d{};
    d.dtype = dt;
    d.rank = 1;
    d.shape[0] = n;
    d.domain = RAD_DOMAIN_DEVICE;
    d.kind = RAD_BUF_PERSIST;
    return b.decl_buffer(name.c_str(), &d);
}

/* A's planes as the fp8 row's layout hook sees them: codes [Rp, K] e4m3, scale [Rp/128, K/128]. */
void a_planes(int64_t Rp, int64_t K, RadTensor* codes, RadTensor* scale) {
    *codes = RadTensor{};
    codes->dtype = RAD_F8E4M3; codes->rank = 2;
    codes->shape[0] = Rp; codes->shape[1] = K; codes->stride[0] = K; codes->stride[1] = 1;
    *scale = RadTensor{};
    scale->dtype = RAD_BF16; scale->rank = 2;
    scale->shape[0] = Rp / kBlk; scale->shape[1] = K / kBlk;
    scale->stride[0] = K / kBlk; scale->stride[1] = 1;
}

/* f32 -> bf16 rounding up in magnitude, so a tile's scale never makes its largest value pass 448. */
uint16_t bf16_up(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if (u & 0xffffu) u += 0x10000u;
    return (uint16_t)(u >> 16);
}

}  /* namespace */

bool krea2_lora_gemm_fits(Builder& b, const LoraConfig& cfg, const std::vector<Site>& sites,
                          int32_t pool, std::string* why) {
    Program& P = b.program();
    auto no = [&](const std::string& w) { *why = w; return false; };
    if (!cfg.fast) return no("--lora-fast is off");
    if (P.ctx.world_size != 1) return no("the model is split over ranks");
    int n = 0;
    for (const Site& s : sites) {
        if (s.pool != pool) continue;
        ++n;
        if (s.gemm == 0 || s.gemm >= P.ops.size() || !b.op_resolved(s.gemm)) return no("a GEMM did not resolve");
        const OpInfo& g = P.ops[s.gemm];
        const char* dt = g.base.get_s("dtype");
        long long pv = 0;
        if (g.op != "gemm_nt_q" || !dt || std::strcmp(dt, "mxfp4a8") || g.ranged_key != "M")
            return no("its GEMM is not gemm_nt_q at mxfp4a8");
        if (g.base.get_i("pb1", &pv) || g.base.get_i("pb2", &pv)) return no("its MXFP4 weight is rotated");
        const std::vector<rad_buf> reads = b.op_read_set(s.gemm), writes = b.op_write_set(s.gemm);
        if (reads.empty() || writes.empty()) return no("its GEMM declared no read or write set");
        const RadBufDecl& ad = P.buffers[reads[0]].decl;
        const RadBufDecl& yd = P.buffers[writes[0]].decl;
        if (ad.dtype != RAD_F8E4M3 || yd.dtype != RAD_BF16) return no("not an e4m3 activation and a bf16 output");
        if (ad.rank < 2 || ad.shape[ad.rank - 1] != s.K_r) return no("its activation is not a [rows, K] buffer");
        if (yd.rank < 2 || yd.shape[yd.rank - 1] != s.N_r) return no("its output is not a [rows, N] buffer");
        if (activation_grid(P, reads) != kBlk) return no("its activation is not scaled per (row, 128)");
        if (s.K_r % kBlk || s.N_r < 128) return no("its K is not a multiple of 128");
    }
    return n > 0 || no("no site");
}

bool krea2_lora_gemm_declare(Builder& b, LoraPool* lp, int64_t rows, std::string* why) {
    Program& P = b.program();
    auto no = [&](const std::string& w) { *why = w; return false; };
    const int64_t Rp = (lp->R + kBlk - 1) / kBlk * kBlk;
    rows = std::max<int64_t>(1, rows);
    const RadParam sp[5] = { RAD_RANGE("M", 1, rows), RAD_INT("N", Rp), RAD_INT("K", lp->K),
                             RAD_INT("group", kBlk), RAD_STR("dtype", "fp8a8") };
    const rad_op sh = b.decl_op_detached("gemm_nt_q", sp, 5);
    if (!sh || !b.op_resolved(sh)) return no(fmt("no row serves its fp8 shrink (N %lld, K %lld)", (long long)Rp, (long long)lp->K));
    const RadParam ep[4] = { RAD_RANGE("M", 1, rows), RAD_INT("N", lp->N), RAD_INT("K", Rp), RAD_STR("dtype", "bf16") };
    const rad_op ex = b.decl_op_detached("gemm_nt", ep, 4);
    if (!ex || !b.op_resolved(ex)) return no(fmt("no row serves its bf16 expand (N %lld, K %lld)", (long long)lp->N, (long long)Rp));
    const RadParam ap[3] = { RAD_RANGE("M", 1, rows), RAD_INT("n", lp->N), RAD_STR("dtype", "bf16") };
    const rad_op ad = b.decl_op_detached("add", ap, 3);
    if (!ad || !b.op_resolved(ad)) return no("no row serves its add");

    /* Every band of the shrink must store A alike (one copy a slot serves them all); the expand
     * must read B as it lies. */
    const RadEncoding enc = rad_enc_affine(RAD_F8E4M3, RAD_BF16, kBlk, kBlk);
    const int ob = opd_index(P.ops[sh], "b"), obs = opd_index(P.ops[sh], "b_scale");
    if (ob < 0 || obs < 0) return no("the shrink's schema has no b / b_scale");
    RadTensor pc, ps;
    a_planes(Rp, lp->K, &pc, &ps);
    int64_t bytes = -1;
    std::string tag;
    for (const Resolved* r : resolved_rows(P, sh)) {
        const RadKernelInfo* ki = r->row->info;
        const int sel0[1] = { 0 }, sel1[1] = { 1 };
        RadLayout L{};
        int rc = ki->layout ? ki->layout(r->geom.params(), r->geom.n_params(), ob, &enc, sel0, &pc, 1, &L) : RAD_E_UNSUPPORTED;
        int64_t got = 0;
        std::string t;
        if (rc == RAD_OK && ki->relayout && L.align <= 256) { got = L.bytes; t = L.tag ? L.tag : "?"; }
        else if (rc == RAD_E_UNSUPPORTED) { got = Rp * lp->K; t = "canonical"; }
        else return no(std::string("row ") + ki->name + " has no stored form for A");
        RadLayout Ls{};
        const int rs = ki->layout ? ki->layout(r->geom.params(), r->geom.n_params(), obs, &enc, sel1, &ps, 1, &Ls) : RAD_E_UNSUPPORTED;
        if (rs != RAD_E_UNSUPPORTED) return no(std::string("row ") + ki->name + " relays out A's scale");
        if (bytes < 0) { bytes = got; tag = t; }
        else if (bytes != got || tag != t) return no("the shrink's bands store A differently");
    }
    for (const Resolved* r : resolved_rows(P, ex))
        if (r->row->info->layout) return no(std::string("row ") + r->row->info->name + " relays out B");
    if (bytes <= 0) return no("the shrink has no resolved row");

    lp->gemm = true;
    lp->Rp = Rp;
    lp->g_op = sh; lp->g_ex = ex; lp->g_ad = ad;
    lp->g_a_bytes = bytes;
    lp->g_a  = persist(b, "lora." + lp->weight + ".g_a", RAD_U8, lp->S * lp->g_a_stride());
    lp->g_as = persist(b, "lora." + lp->weight + ".g_as", RAD_BF16, lp->S * (Rp / kBlk) * (lp->K / kBlk));
    lp->g_b  = persist(b, "lora." + lp->weight + ".g_b", RAD_BF16, lp->S * lp->N * Rp);
    if (!lp->g_a || !lp->g_as || !lp->g_b) return no("cannot declare its slot buffers");
    P.lora_gt_width = std::max(P.lora_gt_width, Rp);
    P.lora_gz_width = std::max(P.lora_gz_width, lp->N);
    return true;
}

bool krea2_lora_gemm_i8_fits(Builder& b, const LoraConfig& cfg, const std::vector<Site>& sites,
                             int32_t pool, uint32_t* gemm, std::string* why) {
    auto no = [&](const std::string& w) { *why = w; return false; };
    if (!cfg.fast) return no("--lora-fast is off");
    int64_t group = 0;
    *gemm = 0;
    for (const Site& s : sites) {
        if (s.pool != pool) continue;
        int64_t g = 0;
        if (!i8_site(b, s, &g, why)) return false;
        if (group && g != group) return no("its GEMMs read the activation at two scale groups");
        if (s.N_r < 128) return no("its N is under 128");
        group = g;
        if (!*gemm) *gemm = s.gemm;
    }
    return *gemm != 0 || no("no site");
}

bool krea2_lora_gemm_i8_declare(Builder& b, LoraPool* lp, uint32_t gemm, int64_t rows, std::string* why) {
    Program& P = b.program();
    auto no = [&](const std::string& w) { *why = w; return false; };
    const int64_t Rp = (lp->R + kBlk - 1) / kBlk * kBlk;
    rows = std::max<int64_t>(1, rows);
    long long group = 0;
    P.ops[gemm].base.get_i("group", &group);
    I8Gemm ig;
    if (!i8_gemm_declare(b, gemm, Rp, lp->K, 1, rows, &ig, why)) return false;
    const RadParam ep[4] = { RAD_RANGE("M", 1, rows), RAD_INT("N", lp->N), RAD_INT("K", Rp), RAD_STR("dtype", "bf16") };
    const rad_op ex = b.decl_op_detached("gemm_nt", ep, 4);
    if (!ex || !b.op_resolved(ex)) return no(fmt("no row serves its bf16 expand (N %lld, K %lld)", (long long)lp->N, (long long)Rp));
    const RadParam ap[3] = { RAD_RANGE("M", 1, rows), RAD_INT("n", lp->N), RAD_STR("dtype", "bf16") };
    const rad_op ad = b.decl_op_detached("add", ap, 3);
    if (!ad || !b.op_resolved(ad)) return no("no row serves its add");
    for (const Resolved* r : resolved_rows(P, ex))
        if (r->row->info->layout) return no(std::string("row ") + r->row->info->name + " relays out B");

    lp->gemm = true;
    lp->Rp = Rp;
    lp->g_op = ig.op; lp->g_ex = ex; lp->g_ad = ad;
    lp->g_group = group;
    lp->g_base[0] = ig.base[0]; lp->g_base[1] = ig.base[1];
    lp->g_a_bytes = ig.bytes[0];
    lp->g_as_bytes = ig.bytes[1];
    lp->g_a  = persist(b, "lora." + lp->weight + ".g_a", RAD_U8, lp->S * lp->g_a_stride());
    lp->g_as = persist(b, "lora." + lp->weight + ".g_as", RAD_U8, lp->S * lp->g_as_slot());
    lp->g_b  = persist(b, "lora." + lp->weight + ".g_b", RAD_BF16, lp->S * lp->N * Rp);
    if (!lp->g_a || !lp->g_as || !lp->g_b) return no("cannot declare its slot buffers");
    P.lora_gt_width = std::max(P.lora_gt_width, Rp);
    P.lora_gz_width = std::max(P.lora_gz_width, lp->N);
    return true;
}

namespace {

/* B times its row's scale, bf16 [N, Rp], columns past r zero. */
void scaled_b(const LoraPool& lp, const PackedSite& ps, int64_t r, uint16_t* bp) {
    for (int64_t y = 0; y < lp.N; ++y) {
        const float sc = ps.scale[(size_t)y];
        if (sc == 0.0f) continue;
        simd::bf16_scale_bf16(&ps.b[(size_t)(y * lp.R)], bp + y * lp.Rp, r, sc);
    }
}

/* krea2_lora_gemm_pack at a rotated int8 site: A as int8 at the weight's grid. */
int pack_i8(const Program& P, const LoraPool& lp, const PackedSite& ps, std::vector<uint8_t> out[3],
            std::string* err) {
    const int64_t Rp = lp.Rp, K = lp.K, N = lp.N, R = lp.R;
    out[2].assign((size_t)(N * Rp * 2), 0);
    if (ps.empty) {
        out[0].assign((size_t)lp.g_a_bytes, 0);
        out[1].assign((size_t)lp.g_as_bytes, 0);
        return RAD_OK;
    }
    if ((int64_t)ps.a.size() != R * K || (int64_t)ps.b.size() != N * R || (int64_t)ps.scale.size() != N) {
        *err = "pool '" + lp.weight + "' was packed for another geometry";
        return RAD_E_STATE;
    }
    const int64_t r = ps.r_used > 0 && ps.r_used < R ? ps.r_used : R;
    std::vector<float> af((size_t)(Rp * K), 0.0f);
    simd::to_f32(RAD_BF16, ps.a.data(), af.data(), r * K);
    const int64_t bytes[2] = { lp.g_a_bytes, lp.g_as_bytes };
    const int rc = i8_gemm_store(P, lp.g_op, lp.g_base, bytes, af.data(), Rp, K, out, nullptr, err);
    if (rc != RAD_OK) {
        *err = "the int8 A of '" + lp.weight + "': " + *err;
        return rc;
    }
    scaled_b(lp, ps, r, (uint16_t*)out[2].data());
    return RAD_OK;
}

}  /* namespace */

int krea2_lora_gemm_pack(const Program& P, const LoraPool& lp, const PackedSite& ps,
                         std::vector<uint8_t> out[3], std::string* err) {
    if (lp.g_group > 0) return pack_i8(P, lp, ps, out, err);
    const int64_t Rp = lp.Rp, K = lp.K, N = lp.N, R = lp.R;
    const int64_t sk = K / kBlk, sr = Rp / kBlk;
    out[0].assign((size_t)lp.g_a_bytes, 0);
    out[1].assign((size_t)(sr * sk * 2), 0);
    out[2].assign((size_t)(N * Rp * 2), 0);
    if (ps.empty) return RAD_OK;   /* zeros, not what the slot held: a zero scale times a stale NaN is a NaN */
    if ((int64_t)ps.a.size() != R * K || (int64_t)ps.b.size() != N * R || (int64_t)ps.scale.size() != N) {
        *err = "pool '" + lp.weight + "' was packed for another geometry";
        return RAD_E_STATE;
    }
    const int64_t r = ps.r_used > 0 && ps.r_used < R ? ps.r_used : R;
    /* A: e4m3 codes with a bf16 scale per 128 x 128 tile, the scale the tile's largest |a| / 448
     * rounded up. Rows past r are zero. */
    std::vector<float> af((size_t)(r * K));
    simd::to_f32(RAD_BF16, ps.a.data(), af.data(), r * K);
    std::vector<uint8_t> codes((size_t)(Rp * K), 0);
    for (int64_t ti = 0; ti * kBlk < r; ++ti)
        for (int64_t tk = 0; tk < sk; ++tk) {
            const int64_t i1 = std::min(r, (ti + 1) * kBlk);
            float amax = 0.0f;
            for (int64_t i = ti * kBlk; i < i1; ++i)
                amax = std::max(amax, simd::absmax_f32(&af[(size_t)(i * K + tk * kBlk)], kBlk));
            if (!(amax > 0.0f) || !std::isfinite(amax)) continue;
            const uint16_t sb = bf16_up(amax / 448.0f);
            std::memcpy(&out[1][(size_t)((ti * sk + tk) * 2)], &sb, 2);
            const float inv = 1.0f / rad_bf16_to_f32(sb);
            for (int64_t i = ti * kBlk; i < i1; ++i)
                simd::f32_to_e4m3(&af[(size_t)(i * K + tk * kBlk)], &codes[(size_t)(i * K + tk * kBlk)], kBlk, inv);
        }
    const std::vector<const Resolved*> rs = resolved_rows(P, lp.g_op);
    if (rs.empty()) { *err = "the shrink of '" + lp.weight + "' has no resolved row"; return RAD_E_STATE; }
    const RadKernelInfo* ki = rs[0]->row->info;
    const RadEncoding enc = rad_enc_affine(RAD_F8E4M3, RAD_BF16, kBlk, kBlk);
    RadTensor pc, pss;
    a_planes(Rp, K, &pc, &pss);
    pc.data = codes.data();
    const int sel0[1] = { 0 };
    const int ob = opd_index(P.ops[lp.g_op], "b");
    RadLayout L{};
    if (ki->layout && ki->layout(rs[0]->geom.params(), rs[0]->geom.n_params(), ob, &enc, sel0, &pc, 1, &L) == RAD_OK) {
        const int rc = ki->relayout(rs[0]->geom.params(), rs[0]->geom.n_params(), ob, &enc, sel0, &pc, 1,
                                    out[0].data(), lp.g_a_bytes);
        if (rc != RAD_OK) { *err = fmt("the relayout of '%s''s A failed: %s", lp.weight.c_str(), rad_strerror(rc)); return rc; }
    } else {
        std::memcpy(out[0].data(), codes.data(), (size_t)std::min<int64_t>(lp.g_a_bytes, Rp * K));
    }
    /* B times its row's scale, bf16 [N, Rp], columns past r zero. */
    uint16_t* bp = (uint16_t*)out[2].data();
    for (int64_t y = 0; y < N; ++y) {
        const float sc = ps.scale[(size_t)y];
        if (sc == 0.0f) continue;
        simd::bf16_scale_bf16(&ps.b[(size_t)(y * R)], bp + y * Rp, r, sc);
    }
    return RAD_OK;
}

int krea2_lora_gemm_upload(const Program& P, const LoraPool& lp, const std::vector<uint8_t> in[3], int slot,
                           RadStream stream, std::string* err) {
    char* da = (char*)P.buffers[lp.g_a].ptr;
    char* ds = (char*)P.buffers[lp.g_as].ptr;
    char* db = (char*)P.buffers[lp.g_b].ptr;
    if (!da || !ds || !db) { *err = "the krea2_lora_gemm buffers of '" + lp.weight + "' have no address"; return RAD_E_STATE; }
    da += (int64_t)slot * lp.g_a_stride();
    ds += (int64_t)slot * (int64_t)in[1].size();
    db += (int64_t)slot * (int64_t)in[2].size();
    if (rad_memcpy_async(da, in[0].data(), (int64_t)in[0].size(), stream) < 0 ||
        rad_memcpy_async(ds, in[1].data(), (int64_t)in[1].size(), stream) < 0 ||
        rad_memcpy_async(db, in[2].data(), (int64_t)in[2].size(), stream) < 0)
        return RAD_E_DEVICE;
    return RAD_OK;
}

}  /* namespace rad::lora */
