/* Full-factor LoKr for generators. A request's low-rank adapters still use the ordinary pools. A
 * full Kronecker delta is kept separately as W1[A,B], W2[C,E]:
 *
 *   U[m,j,c] = sum_e X[m,j*E+e] W2[c,e]
 *   Y[m,i*C+c] += sum_j strength*W1[i,j] U[m,j,c]
 *
 * U is X viewed as [B*M, E] times W2^T: one ordinary GEMM over a reshaped activation.
 * Two ways run it:
 *
 *   krea2_lokr_mx (--lora-fast, on by default) -- the site's own MXFP4 GEMM kernel, declared
 *     again with N = C, K = E and M = B * rows, over the activation's codes and scales viewed as
 *     [B * rows, E], with W2 encoded to OCP-MXFP4 when the stack loads (mxfp4.h) and laid out by
 *     that kernel's relayout hook. U lands in bf16 (Program::lokr_z) and lokr_mix applies W1.
 *     TUNED FOR KREA2: a 4 x 4 W1 (so U is a quarter of the base GEMM's work), e4m3 activations
 *     scaled per (row, 128) whose groups E divides, MXFP4 trunk GEMMs whose activation buffer is
 *     exactly [rows, K]. A model whose LoKr modules do not fit those shapes -- another W1 split,
 *     per-row activation scales, a bf16 or fp8 trunk -- takes the exact path below, and its LoRAs
 *     may want a layout of their own. W2 loses MXFP4's rounding (a few percent of the delta's
 *     energy), so this is not libref's answer; --lora-fast off is.
 *   krea2_lokr_i8 (--lora-fast) -- the same at a rotated int8 site (gemm_nt_q at i8a8h, Krea2's
 *     int8 containers): the site's int8 GEMM declared again with N = G C, K = G E and M = B / G *
 *     rows, over the activation's int8 codes of the rotated row and their f32 scales per (row,
 *     group) viewed as [B / G * rows, G E], with W2 in the weight's basis (W2 H_N / N, repeated G
 *     times down a block diagonal as the exact path does, G over lcm(fwht, group) so a slice is
 *     whole scale groups) encoded as int8 at the weight's own grid when the stack loads (int8.h)
 *     and laid out by that kernel's relayout hook. W2 loses int8's rounding (about 5e-5 of its
 *     energy, tests/lora_int8_test.cpp), so this is not libref's answer either.
 *   exact -- W2 kept in bf16 and U computed by lora_shrink_offset, one launch per W1 column at its
 *     own scale-group origin (the scalar rows: slow at Krea2's sizes, ~5x the denoise). At a site
 *     stored in the fwhtN basis W2 is kept as W2 H_N / N, which needs E to be whole N-blocks; an E
 *     that is not (Krea2's text fusion down projection, 1728) runs G = lcm(E, N) / E W1 columns a
 *     launch against W2 repeated down a block diagonal (LokrPool::G): G times the factor's
 *     multiply-adds and G^2 times its bytes, exact.
 *
 * Inventory happens before arena planning, so every resident factor and the shared scratch are
 * budgeted. Only a complete unsharded source module is admitted; fused checkpoint weights keep each
 * source's y offset. Unsupported shapes never silently fall back to rank truncation. The Krea
 * realism adapter stores BF16 W2; a different storage precision is refused rather than narrowed
 * during loading.
 */
#include "lokr.h"
#include "declare.h"
#include "int8.h"
#include "mxfp4.h"
#include "util/simd.h"
#include "build/rad_build.h"
#include "rad_internal.h"
#include "rad_device.h"
#include "rad_plugin.h"
#include <filesystem>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <numeric>
#include <thread>

namespace rad::lora {
namespace {
std::string canonical(const std::string& s) {
    std::error_code ec;
    const auto p = std::filesystem::weakly_canonical(s, ec);
    return ec ? s : p.string();
}
rad_buf persist(Builder& b, const std::string& name, uint32_t dt, std::initializer_list<int64_t> sh) {
    RadBufDecl d{};
    d.dtype = dt;
    d.rank = sh.size();
    d.domain = RAD_DOMAIN_DEVICE;
    d.kind = RAD_BUF_PERSIST;
    std::copy(sh.begin(), sh.end(), d.shape);
    return b.decl_buffer(name.c_str(), &d);
}
int fail(std::string* e, const std::string& s) { *e = s; return RAD_E_UNSUPPORTED; }

/* krea2_lokr_mx: the rows krea2's MXFP4 GEMM runs a launch at (U is [B * kMxRows, C] bf16 a lane).
 * 1024 base rows are 4096 GEMM rows at Krea2's B = 4, past the tiled row's knee. */
constexpr int64_t kMxRows = 1024;

/* The resolved row of each band of `op` (device, else host): what the planes are laid out for. */
std::vector<const Resolved*> resolved_rows(const Program& P, uint32_t op) {
    std::vector<const Resolved*> v;
    if (op == 0 || op >= P.ops.size()) return v;
    for (const Band& bd : P.ops[op].bands) {
        const Resolved& r = bd.dom[RAD_DOMAIN_DEVICE] ? bd.dom[RAD_DOMAIN_DEVICE] : bd.dom[RAD_DOMAIN_HOST];
        if (r) v.push_back(&r);
    }
    return v;
}

/* This module's W2 [C, E] in place of the base weight's selected planes: the codes [C, E], the
 * E8M0 exponents [C, E / 32]. */
bool mx_planes(const WeightInfo& w, int64_t C, int64_t E, RadTensor* pt) {
    weight_planes(w, pt);
    for (int k = 0; k < w.n_sel; ++k) {
        const uint32_t dt = pt[k].dtype;
        if (dt == RAD_FP4E2M1) pt[k].shape[1] = E;
        else if (dt == RAD_E8M0) pt[k].shape[1] = E / 32;
        else return false;
        pt[k].shape[0] = C;
        pt[k].stride[0] = pt[k].shape[1];
    }
    return w.n_sel > 0;
}

/* Does this LoKr module at this site fit krea2_lokr_mx? If so, its GEMM and planes are declared
 * and `lp` says so; otherwise `why` says what does not fit and nothing is declared. */
bool declare_mx(Builder& b, const LoraConfig& cfg, const Site& s, LokrPool* lp, std::string* why) {
    Program& P = b.program();
    auto no = [&](const std::string& w) { *why = w; return false; };
    if (!cfg.fast) return no("--lora-fast is off");
    if (P.ctx.world_size != 1) return no("the model is split over ranks");
    if (s.gemm == 0 || s.gemm >= P.ops.size() || !b.op_resolved(s.gemm)) return no("its GEMM did not resolve");
    /* Copied out: decl_op below appends to P.ops. */
    const OpInfo& g = P.ops[s.gemm];
    const char* dt = g.base.get_s("dtype");
    long long pv = 0;
    if (g.op != "gemm_nt_q" || !dt || std::strcmp(dt, "mxfp4a8") || g.ranged_key != "M")
        return no("its GEMM is not gemm_nt_q at mxfp4a8");
    if (g.base.get_i("pb1", &pv) || g.base.get_i("pb2", &pv)) return no("its MXFP4 weight is rotated (ParoQuant)");
    const int oa = lora::opd_index(g, "a"), oas = lora::opd_index(g, "a_scale"), ob = lora::opd_index(g, "b"),
              obs = lora::opd_index(g, "b_scale"), obr = lora::opd_index(g, "b_ref"), oy = lora::opd_index(g, "y");
    if (oa < 0 || oas < 0 || ob < 0 || obs < 0 || obr < 0 || oy < 0) return no("its GEMM's schema lacks an operand");
    rad_weight w[3] = { 0, 0, 0 };
    for (size_t i = 0; i < g.weights.size() && i < g.weight_opd.size(); ++i) {
        if (g.weight_opd[i] == ob) w[0] = g.weights[i];
        else if (g.weight_opd[i] == obs) w[1] = g.weights[i];
        else if (g.weight_opd[i] == obr) w[2] = g.weights[i];
    }
    if (!w[0] || !w[1] || !w[2]) return no("its weight has no b / b_scale / b_ref");
    const std::vector<rad_buf> reads = b.op_read_set(s.gemm), writes = b.op_write_set(s.gemm);
    if (reads.empty() || writes.empty()) return no("its GEMM declared no read or write set");
    const RadBufDecl& ad = P.buffers[reads[0]].decl;
    const RadBufDecl& yd = P.buffers[writes[0]].decl;
    if (ad.dtype != RAD_F8E4M3 || yd.dtype != RAD_BF16) return no("not an e4m3 activation and a bf16 output");
    const int64_t K = lp->B * lp->E;
    /* The reshape views the activation's rows as B rows of E each: the buffer must be [rows, K]. */
    if (ad.rank < 2 || ad.shape[ad.rank - 1] != K) return no("its activation is not a [rows, K] buffer");
    const int64_t grid = lora::activation_grid(P, reads);
    if (grid <= 0 || grid >= K) return no("its activation is not scaled per (row, group)");
    for (size_t i = 1; i < reads.size(); ++i) {
        const RadBufDecl& sd = P.buffers[reads[i]].decl;
        if (sd.dtype == RAD_F32 && (sd.rank < 2 || sd.shape[sd.rank - 1] * grid != K))
            return no("its activation scale is not a [rows, K / group] buffer");
    }
    if (lp->E % grid) return no("W2's width is not a whole number of activation scale groups");
    if (lp->E % 64 || lp->C % 16) return no("W2's shape is not one the MXFP4 kernels take");

    Geometry gg = g.base;
    gg.set_i("N", lp->C);
    gg.set_i("K", lp->E);
    std::vector<RadParam> gp;
    for (int i = 0; i < gg.n_params(); ++i) {
        const RadParam& q = gg.params()[i];
        if (!std::strcmp(q.key, "split_n") || !std::strcmp(q.key, "w_rb") || !std::strcmp(q.key, "M")) continue;
        gp.push_back(q);
    }
    const int64_t rows = std::max<int64_t>(1, P.lokr_z_rows);
    gp.push_back(RAD_RANGE("M", lp->B, lp->B * rows));
    const uint32_t anchor = s.gemm;
    const rad_op dg = b.decl_op_detached("gemm_nt_q", gp.data(), (int)gp.size());
    if (!dg || !b.op_resolved(dg)) return no("no kernel resolves its MXFP4 GEMM at N " + std::to_string(lp->C) +
                                             ", K " + std::to_string(lp->E));
    P.ops[dg].anchor = (int32_t)anchor;
    const std::vector<const Resolved*> rs = resolved_rows(P, dg);
    if (rs.empty()) return no("its MXFP4 GEMM has no resolved row");
    /* Every band must store the planes alike: one copy a slot serves them all. */
    const int opd[3] = { ob, obs, obr };
    int64_t bytes[3] = { 0, 0, 0 };
    for (int i = 0; i < 3; ++i) {
        const WeightInfo& wi = P.weights[w[i]];
        RadTensor pt[RAD_ENC_MAX_PLANES];
        if (!wi.enc_known || !mx_planes(wi, lp->C, lp->E, pt)) return no("its weight is not an MXFP4 [N, K] weight");
        std::string tag;
        for (const Resolved* r : rs) {
            const RadKernelInfo* ki = r->row->info;
            RadLayout L{};
            if (!ki->layout || !ki->relayout ||
                ki->layout(r->geom.params(), r->geom.n_params(), opd[i], &wi.enc, wi.sel, pt, wi.n_sel, &L) != RAD_OK)
                return no(std::string("kernel ") + ki->name + " has no stored form for W2");
            if (L.align > 256) return no("the stored form wants more than 256-byte alignment");
            if (tag.empty()) { tag = L.tag ? L.tag : "?"; bytes[i] = L.bytes; }
            else if (tag != (L.tag ? L.tag : "?") || bytes[i] != L.bytes)
                return no("its GEMM's bands store W2 differently");
        }
    }
    lp->mx = true;
    lp->mx_gemm = dg;
    const int64_t S = (int64_t)lp->active.size();
    static const char* const part[3] = { "codes", "exp", "ref" };
    for (int i = 0; i < 3; ++i) {
        lp->mx_bytes[i] = bytes[i];
        lp->mx_base[i] = w[i];
        const int64_t stride = lp->mx_stride(i);
        lp->mx_plane[i] = persist(b, "lokr." + std::to_string(P.lokr_pools.size()) + ".mx." + part[i], RAD_U8, { S * stride });
        if (!lp->mx_plane[i]) return no("cannot declare its MXFP4 planes");
    }
    P.lokr_z_width = std::max(P.lokr_z_width, lp->B * lp->C);
    return true;
}

/* krea2_lokr_i8: does this LoKr module at this rotated int8 site fit? If so its GEMM and planes
 * are declared, lp->G set and `lp` says so; otherwise `why` says what does not fit and nothing is
 * declared. */
bool declare_i8(Builder& b, const LoraConfig& cfg, const Site& s, LokrPool* lp, std::string* why) {
    Program& P = b.program();
    auto no = [&](const std::string& w) { *why = w; return false; };
    if (!cfg.fast) return no("--lora-fast is off");
    int64_t group = 0;
    if (!i8_site(b, s, &group, why)) return false;
    if (lp->B * lp->E != s.K_r) return no("its activation is not B rows of W2's width");
    const int64_t G0 = lokr_group(lp->E, std::lcm(s.fwht, group));
    if (lp->B % G0) return no(fmt("W2 is %lld wide and W1's %lld columns do not group by %lld", (long long)lp->E,
                                  (long long)lp->B, (long long)G0));
    /* The smallest G first; where no row serves G C rows (at the 128 grid a 1728-row W2 at G 1,
     * which the 128-row tile does not cut), the next multiple of it that divides B: G copies of
     * W2 down the diagonal are the same product at any such G. */
    const int64_t rows = std::max<int64_t>(1, P.lokr_z_rows);
    int64_t G = G0, nq = 0;
    I8Gemm ig;
    for (;; G += G0) {
        if (G > lp->B) return false;
        if (lp->B % G) continue;
        nq = lp->B / G;
        if (i8_gemm_declare(b, s.gemm, G * lp->C, G * lp->E, nq, nq * rows, &ig, why)) break;
    }
    lp->i8 = true;
    lp->G = G;
    lp->mx_gemm = ig.op;
    const int64_t S = (int64_t)lp->active.size();
    static const char* const part[2] = { "codes", "scale" };
    for (int i = 0; i < 2; ++i) {
        lp->mx_bytes[i] = ig.bytes[i];
        lp->mx_base[i] = ig.base[i];
        lp->mx_plane[i] = persist(b, "lokr." + std::to_string(P.lokr_pools.size()) + ".i8." + part[i], RAD_U8,
                                  { S * lp->mx_stride(i) });
        if (!lp->mx_plane[i]) return no("cannot declare its int8 planes");
    }
    P.lokr_z_width = std::max(P.lokr_z_width, lp->B * lp->C);
    return true;
}
}  /* namespace */

int declare_full_lokr(Builder& b, const LoraConfig& cfg, const std::vector<Site>& sites,
                      int64_t rows, std::string* err) {
    Program& p = b.program();
    p.lokr_pools.clear();
    p.lokr_t = 0;
    p.lokr_width = 0;
    p.lokr_rows = std::min<int64_t>(256, rows);
    p.lokr_z = 0;
    p.lokr_z_width = 0;
    p.lokr_z_rows = std::min<int64_t>(kMxRows, rows);
    int64_t n_mx = 0, n_i8 = 0, n_exact = 0;
    std::map<std::string, int64_t> exact_why;
    std::set<std::string> paths;
    for (const auto& v : cfg.adapters) if (std::filesystem::is_regular_file(v.second)) paths.insert(canonical(v.second));
    if (!cfg.dir.empty()) {
        std::error_code ec;
        for (std::filesystem::recursive_directory_iterator it(cfg.dir, ec), end; !ec && it != end; it.increment(ec))
            if (it->is_regular_file() && it->path().extension() == ".safetensors") paths.insert(canonical(it->path().string()));
    }
    KeyMap km(p, sites);
    for (const auto& path : paths) {
        AdapterFile f; std::string why;
        if (f.open(path, &why) < 0) continue; // Other architectures' files may share the library.
        for (const auto& m : f.modules()) {
            if (m.kind != FileModule::LOKR || !m.t[0] || !m.t[3]) continue;
            for (const auto& target : km.resolve(m.key, &why)) {
                if (m.t[0]->shape.size() != 2 || m.t[3]->shape.size() != 2 || m.t[3]->dtype != RAD_BF16 ||
                    (m.t[0]->dtype != RAD_BF16 && m.t[0]->dtype != RAD_F16 && m.t[0]->dtype != RAD_F32))
                    return fail(err, path + ": exact full LoKr requires matrix factors and BF16 w2");
                const int64_t A=m.t[0]->shape[0], B=m.t[0]->shape[1], C=m.t[3]->shape[0], E=m.t[3]->shape[1];
                if (target.from_lo || target.from_hi || target.to_lo)
                    return fail(err, path + ": sliced LoKr aliases are unsupported");
                bool placed = false;
                std::set<int> pools;
                for (const auto& s : sites) for (const auto& part : s.parts) {
                    if (part.module != target.module || !pools.insert(s.pool).second) continue;
                    if (p.ctx.world_size != 1 || part.src_lo != 0 || part.src_hi != A*C || s.K_r != B*E)
                        return fail(err, path + ": full LoKr requires an unsharded complete module site");
                    if (s.g_parts > 0)
                        return fail(err, path + ": full LoKr at a weight under a givens (ParoQuant) "
                                    "transform is not supported; its W2 is not re-expressed in that basis");
                    /* U's activation columns [j*E, (j+1)*E) are rotated in blocks of fwht: W2
                     * meets them rotated the same way when E is whole blocks. Otherwise G
                     * adjacent column blocks, lcm(E, fwht) wide, run as one (LokrPool::G). */
                    const int64_t G = lokr_group(E, s.fwht);
                    if (G > 1 && B % G)
                        return fail(err, path + ": full LoKr factor W2 is " + std::to_string(E) +
                                    " wide, its site's weight is rotated in blocks of " +
                                    std::to_string(s.fwht) + " columns, and W1's " + std::to_string(B) +
                                    " columns do not group by " + std::to_string(G));
                    LokrPool lp; lp.path=path; lp.key=m.key; lp.module=target.module; lp.lora_pool=s.pool;
                    lp.A=A; lp.B=B; lp.C=C; lp.E=E; lp.y_col=part.y_col; lp.fwht=s.fwht; lp.G=G; lp.active.assign(cfg.slots(), 0);
                    const std::string stem="lokr."+std::to_string(p.lokr_pools.size());
                    lp.w1=persist(b,stem+".w1",RAD_F32,{cfg.slots(),A,B});
                    if (!lp.w1) return fail(err,"cannot declare full LoKr factors");
                    std::string mx_why = "W2's width does not tile its weight's rotation block";
                    if (G == 1 && declare_mx(b, cfg, s, &lp, &mx_why)) {
                        ++n_mx;
                    } else if (i8_gemm_at(p, s.gemm) && declare_i8(b, cfg, s, &lp, &mx_why)) {
                        ++n_i8;
                    } else {
                        ++exact_why[mx_why];
                        ++n_exact;
                        lp.w2=persist(b,stem+".w2",RAD_BF16,{cfg.slots(),lp.w2_rows(),lp.w2_cols()});
                        if (!lp.w2) return fail(err,"cannot declare full LoKr factors");
                        p.lokr_width=std::max(p.lokr_width,B*C);
                    }
                    p.lokr_pools.push_back(std::move(lp)); placed=true;
                }
                if (!placed) return fail(err,path+": full LoKr module has no complete resolved site: "+target.module);
            }
        }
    }
    if (!p.lokr_pools.empty()) {
        int64_t exact_bytes = 0, mx_bytes = 0, i8_bytes = 0;
        for (const auto& lp : p.lokr_pools) {
            if (lp.mx) for (int i = 0; i < 3; ++i) mx_bytes += cfg.slots() * lp.mx_stride(i);
            else if (lp.i8) for (int i = 0; i < 2; ++i) i8_bytes += cfg.slots() * lp.mx_stride(i);
            else exact_bytes += cfg.slots() * 2 * lp.w2_rows() * lp.w2_cols();
        }
        std::string why;
        for (const auto& [w, n] : exact_why) why += fmt("%s%lld: %s", why.empty() ? "" : "; ", (long long)n, w.c_str());
        const std::string i8s = n_i8 ? fmt(", %lld through krea2_lokr_i8 (W2 as rotated int8, %s)", (long long)n_i8,
                                           humanb(i8_bytes).c_str())
                                     : std::string();
        RAD_INFO("lokr: %zu full-factor sites: %lld through krea2_lokr_mx (W2 as MXFP4, %s)%s, %lld exact (W2 bf16, %s)%s%s",
                 p.lokr_pools.size(), (long long)n_mx, humanb(mx_bytes).c_str(), i8s.c_str(), (long long)n_exact,
                 humanb(exact_bytes).c_str(), why.empty() ? "" : "; exact because ", why.c_str());
    }
    if (p.lokr_width > 0) {
        p.lokr_t=persist(b,"lokr.t",RAD_F32,{2*p.lokr_rows,p.lokr_width});
        if (!p.lokr_t) return fail(err,"cannot declare full LoKr scratch");
    }
    if (p.lokr_z_width > 0) {
        p.lokr_z=persist(b,"lokr.z",RAD_BF16,{2*p.lokr_z_rows,p.lokr_z_width});
        if (!p.lokr_z) return fail(err,"cannot declare krea2_lokr_mx's scratch");
    }
    return RAD_OK;
}

int declare_lokr_site(Builder& b, const Site& s, uint32_t ad, uint32_t yd, int64_t group,
                      int64_t lo, int64_t hi, LoraIssueSite* is, std::string* err) {
    Program& p=b.program();
    for (size_t k=0;k<p.lokr_pools.size();++k) {
        const auto& lp=p.lokr_pools[k]; if (lp.lora_pool!=s.pool) continue;
        RadParam mp[]={RAD_RANGE("M",lo,hi),RAD_INT("A",lp.A),RAD_INT("B",lp.B),RAD_INT("C",lp.C),RAD_INT("S",p.lora_pools[s.pool].S),RAD_STR("dtype",rad_dtype_name(yd))};
        const auto mix = b.decl_op("lokr_mix",mp,6,nullptr,0);
        if (!mix) return fail(err,"exact LoKr mixing kernel did not resolve");
        p.ops[mix].anchor=s.gemm;
        if (lp.mx || lp.i8) {
            /* krea2_lokr_mx / krea2_lokr_i8: one GEMM (declared with the inventory) and the mix. */
            const OpInfo& g = p.ops[s.gemm];
            LokrIssue li; li.pool=(int32_t)k; li.group=group; li.mix=mix; li.gemm=lp.mx_gemm;
            li.opd_a=(int8_t)opd_index(g,"a"); li.opd_a_scale=(int8_t)opd_index(g,"a_scale");
            li.opd_b=(int8_t)opd_index(g,"b"); li.opd_bscale=(int8_t)opd_index(g,"b_scale");
            li.opd_bref=(int8_t)(lp.mx ? opd_index(g,"b_ref") : -1); li.opd_y=(int8_t)opd_index(g,"y");
            is->lokr.push_back(li);
            continue;
        }
        // Consecutive B / G entries describe one factorized LoKr site. This keeps the
        // internal issue record unchanged while each column slice has its own scale origin.
        for (int64_t j=0; j<lp.B/lp.G; ++j) {
            std::vector<RadParam> sp={RAD_RANGE("M",lo,hi),RAD_INT("K",lp.w2_cols()),RAD_INT("R",lp.w2_rows()),
                RAD_INT("S",p.lora_pools[s.pool].S),RAD_INT("group",group),RAD_STR("dtype",rad_dtype_name(ad))};
            if (group>0) sp.push_back(RAD_INT("group_offset", (j*lp.w2_cols())%group));
            LokrIssue li; li.pool=k; li.group=group; li.mix=mix;
            li.shrink=b.decl_op(group>0 ? "lora_shrink_offset" : "lora_shrink",sp.data(),sp.size(),nullptr,0);
            if (!li.shrink) return fail(err,"exact LoKr factor multiplication kernel did not resolve");
            p.ops[li.shrink].anchor=s.gemm;
            is->lokr.push_back(li);
        }
    }
    return RAD_OK;
}

int validate_full_lokr(const Program& p, const std::vector<Strength>& ads, std::string* err) {
    for (const auto& ad : ads) for (const auto& m : ad.file->modules()) {
        if (m.kind!=FileModule::LOKR || !m.t[0] || !m.t[3] || ad.weight==0) continue;
        const std::string path=canonical(ad.file->path()); bool found=false;
        for (const auto& lp:p.lokr_pools) if(lp.path==path && lp.key==m.key) {
            found=true;
            if (m.t[0]->shape!=std::vector<int64_t>{lp.A,lp.B} || m.t[3]->shape!=std::vector<int64_t>{lp.C,lp.E} || m.t[3]->dtype!=RAD_BF16)
                return fail(err,"full LoKr changed shape or dtype since model declaration");
        }
        if (!found) return fail(err,"full LoKr was not present in the declared adapter inventory: "+path+": "+m.key);
    }
    return RAD_OK;
}

int64_t lokr_group(int64_t E, int64_t fwht) {
    return fwht > 0 && E > 0 && E % fwht ? fwht / std::gcd(E, fwht) : 1;
}

void rotated_w2_f32(const LokrPool& lp, const void* w2_bf16, std::vector<float>* out) {
    const int64_t rows = lp.w2_rows(), cols = lp.w2_cols();
    std::vector<float>& w = *out;
    w.assign((size_t)(rows * cols), 0.0f);
    for (int64_t r = 0; r < lp.G; ++r)
        for (int64_t c = 0; c < lp.C; ++c)
            simd::to_f32(RAD_BF16, (const uint8_t*)w2_bf16 + 2 * c * lp.E,
                         &w[(size_t)((r * lp.C + c) * cols + r * lp.E)], lp.E);
    to_fwht_basis(w.data(), rows, cols, lp.fwht);
}

void rotated_w2(const LokrPool& lp, const void* w2_bf16, std::vector<uint16_t>* out) {
    std::vector<float> w;
    rotated_w2_f32(lp, w2_bf16, &w);
    out->resize(w.size());
    simd::f32_to_bf16(w.data(), out->data(), (int64_t)w.size());
}

int copy_full_lokr(Program& p, int slot, const std::vector<Strength>& ads, RadStream stream, std::string* err) {
    RAD_TRY(validate_full_lokr(p, ads, err));
    // Validate the entire request before copying anything; a newly added file needs a model reload.
    struct Copy { size_t pool; const FileModule* module; double strength; };
    std::map<size_t, Copy> copies;
    for (const auto& ad : ads) for (const auto& m : ad.file->modules()) {
        if (m.kind!=FileModule::LOKR || !m.t[0] || !m.t[3] || ad.weight==0) continue;
        const std::string path=canonical(ad.file->path()); bool found=false;
        for (size_t k=0;k<p.lokr_pools.size();++k) {
            const auto& lp=p.lokr_pools[k]; if(lp.path==path && lp.key==m.key) {
                auto [it, inserted] = copies.emplace(k, Copy{k, &m, ad.weight});
                if (!inserted) it->second.strength += ad.weight;
                found=true;
            }
        }
        if (!found) return fail(err,"full LoKr was not present in the declared adapter inventory: "+path+": "+m.key);
    }
    for(auto& lp:p.lokr_pools) lp.active[slot]=0;
    std::vector<const Copy*> list;
    for (const auto& [key, cp] : copies) {
        const auto& lp=p.lokr_pools[cp.pool]; const auto& m=*cp.module;
        if (m.t[0]->shape!=std::vector<int64_t>{lp.A,lp.B} || m.t[3]->shape!=std::vector<int64_t>{lp.C,lp.E} || m.t[3]->dtype!=RAD_BF16)
            return fail(err,"full LoKr changed shape or dtype since model declaration");
        list.push_back(&cp);
    }
    /* krea2_lokr_mx: W2 to MXFP4 and through its GEMM's relayout, one module a worker; the planes
     * are kept until the copies below have run. A module's W2 does not depend on its strength
     * (W1 carries it), but it is encoded again on every load: adapters are always read from the
     * file, never cached. krea2_lokr_i8 alike: W2 in the weight's basis, to int8. */
    struct Stored { std::vector<uint8_t> plane[3]; std::string err; };
    std::vector<Stored> stored(list.size());
    std::atomic<size_t> next{0};
    auto encode = [&](size_t i) {
        const auto& lp = p.lokr_pools[list[i]->pool];
        if (!lp.mx && !lp.i8) return;
        const FileModule& m = *list[i]->module;
        Stored& o = stored[i];
        if (lp.i8) {
            std::vector<float> w2;
            rotated_w2_f32(lp, m.t[3]->data, &w2);
            const int rc = i8_gemm_store(p, lp.mx_gemm, lp.mx_base, lp.mx_bytes, w2.data(), lp.w2_rows(),
                                         lp.w2_cols(), o.plane, nullptr, &o.err);
            if (rc != RAD_OK && o.err.empty()) o.err = rad_strerror(rc);
            return;
        }
        std::vector<float> w2((size_t)(lp.C * lp.E));
        simd::to_f32(RAD_BF16, m.t[3]->data, w2.data(), (int64_t)w2.size());
        std::vector<uint8_t> codes((size_t)(lp.C * lp.E / 2)), exps((size_t)(lp.C * (lp.E / 32)));
        (void)mxfp4_encode(w2.data(), lp.C, lp.E, codes.data(), exps.data());
        std::vector<float>().swap(w2);
        const std::vector<const Resolved*> rs = resolved_rows(p, lp.mx_gemm);
        if (rs.empty()) { o.err = "its MXFP4 GEMM has no resolved row"; return; }
        const Resolved& r = *rs[0];
        const OpInfo& g = p.ops[lp.mx_gemm];
        const int opd[3] = { opd_index(g, "b"), opd_index(g, "b_scale"), opd_index(g, "b_ref") };
        for (int k = 0; k < 3; ++k) {
            const WeightInfo& wi = p.weights[lp.mx_base[k]];
            RadTensor pt[RAD_ENC_MAX_PLANES];
            if (!mx_planes(wi, lp.C, lp.E, pt)) { o.err = "its base weight is not MXFP4"; return; }
            for (int q = 0; q < wi.n_sel; ++q) pt[q].data = pt[q].dtype == RAD_FP4E2M1 ? (void*)codes.data() : (void*)exps.data();
            o.plane[k].assign((size_t)lp.mx_bytes[k], 0);
            const int rc = r.row->info->relayout(r.geom.params(), r.geom.n_params(), opd[k], &wi.enc, wi.sel, pt,
                                                 wi.n_sel, o.plane[k].data(), lp.mx_bytes[k]);
            if (rc != RAD_OK) { o.err = fmt("the relayout of W2's plane %d failed: %s", k, rad_strerror(rc)); return; }
        }
    };
    {
        size_t n_mx = 0;
        for (const Copy* c : list) n_mx += p.lokr_pools[c->pool].mx || p.lokr_pools[c->pool].i8;
        const unsigned hw = (unsigned)std::max<size_t>(1, std::min<size_t>({ n_mx, 12, std::max(1u, std::thread::hardware_concurrency()) }));
        std::vector<std::thread> th;
        for (unsigned t = 0; t < hw && n_mx > 0; ++t)
            th.emplace_back([&] { for (size_t i; (i = next.fetch_add(1)) < list.size();) encode(i); });
        for (auto& t : th) t.join();
    }
    /* The exact path's W2 at a rotated site, in the weight's basis; kept until the sync below. */
    std::vector<std::vector<uint16_t>> w2r(list.size());
    for (size_t i = 0; i < list.size(); ++i) {
        const auto& lp = p.lokr_pools[list[i]->pool];
        if (lp.mx || lp.i8 || lp.fwht <= 0) continue;
        rotated_w2(lp, list[i]->module->t[3]->data, &w2r[i]);
    }
    std::vector<std::vector<float>> w1s(list.size());
    for (size_t i = 0; i < list.size(); ++i) {
        const Copy& cp = *list[i];
        auto& lp=p.lokr_pools[cp.pool]; const auto& m=*cp.module;
        if (!stored[i].err.empty()) return fail(err, "full LoKr " + lp.module + ": " + stored[i].err);
        std::vector<float>& w1 = w1s[i];
        w1.resize(lp.A*lp.B);
        for(size_t j=0;j<w1.size();++j) w1[j]=float(cp.strength*rad_load_f32(m.t[0]->data,m.t[0]->dtype,j));
        char* dst1=(char*)p.buffers[lp.w1].ptr+slot*w1.size()*4;
        int rc = rad_memcpy_async(dst1,w1.data(),w1.size()*4,stream);
        if (lp.mx || lp.i8) {
            for (int k = 0; k < (lp.mx ? 3 : 2) && rc >= 0; ++k)
                rc = rad_memcpy_async((char*)p.buffers[lp.mx_plane[k]].ptr + slot * lp.mx_stride(k),
                                      stored[i].plane[k].data(), lp.mx_bytes[k], stream);
        } else {
            // W2 remains owned by the adapter library until the sync below.
            const int64_t w2_bytes = lp.w2_rows() * lp.w2_cols() * 2;
            char* dst2=(char*)p.buffers[lp.w2].ptr+slot*w2_bytes;
            const void* src2 = w2r[i].empty() ? (const void*)m.t[3]->data : (const void*)w2r[i].data();
            if (rc >= 0) rc = rad_memcpy_async(dst2,src2,w2_bytes,stream);
        }
        if (rc < 0) return fail(err,"full LoKr device copy failed");
    }
    // Sync before the temporary host factors and planes die.
    if (rad_stream_sync(stream) < 0) return fail(err,"full LoKr device copy failed");
    for (const Copy* c : list) p.lokr_pools[c->pool].active[slot]=1;
    return RAD_OK;
}
}
