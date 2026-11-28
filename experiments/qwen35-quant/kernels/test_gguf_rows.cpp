// test_gguf_rows.cpp -- libr4d's GGUF rows through its exported entry points, from a built libr4d.so:
//
//   1. relayout: random GGUF blocks split into planes by core/format/ggml_planes.h (the importer's
//      own code), rebuilt by r4d_rad_relayout_gguf: the blocks must come back byte for byte;
//   2. gemm_nt_gguf: y = x . dequant(W)^T at M = 1, 3, 8 (the GEMV) and 64, 300 (the tiled
//      GEMM), bf16 and f32 out, against ggml's dequantisation in double;
//   3. embed_lookup_gguf: rows gathered and decoded, against the same dequantisation.
//
// Build (from the qbench worktree): see run line in experiments/qwen35-quant/README or
//   g++ -O2 -std=c++17 -I<tree>/abi -I<tree>/core -I<tree>/core/format -I/opt/rocm/core-10.0/include \
//       -D__HIP_PLATFORM_AMD__ test_gguf_rows.cpp -o test_gguf_rows -ldl -L/opt/rocm/core-10.0/lib -lamdhip64
// Run:   ./test_gguf_rows path/to/libr4d.so
#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <rad_encoding.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ggml_planes.h"
// The importer's splitter calls gguf_dtype (core/text/gguf.cpp); the four types this test uses.
namespace rad {
const GgufDtype* gguf_dtype(uint32_t t) {
    static GgufDtype q8{}, q4{}, q5{}, q6{}, x4{};
    static bool init = false;
    if (!init) {
        q8.name = "Q8_0"; q8.blck = 32;  q8.block_bytes = 34;
        q4.name = "Q4_K"; q4.blck = 256; q4.block_bytes = 144;
        q5.name = "Q5_K"; q5.blck = 256; q5.block_bytes = 176;
        q6.name = "Q6_K"; q6.blck = 256; q6.block_bytes = 210;
        x4.name = "IQ4_XS"; x4.blck = 256; x4.block_bytes = 136;
        init = true;
    }
    return t == 8 ? &q8 : t == 12 ? &q4 : t == 13 ? &q5 : t == 14 ? &q6 : t == 23 ? &x4 : nullptr;
}
}  // namespace rad

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP %d at %s:%d\n", (int)e_, __FILE__, __LINE__); std::exit(1); } } while (0)

typedef int (*LaunchFn)(const RadArgs*, RadStream);
typedef int (*RelayoutFn)(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
typedef int (*LayoutFn)(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);

static float h2f(const uint8_t* p) { _Float16 f; std::memcpy(&f, p, 2); return (float)f; }
static void put_h(uint8_t* p, float v) { _Float16 f = (_Float16)v; std::memcpy(p, &f, 2); }
static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
static float fbf(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
static void sm(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// ggml's dequantize_row_<type>
static void deq(uint32_t t, const uint8_t* b, float* y) {
    if (t == 12 || t == 13) {
        const float d = h2f(b), mn = h2f(b + 2);
        const uint8_t* qh = b + 16; const uint8_t* q = b + (t == 12 ? 16 : 48);
        int is = 0; uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            int sc, m; sm(is, b + 4, sc, m); const float d1 = d * sc, m1 = mn * m;
            sm(is + 1, b + 4, sc, m); const float d2 = d * sc, m2 = mn * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((q[l] & 0xF) + (t == 13 && (qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((q[l] >> 4) + (t == 13 && (qh[l] & u2) ? 16 : 0)) - m2;
            q += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    } else if (t == 14) {
        const float d = h2f(b + 208);
        const uint8_t* ql = b; const uint8_t* qh = b + 128; const int8_t* sc = (const int8_t*)(b + 192);
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = d * sc[is] * q1; y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3; y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    } else if (t == 23) {
        static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        const float d = h2f(b);
        uint16_t sh; std::memcpy(&sh, b + 2, 2);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * (ls - 32);
            const uint8_t* qs = b + 8 + 16 * ib;
            for (int j = 0; j < 16; ++j) { y[j] = dl * kv[qs[j] & 0xf]; y[j + 16] = dl * kv[qs[j] >> 4]; }
            y += 32;
        }
    } else {
        const float d = h2f(b);
        for (int l = 0; l < 32; ++l) y[l] = d * (int8_t)b[2 + l];
    }
}

static RadParam PI(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
static RadParam PS(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }
static RadTensor T(void* d, uint32_t dt, std::initializer_list<int64_t> sh) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = (uint32_t)sh.size();
    int i = 0; for (int64_t v : sh) t.shape[i++] = v;
    int64_t st = 1; for (int k = (int)t.rank - 1; k >= 0; --k) { t.stride[k] = st; st *= t.shape[k]; }
    return t;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s libr4d.so\n", argv[0]); return 2; }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::printf("dlopen: %s\n", dlerror()); return 1; }
    auto gemm = (LaunchFn)dlsym(h, "r4d_rad_gemm_gguf");
    auto embed = (LaunchFn)dlsym(h, "r4d_rad_embed_gguf");
    auto relayout = (RelayoutFn)dlsym(h, "r4d_rad_relayout_gguf");
    auto layout = (LayoutFn)dlsym(h, "r4d_rad_layout_gguf");
    if (!gemm || !embed || !relayout || !layout) { std::printf("missing entry points\n"); return 1; }
    struct Ty { uint32_t ggml; const char* name; };
    const Ty types[] = { { 12, "q4_K" }, { 13, "q5_K" }, { 14, "q6_K" }, { 8, "q8_0" }, { 23, "iq4_xs" } };
    const int N = 384, K = 2560;
    int fails = 0;
    uint64_t z = 0x9E3779B97F4A7C15ull;
    auto rnd = [&] { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return z; };
    for (const Ty& ty : types) {
        const rad::GgufDtype& gd = *rad::gguf_dtype(ty.ggml);
        const int64_t nb = K / gd.blck, rb = nb * gd.block_bytes;
        std::vector<uint8_t> blocks((size_t)(N * rb));
        for (auto& v : blocks) v = (uint8_t)rnd();
        for (int64_t i = 0; i < N * nb; ++i) {       // sane f16 super-scales
            uint8_t* p = &blocks[(size_t)(i * gd.block_bytes)];
            const float d = 0.0005f + (rnd() % 1000) * 1e-6f;
            if (ty.ggml == 14) put_h(p + 208, d * 0.1f); else put_h(p, ty.ggml == 8 ? d * 4 : d);
            if (ty.ggml == 12 || ty.ggml == 13) put_h(p + 2, 0.0002f + (rnd() % 1000) * 1e-6f);
        }
        // planes, by the importer's splitter
        RadEncoding enc;
        rad::ggml_plane_encoding(ty.ggml, &enc);
        std::vector<std::vector<uint8_t>> pl(enc.n_planes);
        std::vector<int64_t> cols(enc.n_planes), prb(enc.n_planes);
        for (int i = 0; i < enc.n_planes; ++i) {
            const bool table = enc.plane[i].kind == RAD_PLANE_TABLE;
            cols[i] = table ? enc.plane[i].extent[1] : K / enc.plane[i].block[1];
            prb[i] = rad_dtype_bytes(enc.plane[i].dtype, cols[i]);
            pl[i].assign((size_t)(N * prb[i]), 0);          // a table's rows past the first are unused
        }
        for (int r = 0; r < N; ++r) {
            uint8_t* row[RAD_ENC_MAX_PLANES] = {};
            for (int i = 0; i < enc.n_planes; ++i) row[i] = pl[i].data() + r * prb[i];
            rad::ggml_plane_row(ty.ggml, &blocks[(size_t)(r * rb)], K, row);
        }
        std::vector<RadTensor> pt(enc.n_planes);
        std::vector<int> sel(enc.n_planes);
        for (int i = 0; i < enc.n_planes; ++i) {
            const int64_t pr = enc.plane[i].kind == RAD_PLANE_TABLE ? 1 : N;
            pt[i] = T(pl[i].data(), enc.plane[i].dtype, { pr, cols[i] }); sel[i] = i;
        }
        RadParam gp[] = { PI("M", 1), PI("N", N), PI("K", K), PS("dtype", ty.name) };
        RadLayout L{};
        int rc = layout(gp, 4, 1, &enc, sel.data(), pt.data(), enc.n_planes, &L);
        std::vector<uint8_t> back((size_t)(N * rb), 0xAB);
        const int rr = rc == RAD_OK ? relayout(gp, 4, 1, &enc, sel.data(), pt.data(), enc.n_planes, back.data(), (int64_t)back.size()) : rc;
        const bool same = rc == RAD_OK && rr == RAD_OK && L.bytes == (int64_t)back.size() && back == blocks;
        std::printf("%-5s relayout: layout rc %d (%s, %lld bytes), relayout rc %d, blocks %s\n", ty.name, rc,
                    L.tag ? L.tag : "-", (long long)L.bytes, rr, same ? "identical" : "DIFFER");
        if (!same) { ++fails; continue; }
        // reference
        std::vector<float> W((size_t)N * K);
        for (int r = 0; r < N; ++r)
            for (int64_t b = 0; b < nb; ++b) deq(ty.ggml, &blocks[(size_t)(r * rb + b * gd.block_bytes)], &W[(size_t)r * K + b * gd.blck]);
        uint8_t* dw; CK(hipMalloc(&dw, blocks.size())); CK(hipMemcpy(dw, blocks.data(), blocks.size(), hipMemcpyHostToDevice));
        for (int M : { 1, 2, 3, 8, 17, 40, 64, 300 })
            for (int f32 = 0; f32 < 2; ++f32) {
                std::vector<uint16_t> hx((size_t)M * K);
                for (auto& v : hx) v = bf((float)((int)(rnd() % 2001) - 1000) / 1000.f);
                uint16_t* dx; void* dy;
                CK(hipMalloc(&dx, hx.size() * 2)); CK(hipMalloc(&dy, (size_t)M * N * 4));
                CK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
                RadTensor ts[3] = { T(dx, RAD_BF16, { M, K }), T(dw, RAD_U8, { (int64_t)blocks.size() }),
                                    T(dy, f32 ? RAD_F32 : RAD_BF16, { M, N }) };
                RadParam ps[] = { PI("M", M), PI("N", N), PI("K", K), PS("dtype", ty.name) };
                RadArgs a{}; a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 4; a.world_size = 1;
                rc = gemm(&a, nullptr);
                CK(hipDeviceSynchronize());
                std::vector<float> got((size_t)M * N);
                if (f32) CK(hipMemcpy(got.data(), dy, got.size() * 4, hipMemcpyDeviceToHost));
                else { std::vector<uint16_t> g((size_t)M * N); CK(hipMemcpy(g.data(), dy, g.size() * 2, hipMemcpyDeviceToHost));
                       for (size_t i = 0; i < g.size(); ++i) got[i] = fbf(g[i]); }
                double ymax = 0, err = 0;
                for (int m = 0; m < M; ++m)
                    for (int n = 0; n < N; ++n) {
                        double s = 0;
                        for (int k = 0; k < K; ++k) s += (double)W[(size_t)n * K + k] * fbf(hx[(size_t)m * K + k]);
                        ymax = std::max(ymax, std::fabs(s));
                        err = std::max(err, std::fabs(got[(size_t)m * N + n] - s));
                    }
                const double rel = err / ymax, bound = (M > 64) ? 1e-2 : (f32 ? 1e-5 : 5e-3);
                const bool ok = rc == RAD_OK && rel < bound;
                if (!ok) ++fails;
                std::printf("      gemm M=%-3d %s rc %d  max err %.2e of %.2e (rel %.1e, bound %.0e) %s\n", M, f32 ? "f32 " : "bf16",
                            rc, err, ymax, rel, bound, ok ? "ok" : "FAIL");
                CK(hipFree(dx)); CK(hipFree(dy));
            }
        // embed: N rows treated as the vocabulary
        {
            const int M = 7;
            std::vector<int32_t> tok = { 0, 5, N - 1, 17, -1, N, 200 };
            int32_t* dt; uint16_t* dx;
            CK(hipMalloc(&dt, tok.size() * 4)); CK(hipMalloc(&dx, (size_t)M * K * 2));
            CK(hipMemcpy(dt, tok.data(), tok.size() * 4, hipMemcpyHostToDevice));
            RadTensor ts[3] = { T(dt, RAD_I32, { M }), T(dw, RAD_U8, { (int64_t)blocks.size() }), T(dx, RAD_BF16, { M, K }) };
            RadParam ps[] = { PI("M", M), PI("n_embd", K), PI("n_vocab", N), PS("dtype", ty.name) };
            RadArgs a{}; a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 4; a.world_size = 1;
            rc = embed(&a, nullptr);
            CK(hipDeviceSynchronize());
            std::vector<uint16_t> g((size_t)M * K);
            CK(hipMemcpy(g.data(), dx, g.size() * 2, hipMemcpyDeviceToHost));
            int bad = 0;
            for (int m = 0; m < M; ++m)
                for (int k = 0; k < K; ++k) {
                    const float want = (tok[m] < 0 || tok[m] >= N) ? 0.f : fbf(bf(W[(size_t)tok[m] * K + k]));
                    if (fbf(g[(size_t)m * K + k]) != want) ++bad;
                }
            if (rc != RAD_OK || bad) ++fails;
            std::printf("      embed rc %d, %d of %d values differ from the dequantised table rounded to bf16 %s\n", rc, bad,
                        M * K, rc == RAD_OK && !bad ? "ok" : "FAIL");
            CK(hipFree(dt)); CK(hipFree(dx));
        }
        CK(hipFree(dw));
    }
    std::printf("%s: %d failure(s)\n", fails ? "FAILED" : "PASSED", fails);
    return fails != 0;
}
