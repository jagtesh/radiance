// bench_gguf.cpp -- time libr4d's gemm_nt_gguf (and the bf16 gemm_nt rows) at Qwen3.5-4B's shapes,
// from one or two built libr4d.so (A/B), with hip events, card idle.
//
//   ./bench_gguf libA.so [libB.so]           all GGUF shapes x M ladder
//   ./bench_gguf libA.so [libB.so] --bf16    the bf16 gemm_nt rows at ssm_ab's shape
//
// Weights: random blocks with sane super-scales (speed does not depend on values). Reports median
// microseconds over 50 launches after 10 warm-ups, and the weight stream in GB/s.
#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP %d at %s:%d\n", (int)e_, __FILE__, __LINE__); std::exit(1); } } while (0)
typedef int (*LaunchFn)(const RadArgs*, RadStream);

static RadParam PI(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
static RadParam PS(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }
static RadTensor T(void* d, uint32_t dt, std::initializer_list<int64_t> sh) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = (uint32_t)sh.size();
    int i = 0; for (int64_t v : sh) t.shape[i++] = v;
    int64_t st = 1; for (int k = (int)t.rank - 1; k >= 0; --k) { t.stride[k] = st; st *= t.shape[k]; }
    return t;
}
static void put_h(uint8_t* p, float v) { _Float16 f = (_Float16)v; std::memcpy(p, &f, 2); }

struct Shape { const char* name; const char* type; int N, K; int heads; };
static int qb(const char* t) { return !std::strcmp(t, "q8_0") ? 32 : 256; }
static int bb(const char* t) {
    if (!std::strcmp(t, "q4_K")) return 144; if (!std::strcmp(t, "q5_K")) return 176;
    if (!std::strcmp(t, "q6_K")) return 210; if (!std::strcmp(t, "q8_0")) return 34; return 136;
}

// Median of 7 batches of 40 back-to-back launches (the clock stays up, as in a decode step),
// cycling through `a` -- copies of the weight past the 64 MB Infinity Cache, so each launch streams
// from DRAM as it does in the engine, where the rest of the model passes between two uses.
static float time_us(LaunchFn f, const std::vector<RadArgs>& a, hipStream_t st) {
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    for (int i = 0; i < 200; ++i) if (f(&a[i % a.size()], (RadStream)(uintptr_t)st) != RAD_OK) return -1;
    std::vector<float> v;
    for (int r = 0; r < 7; ++r) {
        CK(hipEventRecord(e0, st));
        for (int i = 0; i < 40; ++i) f(&a[i % a.size()], (RadStream)(uintptr_t)st);
        CK(hipEventRecord(e1, st));
        CK(hipEventSynchronize(e1)); float ms; CK(hipEventElapsedTime(&ms, e0, e1)); v.push_back(ms * 1000 / 40);
    }
    std::sort(v.begin(), v.end());
    CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1));
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    std::vector<void*> libs; bool bf16 = false;
    void* up = nullptr;   // --up LIB: upstream Radiance's libr4d, timed through its gemm_nt_ggml entries
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bf16")) { bf16 = true; continue; }
        if (!std::strcmp(argv[i], "--up") && i + 1 < argc) {
            up = dlopen(argv[++i], RTLD_NOW | RTLD_LOCAL);
            if (!up) { std::printf("dlopen %s: %s\n", argv[i], dlerror()); return 1; }
            continue;
        }
        void* h = dlopen(argv[i], RTLD_NOW | RTLD_LOCAL);
        if (!h) { std::printf("dlopen %s: %s\n", argv[i], dlerror()); return 1; }
        libs.push_back(h);
    }
    hipStream_t st; CK(hipStreamCreate(&st));
    const int Ms[] = { 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048 };
    uint16_t* dx; float* dy; CK(hipMalloc(&dx, (size_t)2048 * 9216 * 2)); CK(hipMalloc(&dy, (size_t)2048 * 248320 * 4));
    CK(hipMemset(dx, 0x3c, (size_t)2048 * 9216 * 2));
    if (bf16) {
        const char* rows[] = { "r4d_rad_gemm_bf16_m16", "r4d_rad_gemm_bf16_m64" };
        const int N = 64, K = 2560;
        uint16_t* dw; CK(hipMalloc(&dw, (size_t)N * K * 2)); CK(hipMemset(dw, 0x3c, (size_t)N * K * 2));
        for (const char* r : rows) {
            std::printf("%-24s N=%d K=%d:", r, N, K);
            for (int M : Ms) {
                if (M > 64) break;
                for (void* h : libs) {
                    auto f = (LaunchFn)dlsym(h, r);
                    RadTensor ts[3] = { T(dx, RAD_BF16, { M, K }), T(dw, RAD_BF16, { N, K }), T(dy, RAD_BF16, { M, N }) };
                    RadParam ps[] = { PI("M", M), PI("N", N), PI("K", K), PS("dtype", "bf16") };
                    RadArgs a{}; a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 4; a.world_size = 1;
                    std::printf("  M%d %.1f", M, f ? time_us(f, std::vector<RadArgs>{ a }, st) : -1.f);
                }
            }
            std::printf("\n");
        }
        return 0;
    }
    // Qwen3.5-4B Q4_K_M's GEMMs (types as in Unsloth's file)
    const Shape shapes[] = {
        { "ffn_gate_up", "q4_K", 18432, 2560, 0 }, { "ffn_down q4", "q4_K", 2560, 9216, 0 },
        { "ffn_down q6", "q6_K", 2560, 9216, 0 },  { "ssm_inz", "q5_K", 12288, 2560, 0 },
        { "ssm_out", "q5_K", 2560, 4096, 1 },      { "ssm_ab q8", "q8_0", 64, 2560, 0 },
        { "attn_qg", "q4_K", 8192, 2560, 0 },      { "head q6", "q6_K", 248320, 2560, 0 },
        { "gate_up iq4", "iq4_xs", 18432, 2560, 0 }, { "ssm_out q8", "q8_0", 2560, 4096, 1 },
        // the same geometry at more rows: the fixed cost of a launch against the streaming rate
        { "scale q4 x1", "q4_K", 18432, 2560, 0 }, { "scale q4 x2", "q4_K", 36864, 2560, 0 },
        { "scale q4 x4", "q4_K", 73728, 2560, 0 }, { "scale q4 x8", "q4_K", 147456, 2560, 0 },
        { "scale q4 /4", "q4_K", 4608, 2560, 0 },  { "scale q4 /16", "q4_K", 1152, 2560, 0 },
    };
    const char* only = getenv("ONLY");
    for (const Shape& s : shapes) {
        if (only && !strstr(s.name, only)) continue;
        const size_t wb = (size_t)s.N * (s.K / qb(s.type)) * bb(s.type);
        std::vector<uint8_t> hw(wb);
        uint64_t z = 0x9E3779B97F4A7C15ull;
        for (auto& v : hw) { z ^= z << 13; z ^= z >> 7; z ^= z << 17; v = (uint8_t)z; }
        const int B = bb(s.type);
        for (size_t i = 0; i < wb / B; ++i) {
            uint8_t* p = &hw[i * B];
            if (!std::strcmp(s.type, "q6_K")) put_h(p + 208, 0.0001f); else put_h(p, 0.001f);
            if (B == 144 || B == 176) put_h(p + 2, 0.0005f);
        }
        const int ncopy = std::max(1, std::min(32, (int)((256e6 + wb - 1) / wb)));
        std::vector<uint8_t*> dws(ncopy);
        for (auto& dw : dws) { CK(hipMalloc(&dw, wb)); CK(hipMemcpy(dw, hw.data(), wb, hipMemcpyHostToDevice)); }
        std::printf("%-12s %s %6dx%-5d %6.1f MB\n", s.name, s.type, s.N, s.K, wb / 1e6);
        for (int M : Ms) {
            if ((!std::strcmp(s.name, "head q6") || !std::strncmp(s.name, "scale", 5)) && M > 8) break;
            std::printf("   M=%-5d", M);
            for (void* h : libs) {
                auto f = (LaunchFn)dlsym(h, "r4d_rad_gemm_gguf");
                std::vector<RadTensor> ts(3 * ncopy);
                RadParam ps[] = { PI("M", M), PI("N", s.N), PI("K", s.K), PS("dtype", s.type),
                                  PI("a_heads_k", 16), PI("a_heads_vpk", 2), PI("a_head_dim", 128) };
                std::vector<RadArgs> av(ncopy);
                for (int c = 0; c < ncopy; ++c) {
                    ts[3 * c] = T(dx, RAD_BF16, { M, s.K }); ts[3 * c + 1] = T(dws[c], RAD_U8, { (int64_t)wb });
                    ts[3 * c + 2] = T(dy, RAD_F32, { M, s.N });
                    RadArgs& a = av[c]; a = RadArgs{}; a.t = &ts[3 * c]; a.n_t = 3; a.p = ps;
                    a.n_p = s.heads ? 7 : 4; a.world_size = 1;
                }
                const float us = time_us(f, av, st);
                const double tf = 2.0 * M * s.N * (double)s.K / (us * 1e6);
                std::printf("  %9.1f us %6.0f GB/s %6.1f TF", us, wb / (us * 1e3), tf);
            }
            if (up) {
                // upstream: gemm_nt_ggml (bf16 out; its decode kernel to 48 rows, WMMA above), or
                // logits_gemm_ggml (f32 out) for the head; q5_K, q6_K and q8_0 only.
                const bool head = !std::strncmp(s.name, "head", 4);
                const bool ok = !std::strcmp(s.type, "q5_K") || !std::strcmp(s.type, "q6_K") || !std::strcmp(s.type, "q8_0");
                const char* sym = head ? (M <= 16 ? "r4d_rad_logits_gemm_ggml_gemv" : "r4d_rad_logits_gemm_ggml_tiled")
                                       : (M <= 16 ? "r4d_rad_gemm_nt_ggml_gemv" : "r4d_rad_gemm_nt_ggml_tiled");
                auto f = (LaunchFn)dlsym(up, sym);
                if (!ok || !f) std::printf("  %9s    upstream: n/a", "-");
                else {
                    std::vector<RadTensor> ts(3 * ncopy);
                    RadParam pg[] = { PI("M", M), PI("N", s.N), PI("K", s.K), PS("type", s.type), PS("dtype", "bf16") };
                    RadParam pl[] = { PI("M", M), PI("n_vocab", s.N), PI("n_embd", s.K), PS("type", s.type), PS("dtype", "bf16") };
                    std::vector<RadArgs> av(ncopy);
                    for (int c = 0; c < ncopy; ++c) {
                        ts[3 * c] = T(dx, RAD_BF16, { M, s.K });
                        ts[3 * c + 1] = T(dws[c], RAD_U8, { s.N, s.K });
                        ts[3 * c + 2] = T(dy, head ? RAD_F32 : RAD_BF16, { M, s.N });
                        RadArgs& a = av[c]; a = RadArgs{}; a.t = &ts[3 * c]; a.n_t = 3; a.p = head ? pl : pg;
                        a.n_p = 5; a.world_size = 1;
                    }
                    const float us = time_us(f, av, st);
                    std::printf("  %9.1f us %6.0f GB/s %6.1f TF (upstream)", us, wb / (us * 1e3), 2.0 * M * s.N * (double)s.K / (us * 1e6));
                }
            }
            std::printf("\n");
        }
        for (auto dw : dws) CK(hipFree(dw));
    }
    return 0;
}
