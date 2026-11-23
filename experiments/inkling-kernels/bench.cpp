// HIP-event timings for the shipped Inkling operations, linked to the
// production plugin.
#include "rad_abi.h"
#include "rad_plugin.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <numeric>
#include <random>
#include <string>
#include <vector>
using B = uint16_t;
using LaunchFn = int (*)(const RadArgs*, RadStream);
#define D(s) extern "C" int r4d_rad_##s(const RadArgs*, RadStream)
D(inkling_mix);
D(inkling_clip);
D(inkling_conv);
D(inkling_control);
D(inkling_attention);
D(inkling_block_attn);
D(inkling_markov);
D(inkling_draft_mix);
D(inkling_draft_embed);
D(situ);
D(scaled_residual);
D(inkling_image_stem);
D(inkling_image_rope);
D(moe_mxfp4);
#define CASE(s) #s, r4d_rad_##s
extern "C" int64_t r4d_rad_inkling_attention_scratch(const RadArgs*) __attribute__((weak));
extern "C" int64_t r4d_rad_inkling_block_attn_scratch(const RadArgs*);
extern "C" int64_t r4d_rad_inkling_markov_scratch(const RadArgs*);
void check(hipError_t x) {
    if (x) {
        puts(hipGetErrorString(x));
        exit(1);
    }
}
// Frees each fixture after sampling so the largest case sets the VRAM
// requirement.
std::vector<void*> allocations;
void* buf(size_t n) {
    void* p;
    check(hipMalloc(&p, n));
    allocations.push_back(p);
    return p;
}
template <class V> void send(void* p, const V& v) {
    check(hipMemcpy(p, v.data(), v.size() * sizeof(v[0]), hipMemcpyHostToDevice));
}
RadTensor make(int dt, std::initializer_list<int> ds) {
    RadTensor t{};
    t.rank = ds.size();
    t.dtype = dt;
    int l = 1;
    for (int i = t.rank - 1; i >= 0; --i) {
        t.shape[i] = ds.begin()[i];
        t.stride[i] = l;
        l *= t.shape[i];
    }
    int bytes = dt == RAD_FP4E2M1                ? l / 2
                : dt == RAD_F8E4M3               ? l
                : dt == RAD_F32 || dt == RAD_I32 ? 4 * l
                                                 : 2 * l;
    t.data = buf(bytes);
    std::mt19937 rng(42 + allocations.size());
    if (dt == RAD_BF16 || dt == RAD_U16) {
        std::vector<B> v(l);
        for (auto& a : v) {
            int32_t u = static_cast<int32_t>(rng());
            a = dt == RAD_BF16 ? rad_f32_to_bf16(float(u % 113) * .017f)
                               : (125 + (uint32_t(u) % 4)) | ((uint32_t(u) & 255) << 8);
        }
        send(t.data, v);
    } else if (dt == RAD_F32) {
        std::vector<float> v(l);
        for (auto& a : v)
            a = (int(rng() % 113) - 56) * .017f;
        send(t.data, v);
    } else if (dt == RAD_I32) {
        check(hipMemset(t.data, 0, bytes));
    } else {
        std::vector<uint8_t> v(bytes);
        for (auto& a : v) {
            int u = rng();
            a = dt == RAD_F8E4M3 ? rad_f32_to_fp8e4m3(float(u % 13) * .125f) : u & 255;
        }
        send(t.data, v);
    }
    return t;
}
RadTensor ints(std::initializer_list<int> ds, const std::vector<int>& v) {
    auto t = make(RAD_I32, ds);
    send(t.data, v);
    return t;
}
void run(const char* name, LaunchFn launch_kernel, int M, int keys, std::vector<RadTensor> ts,
         std::vector<RadParam> pp, int window = 0) {
    RadArgs a{};
    a.t = ts.data();
    a.n_t = ts.size();
    a.p = pp.data();
    a.n_p = pp.size();
    a.kv_used_max_h = keys;
    if (launch_kernel == r4d_rad_inkling_attention && r4d_rad_inkling_attention_scratch) {
        a.scratch_bytes = r4d_rad_inkling_attention_scratch(&a);
    } else if (launch_kernel == r4d_rad_inkling_block_attn) {
        a.scratch_bytes = r4d_rad_inkling_block_attn_scratch(&a);
    } else if (launch_kernel == r4d_rad_inkling_markov) {
        a.scratch_bytes = r4d_rad_inkling_markov_scratch(&a);
    }
    if (a.scratch_bytes)
        a.scratch = buf(a.scratch_bytes);
    auto launch = [&] {
        int rc = launch_kernel(&a, nullptr);
        if (rc) {
            std::fprintf(stderr, "%s failed (%d)\n", name, rc);
            std::exit(2);
        }
    };

    // Time only enqueued work. Transfers, fixture construction and scratch
    // allocation are outside events.
    int it = (M >= 128 && keys >= 1024) ? 2 : 10;
    hipEvent_t start, end;
    check(hipEventCreate(&start));
    check(hipEventCreate(&end));
    std::vector<float> samples;
    for (int trial = 0; trial < 5; ++trial) {
        launch();
        check(hipEventRecord(start));
        for (int i = 0; i < it; ++i)
            launch();
        check(hipEventRecord(end));
        check(hipEventSynchronize(end));
        float ms;
        check(hipEventElapsedTime(&ms, start, end));
        samples.push_back(ms * 1000 / it);
    }
    std::sort(samples.begin(), samples.end());
    printf("%s,%d,%d,%d,%.3f\n", name, M, keys, window, samples[2]);
    fflush(stdout);
    check(hipEventDestroy(start));
    check(hipEventDestroy(end));
    for (void* p : allocations)
        check(hipFree(p));
    allocations.clear();
}
void attn(int M, int K, int W) {
    const int H = 24, D = 128, R = 16, P = 16, E = 1024, blocks = (K + P - 1) / P;
    std::vector<int> bt(blocks);
    std::iota(bt.rbegin(), bt.rend(), 0);
    run(CASE(inkling_attention), M, K,
        {make(RAD_BF16, {M, H * D}), make(RAD_BF16, {M, H * R}), make(RAD_BF16, {M, H}),
         make(RAD_BF16, {R, E}), make(RAD_BF16, {blocks, 8, P, 256}), ints({1, blocks}, bt),
         ints({1}, {K}), ints({2}, {0, M}), make(RAD_BF16, {M, H * D})},
        {RAD_INT("heads", H), RAD_INT("rel", R), RAD_INT("extent", E), RAD_INT("window", W)}, W);
}
void moe(int M, bool down, bool skew) {
    const int K = down ? 1152 : 2304, N = 2304, E = 128, T = M * 8, ar = down ? T : M;
    auto expert = [skew](int i) { return skew ? (i % 8) * 15 + 1 : (i * 47) % 128; };
    auto weight = [&](int type) {
        int columns = type == RAD_U16 ? K / 32 : K;
        auto tensor = make(type, {E / 2, N, columns});
        if (skew) {
            int bytes = type == RAD_U16 ? 2 * N * columns : N * columns / 2;
            std::vector<void*> pointers(E / 2);
            for (int i = 0; i < E / 2; ++i)
                pointers[i] = static_cast<char*>(tensor.data) + size_t(i) * bytes;
            tensor.data = buf(pointers.size() * sizeof(void*));
            send(tensor.data, pointers);
            tensor.stride[0] = 0;
        }
        return tensor;
    };
    std::vector<int> sorted(T), off(E + 1, 0);
    for (int i = 0; i < T; ++i)
        ++off[1 + expert(i)];
    std::partial_sum(off.begin(), off.end(), off.begin());
    auto write = off;
    for (int i = 0; i < T; ++i)
        sorted[write[expert(i)]++] = i;
    run(skew ? "moe_mxfp4_skew" : "moe_mxfp4", r4d_rad_moe_mxfp4, M, K,
        {make(RAD_F8E4M3, {ar, K}), make(RAD_F32, {ar, K / 128}), weight(RAD_FP4E2M1),
         weight(RAD_U16), ints({T}, sorted), ints({E + 1}, off), weight(RAD_FP4E2M1),
         weight(RAD_U16), make(RAD_BF16, {T, N})},
        {RAD_INT("N", N), RAD_INT("K", K), RAD_INT("n_expert", E), RAD_INT("top_k", 8),
         RAD_INT("parts", down ? 1 : 2), RAD_INT("group", 128), RAD_STR("dtype", "m2xfp4"),
         RAD_STR("a_order", down ? "sorted" : "token")});
}
void elementwise(int M) {
    const int N = 2304;
    auto mat = [&](int n) { return make(RAD_BF16, {M, n}); };
    auto pos = make(RAD_I32, {M});
    run(CASE(inkling_clip), M, 128, {mat(3072), make(RAD_BF16, {3072}), pos},
        {RAD_INT("n", 3072), RAD_INT("dim", 128), RAD_F64("cap", 8), RAD_F64("alpha", .1),
         RAD_F64("floor", 8192)});
    run(CASE(inkling_clip), M, 16, {mat(384), make(RAD_BF16, {384}), make(RAD_I32, {M})},
        {RAD_INT("n", 384), RAD_INT("dim", 16), RAD_F64("cap", 8)});
    for (int depth : {1, 3, 5}) {
        std::vector<RadTensor> states(5);
        for (int i = 0; i < depth; ++i)
            states[i] = mat(N);
        states.push_back(make(RAD_F32, {N}));
        states.push_back(mat(N));
        run(CASE(inkling_mix), M, depth, states, {RAD_INT("n", N), RAD_INT("query", 0)});
    }
    run(CASE(inkling_control), M, 0, {mat(N), mat(N), mat(N), mat(N), mat(N)}, {RAD_INT("n", N)});
    run(CASE(situ), M * 8, 0, {make(RAD_BF16, {M * 8, 2304}), make(RAD_BF16, {M * 8, 1152})},
        {RAD_INT("n", 1152), RAD_F64("gate_cap", 4), RAD_F64("up_cap", 25)});
    for (bool dyn : {false, true}) {
        int n = dyn ? 1024 : N;
        run(CASE(inkling_conv), M, dyn,
            {mat(n), make(RAD_BF16, {4, n}), dyn ? mat(4 * n / 128) : RadTensor{},
             make(RAD_BF16, {1, n, 3}), ints({2}, {0, M}), ints({1}, {0}), ints({1}, {0}), mat(n)},
            {RAD_INT("n", n), RAD_INT("dim", 128)});
    }
}
void vision(int M) {
    auto mat = [M](int n) { return make(RAD_BF16, {M, n}); };
    int n = 1024, grid = static_cast<int>(std::sqrt(M));
    std::vector<int> xy(2 * M, 3), coords(4 * M, grid);
    for (int i = 0; i < M; ++i) {
        coords[i] = i / grid;
        coords[i + M] = i % grid;
    }
    run(CASE(inkling_image_rope), M, 0, {mat(3 * n), ints({2 * M}, xy)}, {RAD_INT("n", n)});
    run(CASE(scaled_residual), M, 0, {mat(n), mat(n), make(RAD_BF16, {n})}, {RAD_INT("n", n)});
    run(CASE(inkling_image_stem), M, 0,
        {mat(n), ints({4, M}, coords), ints({2}, {0, M}), make(RAD_BF16, {n}), make(RAD_BF16, {n}),
         make(RAD_BF16, {32, 32, n}), make(RAD_BF16, {M + 1, n}), make(RAD_I32, {2}),
         make(RAD_I32, {M}), make(RAD_I32, {2 * (M + 1)})},
        {RAD_INT("n", n), RAD_INT("side", 32)});
}
void dspark() {
    const int E = 2304, R = 256, V = 200058, Q = 3072;
    auto bf = [](int rows, int cols) { return make(RAD_BF16, {rows, cols}); };
    for (int m : {1, 8, 256}) {
        run(CASE(inkling_draft_mix), m, 0,
            {bf(m, E), bf(m, E), bf(m, E), bf(m, E), bf(4, 4), make(RAD_BF16, {E}), {}, bf(m, E)},
            {RAD_INT("n", E), RAD_INT("query", 0)});
    }
    for (int block : {8, 16}) {
        const int depth = block - 1;
        // Anchor lookup touches a single vocabulary row.
        run(CASE(inkling_draft_embed), block, 0,
            {ints({block}, std::vector<int>(block)), bf(1, E), make(RAD_BF16, {E}),
             make(RAD_BF16, {E}), bf(block, E)},
            {RAD_INT("n", E)});
        for (int k : {128, 4998, 16384}) {
            attn(block, k, 0);
            attn(block, k, 1024);
            int pages = (k + 15) / 16;
            std::vector<int> table(pages);
            std::iota(table.rbegin(), table.rend(), 0);
            for (int window : {0, 1024}) {
                run(CASE(inkling_block_attn), block, k,
                    {bf(block, Q), make(RAD_BF16, {pages, 8, 16, 256}), ints({1, pages}, table),
                     ints({1}, {k}), ints({2}, {0, block}), bf(block, Q)},
                    {RAD_INT("heads", 24), RAD_INT("window", window)}, window);
            }
        }
        run(CASE(inkling_markov), depth, V,
            {bf(depth, E), bf(block, E), make(RAD_F32, {depth, V}), ints({1}, {97}),
             ints({1}, {12}), bf(V, R), bf(3 * R, 2 * (E + R)), make(RAD_BF16, {3 * R}), bf(V, R),
             make(RAD_BF16, {V}), make(RAD_I32, {1, depth})},
            {RAD_INT("n", E), RAD_INT("vocab", V), RAD_F64("cap", 30)});
    }
}
int main(int argc, char** argv) {
    hipDeviceProp_t prop;
    check(hipGetDeviceProperties(&prop, 0));
    fprintf(stderr, "Device %s %s\n", prop.name, prop.gcnArchName);
    puts("operation,rows,case,window,median_us");
    std::string mode = argc > 1 ? argv[1] : "all";
    if (mode != "all" && mode != "attention" && mode != "elementwise" && mode != "moe" &&
        mode != "dspark") {
        fprintf(stderr, "expected attention, elementwise, moe, dspark or all\n");
        return 1;
    }
    if (mode == "dspark" || mode == "all")
        dspark();
    if (mode == "all" || mode == "attention") {
        for (int k : {32, 128, 1024, 4998, 16384})
            attn(1, k, 0);
        attn(1, 4998, 1024);
        attn(4, 1024, 0);
        attn(256, 256, 0);
        attn(256, 4998, 1024);
        attn(256, 4998, 0);
    }
    if (mode == "all" || mode == "elementwise") {
        elementwise(1);
        elementwise(256);
        vision(256);
        vision(1024);
    }
    if (mode == "all" || mode == "moe")
        for (int m : {1, 4, 8, 256})
            for (bool down : {false, true})
                moe(m, down, false);
    if (mode == "all" || mode == "moe")
        for (int m : {1, 5, 32, 256})
            for (bool down : {false, true})
                moe(m, down, true);
}
