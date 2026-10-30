// Model-free edge-scale fixture. Execution belongs to the serialized GPU worker.
#include "rad_abi.h"
#include "rad_device.h"
#include "device/device.h"

#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static void check(int rc) {
    if (rc < 0) throw std::runtime_error(std::string("device error: ") + rad_dev_last_error());
}
static RadParam integer(const char* k, int v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p;
}
static RadParam string(const char* k, const char* v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p;
}
static RadTensor matrix(void* p, uint32_t type, int rows, int cols, int pitch) {
    RadTensor t{}; t.data = p; t.dtype = type; t.rank = 2; t.shape[0] = rows; t.shape[1] = cols;
    t.stride[0] = pitch; t.stride[1] = 1; return t;
}
static RadTensor vector(void* p, uint32_t type, int n) {
    RadTensor t{}; t.data = p; t.dtype = type; t.rank = 1; t.shape[0] = n; t.stride[0] = 1; return t;
}
/* Inputs below are exact binary fractions in bf16. The reference therefore has the same f32
 * accumulation order-independent value as the kernel while still making the winning path depend
 * on the edge scale and on the previous step's chosen token. */
static float pred_value(int token) { return static_cast<float>(1 + token % 4) / 256.0f; }
static float succ_value(int token) { return static_cast<float>(token % 4) / 4.0f; }
static uint16_t bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    return static_cast<uint16_t>(bits >> 16);
}

static void run(const RadKernelInfo* row, RadStream stream, float first_scale, float later_scale) {
    constexpr int m = 2, steps = 7, k = 4, rank = 256, vocab = 64;
    constexpr int pitch = 8, out_pitch = 9, astride = steps + 1;
    const int rows = m * steps;
    std::vector<int32_t> cand(rows * pitch, -1), anchor(m * astride, 7), out(m * out_pitch, -99);
    std::vector<float> unary(rows * pitch, -100.0f);
    std::vector<uint16_t> hp(rows * rank, bf16(1.0f));
    std::vector<uint16_t> pred(vocab * rank), succ(vocab * rank);
    for (int token = 0; token < vocab; ++token)
        for (int r = 0; r < rank; ++r) {
            pred[token * rank + r] = bf16(pred_value(token));
            succ[token * rank + r] = bf16(succ_value(token));
        }
    anchor[0] = 2;
    anchor[astride] = 3;
    for (int row_i = 0; row_i < rows; ++row_i)
        for (int c = 0; c < k; ++c) {
            const int token = (row_i * 7 + c * 5 + 1) % vocab;
            cand[row_i * pitch + c] = token;
            /* Different exact slopes put rows on different sides of their crossover as scale
             * changes, rather than merely testing scale zero versus nonzero. */
            unary[row_i * pitch + c] = static_cast<float>((3 - c) * (1 + row_i % 3)) / 2.0f;
        }

    std::vector<int32_t> expected(m * steps, -1);
    for (int s = 0; s < m; ++s) {
        int pid = anchor[s * astride];
        for (int l = 0; l < steps; ++l) {
            const int row_i = s * steps + l;
            int best = 0;
            float best_score = -INFINITY;
            for (int c = 0; c < k; ++c) {
                const int token = cand[row_i * pitch + c];
                const float edge = rank * pred_value(pid) * succ_value(token);
                const float scale = l == 0 ? first_scale : later_scale;
                const float score = unary[row_i * pitch + c] + scale * edge;
                if (score > best_score) { best_score = score; best = c; }
            }
            pid = cand[row_i * pitch + best];
            expected[s * steps + l] = pid;
        }
    }

    std::vector<void*> allocated;
    auto upload = [&](const void* src, size_t bytes) {
        void* dst = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
        if (!dst) throw std::runtime_error("device allocation failed");
        allocated.push_back(dst);
        check(rad_memcpy_async(dst, src, bytes, stream));
        return dst;
    };
    void* dc = upload(cand.data(), cand.size() * sizeof cand[0]);
    void* du = upload(unary.data(), unary.size() * sizeof unary[0]);
    void* dh = upload(hp.data(), hp.size() * sizeof hp[0]);
    void* da = upload(anchor.data(), anchor.size() * sizeof anchor[0]);
    void* dp = upload(pred.data(), pred.size() * sizeof pred[0]);
    void* ds = upload(succ.data(), succ.size() * sizeof succ[0]);
    void* dout = upload(out.data(), out.size() * sizeof out[0]);
    RadTensor tensors[] = {
        matrix(dc, RAD_I32, rows, k, pitch), matrix(du, RAD_F32, rows, k, pitch),
        matrix(dh, RAD_BF16, rows, rank, rank), vector(da, RAD_I32, m * astride),
        matrix(dp, RAD_BF16, vocab, rank, rank), matrix(ds, RAD_BF16, vocab, rank, rank),
        matrix(dout, RAD_I32, m, out_pitch, out_pitch),
    };
    RadParam params[] = {
        integer("M", m), integer("steps", steps), integer("top_k", k), integer("rank", rank),
        integer("n_vocab", vocab), integer("anchor_stride", astride), string("dtype", "bf16"),
    };
    RadArgs args{}; args.t = tensors; args.n_t = 7; args.p = params; args.n_p = 7; args.world_size = 1;
    check(row->launch(&args, stream));
    check(rad_memcpy_async(out.data(), dout, out.size() * sizeof out[0], stream));
    check(rad_stream_sync(stream));
    bool ok = true;
    for (int s = 0; s < m; ++s)
        for (int l = 0; l < out_pitch; ++l) {
            const int32_t want = l < steps ? expected[s * steps + l] : -99;
            if (out[s * out_pitch + l] != want) {
                std::fprintf(stderr, "first=%g later=%g seq=%d pos=%d got=%d expected=%d\n",
                             first_scale, later_scale, s, l, out[s * out_pitch + l], want);
                ok = false;
            }
        }
    for (void* p : allocated) rad_dev_free(p, RAD_MEM_DEVICE);
    if (!ok) throw std::runtime_error("scaled selector differs from exact reference");
    std::printf("PASS edge_scale_first=%g edge_scale_later=%g M=%d steps=%d K=%d "
                "candidate_pitch=%d output_pitch=%d\n",
                first_scale, later_scale, m, steps, k, pitch, out_pitch);
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            std::fprintf(stderr, "usage: native_dflash_scale LIBR4D EDGE_SCALE\n");
            return 2;
        }
        char* end = nullptr;
        const float first_scale = std::strtof(argv[2], &end);
        const bool pair = end && *end == ',';
        char* later_end = end;
        const float later_scale = pair ? std::strtof(end + 1, &later_end) : first_scale;
        if (end == argv[2] || (pair ? later_end == end + 1 || *later_end : *end) ||
            !std::isfinite(first_scale) || !std::isfinite(later_scale) ||
            first_scale < 0.0f || first_scale > 4.0f || later_scale < 0.0f || later_scale > 4.0f)
            throw std::runtime_error("edge scale must be SCALE or FIRST,LATER with values in [0,4]");
        if (setenv("RADIANCE_EXP_DFLASH_EDGE_SCALE", argv[2], 1) != 0)
            throw std::runtime_error("setenv failed");
        void* plugin = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!plugin) throw std::runtime_error(dlerror());
        auto count = reinterpret_cast<int (*)()>(dlsym(plugin, "rad_kernel_count"));
        auto at = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(plugin, "rad_kernel_at"));
        if (!count || !at) throw std::runtime_error("missing catalogue");
        const RadKernelInfo* row = nullptr;
        for (int i = 0; i < count(); ++i) {
            const auto* candidate = at(i);
            if (candidate && candidate->name && !std::strcmp(candidate->name, "dflash_select_bf16")) {
                if (row) throw std::runtime_error("duplicate selector row");
                row = candidate;
            }
        }
        if (!row || !row->launch || !row->op || std::strcmp(row->op, "dflash_select") ||
            row->domain != RAD_DOMAIN_DEVICE)
            throw std::runtime_error("selector row unavailable");
        check(rad_dev_set(0));
        if (rad::device_is_host() || std::strcmp(rad::device_backend_name(), "aql"))
            throw std::runtime_error("native AQL required");
        RadStream stream = nullptr;
        check(rad_stream_create(&stream, 0));
        run(row, stream, first_scale, later_scale);
        rad_stream_destroy(stream);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "native_dflash_scale: %s\n", e.what());
        return 1;
    }
}
