// Model-free device test of the candidate plugin's i32 cast row. Run only under the GPU lock.
#include "rad_abi.h"
#include "rad_device.h"
#include "device/device.h"
#include <dlfcn.h>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static void check(int rc) {
    if (rc < 0) throw std::runtime_error(std::string("device error: ") + rad_dev_last_error());
}
static RadParam integer(const char* key, int value) {
    RadParam p{}; p.key = key; p.kind = RAD_P_INT; p.ival = value; return p;
}
static RadParam string(const char* key, const char* value) {
    RadParam p{}; p.key = key; p.kind = RAD_P_STR; p.sval = value; return p;
}
static RadTensor tensor(void* data, int rows, int cols, int pitch) {
    RadTensor t{}; t.data = data; t.dtype = RAD_I32; t.rank = 2;
    t.shape[0] = rows; t.shape[1] = cols; t.stride[0] = pitch; t.stride[1] = 1;
    return t;
}
int main(int argc, char** argv) {
    try {
        if (argc != 2) { std::fprintf(stderr, "usage: native_i32_copy CANDIDATE_LIBR4D\n"); return 2; }
        void* plugin = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!plugin) throw std::runtime_error(dlerror());
        auto count = (int (*)())dlsym(plugin, "rad_kernel_count");
        auto at = (const RadKernelInfo* (*)(int))dlsym(plugin, "rad_kernel_at");
        if (!count || !at) throw std::runtime_error("missing kernel catalogue");
        const RadKernelInfo* row = nullptr;
        for (int i = 0; i < count(); ++i) {
            const auto* r = at(i);
            if (r && r->name && std::strcmp(r->name, "cast_i32_i32") == 0) {
                if (row) throw std::runtime_error("duplicate row");
                row = r;
            }
        }
        if (!row || !row->op || std::strcmp(row->op, "cast") || !row->launch ||
            row->domain != RAD_DOMAIN_DEVICE) throw std::runtime_error("i32 cast row missing or invalid");
        check(rad_dev_set(0));
        if (rad::device_is_host() || std::strcmp(rad::device_backend_name(), "aql"))
            throw std::runtime_error("native AQL required");
        RadStream stream = nullptr;
        check(rad_stream_create(&stream, 0));
        constexpr int m = 7, n = 32, src_pitch = 39, dst_pitch = 43, src_off = 3, dst_off = 5;
        constexpr int32_t sentinel = 0x5192537a;
        const int32_t values[] = {0, 248319, INT32_MIN, INT32_MAX, -1, -123456789, 42};
        std::vector<int32_t> source(m * src_pitch, sentinel), dest(m * dst_pitch, sentinel);
        for (int r = 0; r < m; ++r)
            for (int c = 0; c < n; ++c) source[r * src_pitch + src_off + c] = values[(r * n + c) % 7];
        void* d_src = rad_dev_alloc(source.size() * 4, RAD_MEM_DEVICE);
        void* d_dst = rad_dev_alloc(dest.size() * 4, RAD_MEM_DEVICE);
        if (!d_src || !d_dst) throw std::runtime_error("device allocation failed");
        check(rad_memcpy_async(d_src, source.data(), source.size() * 4, stream));
        check(rad_memcpy_async(d_dst, dest.data(), dest.size() * 4, stream));
        RadTensor t[] = {tensor((int32_t*)d_src + src_off, m, n, src_pitch),
                         tensor((int32_t*)d_dst + dst_off, m, n, dst_pitch)};
        RadParam p[] = {integer("M", m), integer("n", n), string("from", "i32"), string("to", "i32")};
        RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = 4; a.world_size = 1;
        check(row->launch(&a, stream));
        std::vector<int32_t> got(dest.size()), source_after(source.size());
        check(rad_memcpy_async(got.data(), d_dst, got.size() * 4, stream));
        check(rad_memcpy_async(source_after.data(), d_src, source_after.size() * 4, stream));
        check(rad_stream_sync(stream));
        bool ok = source_after == source;
        for (int r = 0; r < m; ++r) for (int c = 0; c < dst_pitch; ++c) {
            const int32_t want = c >= dst_off && c < dst_off + n
                ? source[r * src_pitch + src_off + c - dst_off] : sentinel;
            if (got[r * dst_pitch + c] != want) {
                std::fprintf(stderr, "mismatch row=%d column=%d got=%d want=%d\n", r, c,
                             got[r * dst_pitch + c], want); ok = false;
            }
        }
        rad_dev_free(d_src, RAD_MEM_DEVICE); rad_dev_free(d_dst, RAD_MEM_DEVICE);
        rad_stream_destroy(stream);
        std::printf("cast_i32_i32 registration and pitched byte parity: %s; device bytes=%zu\n",
                    ok ? "PASS" : "FAIL", (source.size() + dest.size()) * sizeof(int32_t));
        return ok ? 0 : 1;
    } catch (const std::exception& e) { std::fprintf(stderr, "native_i32_copy: %s\n", e.what()); return 1; }
}
