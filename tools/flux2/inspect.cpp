/* Read-only production GGUF admission probe. No GPU, Python or tensor conversion. */
#include "../../arch/flux2/flux2.h"
#include <cstdio>
#include <map>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: flux2-inspect /path/to/flux-2-klein-4b-Q4_K_M.gguf\n");
        return 2;
    }
    try {
        rad::GgufFile file;
        if (file.open(argv[1]) != RAD_OK) return 1;
        const auto bound = rad::flux2::bind_checkpoint(file);
        std::map<uint32_t, size_t> count;
        uint64_t bytes = 0;
        for (const auto& t : bound) { ++count[t.ggml_type]; bytes += t.bytes.size(); }
        std::printf("checkpoint_profile=flux2-klein-4b-q4_k_m\ntensors=%zu\npayload_bytes=%llu\n",
                    bound.size(), static_cast<unsigned long long>(bytes));
        for (auto [type, n] : count) std::printf("dtype.%s=%zu\n", rad::gguf_dtype(type)->name, n);
        std::printf("sigmas.1024x1024.four_steps=");
        for (float s : rad::flux2::schedule(4, 1024, 1024)) std::printf(" %.9g", s);
        std::printf("\nexecution=unsupported-device-graph-and-kernels-pending\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
