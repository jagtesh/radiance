#include "rad_test.h"
#include "gen/qwen_torch_noise.h"
#include <cstring>

static uint64_t fnv_bytes(const std::vector<float>& data) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (float value : data) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof bits);
        for (int i = 0; i < 4; ++i) {
            h ^= (bits >> (8 * i)) & 255u;
            h *= UINT64_C(1099511628211);
        }
    }
    return h;
}

TEST(qwen_torch_cpu_noise_matches_installed_pytorch_avx2) {
#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__) && !defined(__clang__)
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        bool rejected = false;
        try { rad::gen::qwen::torch_cpu_noise(0, 1, 1); }
        catch (const std::runtime_error&) { rejected = true; }
        CHECK(rejected);
        return;
    }
    // FNV-1a over little-endian f32 [H,W,C] bytes from torch 2.14.1+rocm7.14,
    // CPU AVX2 torch.randn([1,64,H,W], seed).permute(0,2,3,1).contiguous().
    struct Case { uint64_t seed; int h, w; uint64_t hash; };
    const Case cases[] = {{0, 1, 1, UINT64_C(0x2f1418a4f008d808)},
        {42, 4, 4, UINT64_C(0x5e3cdb3c006e045e)},
        {UINT64_C(1234567890123), 7, 9, UINT64_C(0x06021dce13a0b362)},
        {UINT64_C(9007199254740991), 96, 96, UINT64_C(0xb7e253f5cb3a8a74)}};
    for (const auto& c : cases) {
        auto result = rad::gen::qwen::torch_cpu_noise(c.seed, c.h, c.w);
        CHECK_EQ(result.size(), size_t(c.h * c.w * 64));
        CHECK_EQ(fnv_bytes(result), c.hash);
    }
    CHECK(rad::gen::qwen::torch_cpu_noise(42,4,4) ==
          rad::gen::qwen::torch_cpu_noise(UINT64_C(4294967338),4,4));
#else
    bool rejected = false;
    try { rad::gen::qwen::torch_cpu_noise(0, 1, 1); }
    catch (const std::runtime_error&) { rejected = true; }
    CHECK(rejected);
#endif
    bool invalid = false;
    try { rad::gen::qwen::torch_cpu_noise(0, 97, 1); }
    catch (const std::invalid_argument&) { invalid = true; }
    CHECK(invalid);
}
RAD_TEST_MAIN()
