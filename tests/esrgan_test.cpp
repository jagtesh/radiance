#include "../arch/esrgan/esrgan.h"
#include "plugin/registry.h"
#include "rad_test.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>

using namespace rad;
using namespace rad::gen::esrgan;

namespace {

mm::FrameRGBA source(int w, int h) {
    mm::FrameRGBA f{w, h, std::vector<uint8_t>(size_t(w) * h * 4)};
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            auto* p = f.rgba.data() + (size_t(y) * w + x) * 4;
            p[0] = (37 * x + 11 * y + 7) % 256;
            p[1] = (23 * x + 53 * y + 73) % 256;
            p[2] = (89 * x + 13 * y + 3) % 256;
            p[3] = (61 * x + 71 * y + 19) % 256;
        }
    }
    return f;
}

int pixel(const mm::FrameRGBA& f, int x, int y, int c) { return f.rgba[(size_t(y) * f.w + x) * 4 + c]; }

} // namespace

TEST(esrgan_tiles_follow_comfy_order_and_feather_clamped_rgb) {
    auto input = source(96, 67);
    const std::atomic<bool> cancel{false};
    mm::FrameRGBA output;
    std::string why;
    int calls = 0;
    const auto mock = [&](std::span<const float> rgb, int w, int h, const auto&, auto* out, auto*) {
        const int id = calls++;
        const int x = id % 2 * 32, y = id / 2 * 32;
        CHECK_EQ(w, 64);
        CHECK_EQ(h, id < 2 ? 64 : 35);
        CHECK_EQ(rgb.size(), size_t(w) * h * 3);
        CHECK_EQ(rgb[0], pixel(input, x, y, 0) / 255.0f);
        out->resize(size_t(w) * h * kScale * kScale * 3);
        for (size_t p = 0; p < out->size(); p += 3) {
            (*out)[p] = 0.25f * (id + 1);
            (*out)[p + 1] = id % 2 ? 1.0f : -1.0f;
            (*out)[p + 2] = 1.25f;
        }
        return RAD_OK;
    };
    REQUIRE_EQ(upscale(input, 64, mock, cancel, &output, &why), RAD_OK);
    CHECK_EQ(calls, 4);
    CHECK_EQ(output.w, 384);
    CHECK_EQ(output.h, 268);
    CHECK_EQ(pixel(output, 0, 0, 0), 63);
    CHECK_EQ(pixel(output, 383, 267, 0), 255);
    CHECK_EQ(pixel(output, 191, 127, 0), int((65 * 0.25 + 64 * 0.5) / 129 * 255));
    CHECK_EQ(pixel(output, 191, 127, 1), int(64.0 / 129 * 255));
    CHECK_EQ(pixel(output, 191, 127, 2), 255);
    CHECK_EQ(pixel(output, 0, 0, 3), pixel(input, 0, 0, 3));
    CHECK_EQ(pixel(output, 383, 267, 3), pixel(input, 95, 66, 3));
}

TEST(esrgan_alpha_uses_half_pixel_bilinear_and_png_truncation) {
    mm::FrameRGBA input{2, 2, {0, 0, 0, 0, 0, 0, 0, 128, 0, 0, 0, 128, 0, 0, 0, 255}};
    const std::atomic<bool> cancel{false};
    mm::FrameRGBA output;
    const auto mock = [](auto, int w, int h, const auto&, auto* out, auto*) {
        out->assign(size_t(w) * h * kScale * kScale * 3, 0.5f);
        return RAD_OK;
    };
    REQUIRE_EQ(upscale(input, kTile, mock, cancel, &output, nullptr), RAD_OK);
    CHECK_EQ(pixel(output, 1, 1, 3), 0);
    CHECK_EQ(pixel(output, 2, 0, 3), 16);
    CHECK_EQ(pixel(output, 0, 2, 3), 16);
    CHECK_EQ(pixel(output, 2, 2, 3), 31);
    CHECK_EQ(pixel(output, 7, 7, 3), 255);
    CHECK_EQ(pixel(output, 2, 2, 0), 127);
}

TEST(esrgan_rejects_invalid_geometry_and_discards_incomplete_results) {
    std::atomic<bool> cancel{false};
    mm::FrameRGBA output{1, 1, {1, 2, 3, 4}};
    std::string why;
    const auto mock = [](auto, int w, int h, const auto&, auto* out, auto*) {
        out->assign(size_t(w) * h * kScale * kScale * 3, std::numeric_limits<float>::quiet_NaN());
        return RAD_OK;
    };
    CHECK_EQ(upscale({1025, 1024, {}}, kTile, mock, cancel, &output, &why), RAD_E_SHAPE);
    CHECK_EQ(upscale(source(2, 2), kOverlap, mock, cancel, &output, &why), RAD_E_INVAL);
    CHECK_EQ(upscale(source(2, 2), kTile, mock, cancel, &output, &why), RAD_E_INVAL);
    CHECK(why.find("nonfinite") != std::string::npos);
    cancel = true;
    CHECK_EQ(upscale(source(2, 2), kTile, mock, cancel, &output, &why), RAD_E_CANCELLED);
    CHECK_EQ(output.w, 1);
    CHECK(output.rgba == std::vector<uint8_t>({1, 2, 3, 4}));
}

TEST(esrgan_original_checkpoint_matches_spandrel_cpu_pixels) {
    const char* path = std::getenv("RAD_TEST_ESRGAN_PTH");
    if (!path || !*path) SKIP("RAD_TEST_ESRGAN_PTH names no checkpoint");
    const char* home = std::getenv("RADIANCE_HOME");
    REQUIRE(home && *home);
    std::ifstream file(std::string(RAD_GOLDEN_FIXTURES) + "/esrgan_spandrel_cpu.rgba", std::ios::binary);
    const std::vector<uint8_t> expected((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    REQUIRE_EQ(expected.size(), size_t(6912));

    const std::atomic<bool> cancel{false};
    const std::array<std::pair<int, int>, 2> sizes{{{1, 3}, {3, 35}}};
    constexpr const char* libraries[] = {
        "libref",
#if defined(RAD_ESRGAN_TEST_AVX)
        "libavx",
#endif
    };
    for (const char* lib : libraries) {
        Registry registry;
        registry.set_no_device_code(true);
        REQUIRE_EQ(registry.load_plugin(std::string(home) + "/kernels/" + lib + ".so", 0), RAD_OK);
        REQUIRE_EQ(registry.check_complete(), RAD_OK);
        Model model;
        std::string why;
        const int loaded = model.load(path, registry, &why);
        if (loaded < 0) std::fprintf(stderr, "%s\n", why.c_str());
        REQUIRE_EQ(loaded, RAD_OK);
        size_t at = 0;
        for (const auto& [w, h] : sizes) {
            mm::FrameRGBA output;
            const int status = model.upscale(source(w, h), cancel, &output, &why);
            if (status < 0) std::fprintf(stderr, "%s\n", why.c_str());
            REQUIRE_EQ(status, RAD_OK);
            CHECK_EQ(output.w, w * kScale);
            CHECK_EQ(output.h, h * kScale);
            REQUIRE_EQ(output.rgba.size(), size_t(w) * h * kScale * kScale * 4);
            int rgb_max = 0, alpha_max = 0, different = 0;
            for (size_t i = 0; i < output.rgba.size(); ++i) {
                const int error = std::abs(int(output.rgba[i]) - expected[at + i]);
                int& max = i % 4 == 3 ? alpha_max : rgb_max;
                max = std::max(max, error);
                different += error != 0;
            }
            std::fprintf(stderr, "    %s %dx%d: RGB max error %d, alpha max error %d, %d/%zu differing bytes\n",
                         lib, w, h, rgb_max, alpha_max, different, output.rgba.size());
            CHECK(rgb_max <= 1);
            CHECK_EQ(alpha_max, 0);
            at += output.rgba.size();
        }
    }
}

RAD_TEST_MAIN()
