/* upscale_driver_test.cpp -- the upscaler's pass driver (core/gen/upscale_driver.h). The plugin's
 * side of each pass is played by the test: it reads the tile the driver uploaded and writes an
 * output where the driver reads back, as the engine's pass loop would move them.
 */
#include "sched_fakes.h"

using namespace sched_fake;

#include "gen/upscale_driver.h"
#include "../arch/esrgan/esrgan.h"
#include "rad_plugin.h"

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

using namespace rad;

namespace {

struct UpscaleFixture {
    Program prog;
    gen::UpscaleDriver drv;
    UpscaleFixture(int64_t tile = 16) {
        prog.upscale_gen.scale = 4;
        prog.upscale_gen.tile = tile;
        prog.upscale_gen.overlap = 4;
        prog.upscale_gen.max_pixels = 1 << 20;
        prog.upscale_gen.in = 1;
        prog.upscale_gen.out = 2;
        prog.ugen_name = "test";
    }
    int start() { return drv.init(prog, 1); }

    /* The engine thread for one pass, the plugin a nearest-neighbour 4x: the tile's uploaded
     * pixels, read back at their row pitch. Returns false when no pass was staged. */
    bool serve_one(int step, int* w = nullptr, int* h = nullptr) {
        const RadBatch* b = drv.next(step);
        if (!b) return false;
        CHECK_EQ(b->gen, (int32_t)RAD_GEN_PASS_UPSCALE);
        const RadUpscaleGenBatch* U = b->ugen_b;
        CHECK(U != nullptr);
        if (!U) return false;
        if (w) *w = U->width;
        if (h) *h = U->height;
        const auto& up = drv.uploads();
        const auto& rb = drv.readbacks();
        CHECK_EQ(up.size(), size_t(1));
        CHECK_EQ(rb.size(), size_t(1));
        if (up.size() != 1 || rb.size() != 1) return false;
        CHECK_EQ(up[0].buf, (rad_buf)1);
        CHECK_EQ(rb[0].buf, (rad_buf)2);
        const int64_t t = prog.upscale_gen.tile, s = 4;
        CHECK_EQ(up[0].bytes, (int64_t)U->height * t * 3 * 2);
        CHECK_EQ(rb[0].bytes, (int64_t)U->height * s * t * s * 3 * 2);
        const uint16_t* in = static_cast<const uint16_t*>(up[0].host);
        uint16_t* out = static_cast<uint16_t*>(rb[0].host);
        for (int64_t y = 0; y < U->height * s; ++y)
            for (int64_t x = 0; x < U->width * s; ++x)
                for (int c = 0; c < 3; ++c)
                    out[(y * t * s + x) * 3 + c] = in[((y / s) * t + x / s) * 3 + c];
        CHECK_OK(drv.done());
        return true;
    }
};

/* A tile is uploaded at the declared row pitch and its output comes back 4x, unpadded. */
TEST(a_tile_round_trips_through_one_pass) {
    UpscaleFixture f;
    CHECK_OK(f.start());
    const int w = 10, h = 6;
    std::vector<float> rgb((size_t)w * h * 3);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = float(i % 17) / 16.0f;
    std::vector<float> out;
    std::atomic<bool> cancel{false};
    int status = 1;
    std::thread req([&] {
        std::string why;
        status = f.drv.run_tile(rgb, w, h, cancel, &out, &why);
    });
    int pw = 0, ph = 0;
    bool ran = false;
    for (int i = 0; i < 100000 && !ran; ++i) {
        ran = f.serve_one(i, &pw, &ph);
        if (!ran) std::this_thread::yield();
    }
    req.join();
    REQUIRE(ran);
    CHECK_EQ(pw, w);
    CHECK_EQ(ph, h);
    CHECK_OK(status);
    REQUIRE_EQ(out.size(), (size_t)w * 4 * h * 4 * 3);
    for (int y = 0; y < h * 4; ++y)
        for (int x = 0; x < w * 4; ++x)
            for (int c = 0; c < 3; ++c) {
                const float want = rad_bf16_to_f32(rad_f32_to_bf16(rgb[((y / 4) * w + x / 4) * 3 + c]));
                CHECK_EQ(out[((size_t)y * w * 4 + x) * 3 + c], want);
            }
    CHECK_EQ(f.drv.queued(), (int64_t)0);
    CHECK_EQ(f.drv.running(), (int64_t)0);
}

/* A whole picture through esrgan::upscale's tiling with the driver as its evaluator matches the
 * same tiling with the evaluator on the host. */
TEST(a_picture_of_several_tiles_matches_the_host_evaluator) {
    UpscaleFixture f(64);
    CHECK_OK(f.start());
    mm::FrameRGBA in;
    in.w = 150;
    in.h = 90;
    in.rgba.resize((size_t)in.w * in.h * 4);
    for (size_t i = 0; i < in.rgba.size(); ++i) in.rgba[i] = uint8_t((i * 37) % 251);
    std::atomic<bool> cancel{false};
    /* bf16 keeps 8 bits: every pixel /255 is not exact, so the host evaluator rounds alike. */
    const gen::esrgan::TileEvaluator host = [](std::span<const float> rgb, int w, int h,
                                               const std::atomic<bool>&, std::vector<float>* out,
                                               std::string*) {
        out->resize((size_t)w * 4 * h * 4 * 3);
        for (int y = 0; y < h * 4; ++y)
            for (int x = 0; x < w * 4; ++x)
                for (int c = 0; c < 3; ++c)
                    (*out)[((size_t)y * w * 4 + x) * 3 + c] =
                        rad_bf16_to_f32(rad_f32_to_bf16(rgb[((y / 4) * w + x / 4) * 3 + c]));
        return RAD_OK;
    };
    mm::FrameRGBA want, got;
    std::string why;
    CHECK_OK(gen::esrgan::upscale(in, 64, host, cancel, &want, &why));
    std::atomic<bool> stop{false};
    int passes = 0;
    std::thread engine([&] {
        for (int i = 0; !stop.load(); ++i)
            if (f.serve_one(i)) ++passes; else std::this_thread::yield();
    });
    const gen::esrgan::TileEvaluator gpu = [&](std::span<const float> rgb, int w, int h,
                                               const std::atomic<bool>& c, std::vector<float>* out,
                                               std::string* e) {
        return f.drv.run_tile(rgb, w, h, c, out, e);
    };
    const int st = gen::esrgan::upscale(in, 64, gpu, cancel, &got, &why);
    stop.store(true);
    engine.join();
    CHECK_OK(st);
    /* 150 x 90 in tiles of 64 overlapping by 32: four columns and two rows of tile starts. */
    CHECK_EQ(passes, 4 * 2);
    CHECK_EQ(got.w, want.w);
    CHECK_EQ(got.h, want.h);
    CHECK(got.rgba == want.rgba);
}

/* A requester waiting on its pass is released, with the reason, when the driver shuts down; later
 * tiles are refused at once, and a cancelled tile is never staged. */
TEST(shutdown_releases_a_waiting_tile_and_refuses_the_rest) {
    UpscaleFixture f;
    CHECK_OK(f.start());
    std::vector<float> rgb(4 * 4 * 3, 0.5f), out;
    std::atomic<bool> cancel{true};
    std::string why;
    CHECK_EQ(f.drv.run_tile(rgb, 4, 4, cancel, &out, &why), (int)RAD_E_CANCELLED);
    CHECK(f.drv.next(0) == nullptr);
    cancel.store(false);
    int status = 1;
    std::thread req([&] {
        std::string w;
        status = f.drv.run_tile(rgb, 4, 4, cancel, &out, &w);
    });
    while (f.drv.queued() == 0) std::this_thread::yield();
    f.drv.shutdown("stopping", RAD_E_STATE);
    req.join();
    CHECK_EQ(status, (int)RAD_E_STATE);
    CHECK_EQ(f.drv.run_tile(rgb, 4, 4, cancel, &out, &why), (int)RAD_E_STATE);
    CHECK(why == "stopping");
    CHECK(f.drv.next(1) == nullptr);
}

/* A tile larger than the declared one, or not RGB, is refused before it reaches the engine. */
TEST(a_tile_out_of_range_is_refused) {
    UpscaleFixture f;
    CHECK_OK(f.start());
    std::vector<float> big(17 * 4 * 3, 0.0f), out;
    std::atomic<bool> cancel{false};
    std::string why;
    CHECK_EQ(f.drv.run_tile(big, 17, 4, cancel, &out, &why), (int)RAD_E_SHAPE);
    std::vector<float> wrong(4 * 4 * 3 - 1, 0.0f);
    CHECK_EQ(f.drv.run_tile(wrong, 4, 4, cancel, &out, &why), (int)RAD_E_SHAPE);
    CHECK(f.drv.next(0) == nullptr);
}

}  /* namespace */

RAD_TEST_MAIN()
