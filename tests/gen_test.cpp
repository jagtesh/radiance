/* gen_test.cpp -- the image generator's request side (core/gen/gen.h) and its pass driver's
 * admission (core/gen/driver.h), against sched_fakes.h's KV manager and device layer.
 */
#include <set>
#include "sched_fakes.h"

using namespace sched_fake;

#include "gen/driver.h"
#include "gen/experiment.h"
#include "gen/gen.h"
#include "gen/latent_stage.h"
#include "gen/stage_spec.h"
#include "rad_plugin.h"

#include <cmath>
#include <string>
#include <vector>
#include <thread>

using namespace rad;

TEST(external_conditioning_inserts_reference_grids_at_encoder_slots) {
    gen::Layout layout;
    std::string why;
    REQUIRE_EQ(gen::build_embedded_layout(5, {1,3}, {{2,2},{2,4}}, 32, &layout, &why), RAD_OK);
    CHECK_EQ(layout.rows, int64_t(17));
    CHECK(layout.seg == std::vector<int32_t>({0,1,5,7,15,17}));
    CHECK(layout.bidi == std::vector<int32_t>({0,1,0,1,0}));
    CHECK(layout.src == std::vector<int32_t>({0,-1,-2,-3,-4,1,2,-5,-6,-7,-8,-9,-10,-11,-12,3,4}));
    CHECK_EQ(layout.next_pos, 11);
    CHECK_EQ(layout.rope[7], 5); // Reference 2's frame follows text rows 1 and 2.
    CHECK_EQ(layout.rope[size_t(layout.rows)+7], -1);
    CHECK_EQ(layout.rope[size_t(layout.rows)*2+7], -2);
    REQUIRE_EQ(gen::build_embedded_layout(2, {}, {{2,2},{2,2}}, 16, &layout, &why), RAD_OK);
    CHECK(layout.seg == std::vector<int32_t>({0,2,6,10}));
    CHECK(layout.bidi == std::vector<int32_t>({0,1,1}));
    REQUIRE_EQ(gen::build_embedded_layout(2, {0,0}, {{2,2},{2,2}}, 16, &layout, &why), RAD_OK);
    CHECK(layout.seg == std::vector<int32_t>({0,4,8,10}));
    for (auto slots : {std::vector<int32_t>{-1}, {3}, {1,0}, {0,0,0}})
        CHECK_EQ(gen::build_embedded_layout(2, slots, {{2,2},{2,2}}, 16, &layout, &why), RAD_E_INVAL);
    CHECK_EQ(gen::build_embedded_layout(2, {}, {{INT32_MAX,INT32_MAX}}, 16, &layout, &why), RAD_E_INVAL);
    CHECK_EQ(gen::build_embedded_layout(2, {}, {{0,2}}, 16, &layout, &why), RAD_E_INVAL);
    CHECK_EQ(gen::build_embedded_layout(2, {}, {{2,2}}, 5, &layout, &why), RAD_E_INVAL);
}

namespace {

RadGeneratorDecl decl_base() {
    RadGeneratorDecl d{};
    d.name = "test";
    d.layout = RAD_GEN_LAYOUT_JOINT_GRID;
    d.latent_scale = 16;
    d.size_multiple = 32;
    d.pixel_channels = 4;
    d.slot_rows = 4;
    d.max_tokens = 1024;
    d.max_refs = 2;
    d.ref_area = 256 * 256;
    d.default_steps = 4;
    d.shift = 1.0;
    d.max_lanes = 4;
    return d;
}

/* The schedule diffusers' FlowMatchEulerDiscreteScheduler.set_timesteps gives, in double:
 * linspace(1, 1/n, n), shifted (exp(mu) / (exp(mu) + 1/t - 1) dynamically, s*t / (1 + (s-1)*t)
 * statically), stretched so the last sigma is the terminal, then a closing 0. */
std::vector<double> diffusers_sigmas(const RadGeneratorDecl& d, int n, int64_t tokens) {
    std::vector<double> s;
    for (int i = 0; i < n; ++i) s.push_back(n == 1 ? 1.0 : 1.0 + (1.0 / n - 1.0) * i / (n - 1));
    if (d.dyn_shift) {
        const double m = (d.max_shift - d.base_shift) / (double)(d.max_seq - d.base_seq);
        const double mu = (double)tokens * m + d.base_shift - m * (double)d.base_seq;
        const double e = d.shift_exp ? std::exp(mu) : mu;
        for (double& t : s) t = e / (e + (1.0 / t - 1.0));
    } else {
        for (double& t : s) t = d.shift * t / (1.0 + (d.shift - 1.0) * t);
    }
    if (d.shift_terminal > 0) {
        const double scale = (1.0 - s.back()) / (1.0 - d.shift_terminal);
        for (double& t : s) t = 1.0 - (1.0 - t) / scale;
    }
    s.push_back(0.0);
    return s;
}

bool close_to(const std::vector<float>& got, const std::vector<double>& want, double tol) {
    if (got.size() != want.size()) return false;
    for (size_t i = 0; i < got.size(); ++i)
        if (std::fabs((double)got[i] - want[i]) > tol) return false;
    return true;
}

}  /* namespace */

/* ================================================================== the schedule */
/* The sigmas follow diffusers' FlowMatchEuler for both shifts, the exponential and linear
 * dynamic forms and the terminal stretch, and end in 0. A wrong sigma degrades every image with
 * no error anywhere. */
TEST(the_schedule_is_diffusers_flow_match_euler) {
    RadGeneratorDecl d = decl_base();
    d.dyn_shift = 1; d.shift_exp = 1;
    d.base_shift = 0.5; d.max_shift = 0.9; d.base_seq = 256; d.max_seq = 8192;
    d.shift_terminal = 0.02;
    for (int n : { 1, 4, 30 })
        for (int64_t tokens : { (int64_t)256, (int64_t)1024, (int64_t)4096 }) {
            const std::vector<float> s = gen::schedule(d, {}, n, tokens);
            CHECK(close_to(s, diffusers_sigmas(d, n, tokens), 2e-6));
            CHECK_EQ(s.back(), 0.0f);
            if (n > 1) CHECK_NEAR(s[(size_t)n - 1], 0.02, 2e-6);   /* the terminal */
        }
    d.shift_exp = 0;
    CHECK(close_to(gen::schedule(d, {}, 6, 2048), diffusers_sigmas(d, 6, 2048), 2e-6));
    d.dyn_shift = 0; d.shift_terminal = 0; d.shift = 3.0;
    CHECK(close_to(gen::schedule(d, {}, 5, 999), diffusers_sigmas(d, 5, 999), 2e-6));
    /* 0 steps is the model's default. */
    CHECK_EQ(gen::schedule(d, {}, 0, 64).size(), (size_t)d.default_steps + 1);
}

/* A declared lower bound replaces 1/n as the end of the unshifted linspace. MOSSImageScheduler's
 * table is linspace(1, shift / (train_steps + shift - 1), n) through the static shift, so its last
 * sigma before the closing 0 is the same at every step count (25/1024 at shift 5 over 1000
 * training steps), where the default's is shift / (n + shift - 1): 5/12 at 8 steps, which leaves
 * 42% of the noise in the picture. 0 is the default, and one step is sigma 1 either way. */
TEST(a_declared_lower_bound_ends_the_schedule_at_every_step_count) {
    RadGeneratorDecl d = decl_base();
    d.dyn_shift = 0; d.shift_terminal = 0; d.shift = 5.0;
    d.sigma_lower = 5.0 / 1004.0;
    for (int n : { 2, 8, 20, 50 }) {
        std::vector<double> want;
        for (int i = 0; i < n; ++i) {
            const double v = 1.0 + (d.sigma_lower - 1.0) * i / (n - 1);
            want.push_back(d.shift * v / (1.0 + (d.shift - 1.0) * v));
        }
        want.push_back(0.0);
        const std::vector<float> s = gen::schedule(d, {}, n, 1024);
        REQUIRE_EQ(s.size(), (size_t)n + 1);
        CHECK(close_to(s, want, 2e-6));
        CHECK_EQ(s[0], 1.0f);
        CHECK_NEAR(s[(size_t)n - 1], 25.0 / 1024.0, 2e-6);
        CHECK_EQ(s.back(), 0.0f);
        for (size_t i = 1; i < s.size(); ++i) CHECK(s[i] < s[i - 1]);
    }
    const std::vector<float> one = gen::schedule(d, {}, 1, 1024);
    REQUIRE_EQ(one.size(), (size_t)2);
    CHECK_EQ(one[0], 1.0f);
    /* The bound is applied before the shift, whichever shift that is. */
    d.dyn_shift = 1; d.shift_exp = 1;
    d.base_shift = 0.5; d.max_shift = 0.9; d.base_seq = 256; d.max_seq = 8192;
    const double m = (0.9 - 0.5) / (8192 - 256), e = std::exp(1024 * m + 0.5 - 256 * m);
    CHECK_NEAR(gen::schedule(d, {}, 8, 1024)[7], e / (e + (1004.0 / 5.0 - 1.0)), 2e-6);
    /* Unset, the bound is diffusers' 1/n. */
    d.dyn_shift = 0; d.sigma_lower = 0;
    const std::vector<float> stock = gen::schedule(d, {}, 8, 1024);
    CHECK(close_to(stock, diffusers_sigmas(d, 8, 1024), 2e-6));
    CHECK_NEAR(stock[7], 5.0 / 12.0, 2e-6);
}

/* A schedule off a table of timesteps is ComfyUI's `simple` scheduler over its discrete flow
 * sampling (1000 timesteps, shift 3, multiplier 1): the sigmas below are what ComfyUI hands its
 * sampler, as f32. */
TEST(a_sigma_grid_is_comfyui_simple_schedule) {
    RadGeneratorDecl d = decl_base();
    d.dyn_shift = 0; d.shift_terminal = 0; d.shift = 3.0;
    d.sigma_grid = 1000;
    const double want30[] = { 1, 0.988752544, 0.976987481, 0.964285672, 0.951353252, 0.937781036,
                              0.923076987, 0.908050597, 0.892220497, 0.87499994, 0.857326388,
                              0.838624299, 0.818181813, 0.797094703, 0.774661541, 0.75,
                              0.724405408, 0.697002113, 0.666666687, 0.634948134, 0.600719392,
                              0.5625, 0.522164285, 0.478201658, 0.428571463, 0.375562221,
                              0.317034721, 0.25, 0.177248672, 0.095505625, 0 };
    const std::vector<float> s = gen::schedule(d, {}, 30, 4096);
    REQUIRE_EQ(s.size(), (size_t)31);
    for (size_t i = 0; i < s.size(); ++i) CHECK_NEAR(s[i], want30[i], 1e-8);
    const double want7[] = { 1, 0.94771713, 0.882716119, 0.800373137, 0.69268024, 0.54580152,
                             0.333592534, 0 };
    const std::vector<float> s7 = gen::schedule(d, {}, 7, 1024);
    REQUIRE_EQ(s7.size(), (size_t)8);
    for (size_t i = 0; i < s7.size(); ++i) CHECK_NEAR(s7[i], want7[i], 1e-8);
}

TEST(krea_identity_flux_simple_schedule_matches_installed_comfyui) {
    RadGeneratorDecl d = decl_base();
    d.sigma_grid = 10000;
    d.dyn_shift = 1; d.shift_exp = 1;
    d.base_shift = d.max_shift = 1.15;
    d.base_seq = 256; d.max_seq = 6400; d.shift_terminal = 0;
    // CPU f32 ModelSamplingFlux and simple_scheduler from installed ComfyUI.
    const float want10[] = {1, .9660138487815857f, .9266473650932312f,
        .880513072013855f, .8257015943527222f, .7595109343528748f,
        .677986741065979f, .5751029849052429f, .44119977951049805f,
        .2597584128379822f, 0};
    const float want7[] = {1, .9498947858810425f, .8875903487205505f,
        .8081406950950623f, .703169047832489f, .5582663416862488f,
        .34492799639701843f, 0};
    for (const auto& fixture : {std::pair{10, std::vector<float>(std::begin(want10), std::end(want10))},
                                std::pair{7, std::vector<float>(std::begin(want7), std::end(want7))}}) {
        const auto actual = gen::schedule(d, {}, fixture.first, 4096);
        REQUIRE_EQ(actual.size(), fixture.second.size());
        for (size_t i = 0; i < actual.size(); ++i)
            CHECK_NEAR(actual[i], fixture.second[i], 1e-7);
    }
}

/* A fixed schedule is taken as declared (with shift 1), then closed with 0. */
TEST(a_fixed_schedule_is_used_as_declared) {
    RadGeneratorDecl d = decl_base();
    const std::vector<float> s = gen::schedule(d, { 0.9, 0.5, 0.125 }, 10, 64);
    REQUIRE_EQ(s.size(), (size_t)4);
    CHECK_EQ(s[0], 0.9f); CHECK_EQ(s[1], 0.5f); CHECK_EQ(s[2], 0.125f); CHECK_EQ(s[3], 0.0f);
}

/* ================================================================== a discrete-time schedule */
/* Stable Diffusion XL's: 1000 timesteps, scaled-linear betas 0.00085..0.012. */
RadGeneratorDecl decl_discrete() {
    RadGeneratorDecl d = decl_base();
    d.train_steps = 1000;
    d.beta_schedule = RAD_GEN_BETAS_SCALED_LINEAR;
    d.beta_start = 0.00085;
    d.beta_end = 0.012;
    d.samplers = (1u << RAD_GEN_SAMPLER_COUNT) - 1;
    d.default_steps = 5;
    return d;
}

/* Each scheduler places five sigmas as ComfyUI's ModelSamplingDiscrete does (reference values
 * from its schedulers over the same table), and each sigma is conditioned at the timestep
 * ComfyUI picks for it. The table's ends are SDXL's sigma_min and sigma_max. */
TEST(a_discrete_schedule_is_comfyuis) {
    const RadGeneratorDecl d = decl_discrete();
    gen::DiscreteTable t;
    std::string why;
    REQUIRE_EQ(gen::discrete_table(d, &t, &why), (int)RAD_OK);
    CHECK_NEAR(t.sigma_min(), 0.0291671585, 1e-8);
    CHECK_NEAR(t.sigma_max(), 14.6146412, 2e-5);
    struct Want { int32_t sched; double s[5]; int32_t ts[5]; };
    const Want want[] = {
        { RAD_GEN_SCHED_NORMAL, { 14.6146402, 4.08608103, 1.61558032, 0.695149541, 0.0291671604 },
          { 999, 749, 500, 250, 0 } },
        { RAD_GEN_SCHED_KARRAS, { 14.6146431, 4.79653454, 1.27410078, 0.247949973, 0.0291671772 },
          { 999, 786, 427, 59, 0 } },
        { RAD_GEN_SCHED_EXPONENTIAL,
          { 14.6146402, 3.08897638, 0.652891755, 0.137996376, 0.0291671604 },
          { 999, 681, 233, 20, 0 } },
        { RAD_GEN_SCHED_SGM_UNIFORM,
          { 14.6146402, 5.09240818, 2.27973056, 1.16286457, 0.571188867 },
          { 999, 799, 599, 400, 200 } },
        { RAD_GEN_SCHED_SIMPLE, { 14.6146412, 5.08776331, 2.27646303, 1.16057837, 0.569284916 },
          { 999, 799, 599, 399, 199 } },
    };
    for (const Want& w : want) {
        const std::vector<float> s = gen::schedule_discrete(d, t, w.sched, 0);
        REQUIRE_EQ(s.size(), (size_t)6);
        for (int i = 0; i < 5; ++i) {
            CHECK_NEAR(s[(size_t)i], w.s[i], 2e-6 * w.s[i] + 1e-7);
            CHECK_EQ(t.timestep(s[(size_t)i]), w.ts[i]);
        }
        CHECK_EQ(s[5], 0.0f);
        CHECK_EQ(std::string(gen::scheduler_name(w.sched)).empty(), false);
        CHECK_EQ(gen::scheduler_id(gen::scheduler_name(w.sched)), w.sched);
    }
    /* Zero terminal SNR keeps the smallest sigma and makes the largest ComfyUI's 4518.76. */
    RadGeneratorDecl z = d;
    z.zero_snr = 1;
    gen::DiscreteTable tz;
    REQUIRE_EQ(gen::discrete_table(z, &tz, &why), (int)RAD_OK);
    CHECK_NEAR(tz.sigma_min(), 0.0291671585, 1e-8);
    CHECK_NEAR(tz.sigma_max(), 4518.76367, 0.01);
    CHECK_EQ(gen::sampler_id("dpmpp_2m"), (int32_t)RAD_GEN_SAMPLER_DPMPP_2M);
    CHECK_EQ(gen::sampler_id("ddim"), (int32_t)-1);
}

/* A discrete-time model's step carries, per entry, its sigmas (the one before included), the
 * timestep, the request's sampler, the step, the image's size, and on the host the entry's
 * conditioning rows, size and branch; the conditioning pass carries its tokens on the host. */
TEST(a_discrete_step_carries_its_sampler_and_each_entrys_geometry) {
    Program prog;
    prog.generator = decl_discrete();
    RadGeneratorDecl& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.latent_scale = 8;
    d.cond_rows = 2 * 77;
    d.rope_hw_scale = 1.0;
    d.chunk_tokens = 75;
    d.chunk_bos = 49406;
    d.chunk_eos = 49407;
    d.pad_token = 49407;
    prog.ctx.max_tok = 4096;
    prog.ctx.max_seqs = 8;
    prog.kv_groups.emplace_back();
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    auto r = std::make_unique<gen::Request>();
    r->width = 64;
    r->height = 32;
    r->steps = 3;
    r->sampler = RAD_GEN_SAMPLER_DPMPP_2M;
    r->scheduler = RAD_GEN_SCHED_KARRAS;
    r->pos.tokens.assign(77, 5);
    r->has_neg = true;
    r->neg.tokens.assign(77, 6);
    r->cfg = 6.0f;
    r->ticket = std::make_shared<gen::Ticket>();
    std::string why;
    REQUIRE_EQ(drv.submit(std::move(r), &why), (int)RAD_OK);
    const RadBatch* b = drv.next(0);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_COND);
    REQUIRE(b->gen_b->tokens_h != nullptr);
    CHECK_EQ(b->gen_b->tokens_h[76], (int32_t)5);
    CHECK_OK(drv.done());
    REQUIRE(drv.next(1) != nullptr);
    CHECK_OK(drv.done());
    gen::DiscreteTable t;
    REQUIRE_EQ(gen::discrete_table(d, &t, &why), (int)RAD_OK);
    const std::vector<float> s = gen::schedule_discrete(d, t, RAD_GEN_SCHED_KARRAS, 3);
    for (int step = 0; step < 3; ++step) {
        b = drv.next(2 + step);
        REQUIRE(b != nullptr);
        REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_DENOISE);
        const RadGenBatch* G = b->gen_b;
        REQUIRE_EQ(b->n_seq, (int64_t)2);
        CHECK_EQ(b->n_tok, (int64_t)(2 * (77 + 32)));
        for (int e = 0; e < 2; ++e) {
            CHECK_EQ(G->sigma[e], s[(size_t)step]);
            CHECK_EQ(G->sigma_next[e], s[(size_t)step + 1]);
            CHECK_EQ(G->sigma_prev[e], step ? s[(size_t)step - 1] : 0.0f);
            CHECK_EQ(G->timestep[e], (float)t.timestep(s[(size_t)step]));
            CHECK_EQ(G->sampler[e], (int32_t)RAD_GEN_SAMPLER_DPMPP_2M);
            CHECK_EQ(G->step[e], (int32_t)step);
            CHECK_EQ(G->size_px[2 * e], 32.0f);
            CHECK_EQ(G->size_px[2 * e + 1], 64.0f);
            CHECK_EQ(G->entry_h[4 * e], (int32_t)77);
            CHECK_EQ(G->entry_h[4 * e + 1], (int32_t)32);
            CHECK_EQ(G->entry_h[4 * e + 2], (int32_t)64);
            CHECK_EQ(G->entry_h[4 * e + 3], (int32_t)e);
        }
        CHECK_OK(drv.done());
    }
    /* A sampler the model does not serve is refused at submit. */
    d.samplers = 1u << RAD_GEN_SAMPLER_EULER;
    gen::Driver drv2;
    REQUIRE_EQ(drv2.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    auto r2 = std::make_unique<gen::Request>();
    r2->width = 64;
    r2->height = 32;
    r2->sampler = RAD_GEN_SAMPLER_EULER_ANCESTRAL;
    r2->pos.tokens.assign(77, 5);
    r2->ticket = std::make_shared<gen::Ticket>();
    CHECK_EQ(drv2.submit(std::move(r2), &why), (int)RAD_E_INVAL);
}

/* ================================================================== the sequence */
/* An h x w image at frame `pos`: every row at that frame, height and width centred on zero. */
TEST(image_rotary_positions_centre_the_grid_on_its_frame) {
    int32_t p[3 * 12];
    gen::image_rope(7, 3, 4, p, 12);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c) {
            const int k = r * 4 + c;
            CHECK_EQ(p[k], 7);
            CHECK_EQ(p[12 + k], r - 2);
            CHECK_EQ(p[24 + k], c - 2);
        }
}

/* The generator's sequence: the prompt past its fixed prefix, text rows at consecutive rotary
 * positions, each picture's slots replaced by its latent rows on a grid at one frame, and a
 * segment per run (bidirectional for a picture). Refused, by name, when a picture sits in the
 * prefix or its slots do not tile its latent grid. */
TEST(the_generators_sequence_lays_out_text_and_pictures) {
    gen::Branch b;
    b.tokens = { 90, 91, 92, 3, 4, 500, 500, 7, 8 };
    b.n_drop = 3;
    b.media = std::make_shared<mm::PromptMedia>();
    mm::RopeLayout::Run run;
    run.tok = 5; run.n = 2; run.item = 0;
    b.media->rope.runs.push_back(run);
    gen::Layout L;
    std::string why;
    REQUIRE_EQ(gen::build_layout(b, /*slot_rows=*/2, { { 2, 2 } }, &L, &why), (int)RAD_OK);
    REQUIRE_EQ(L.rows, (int64_t)8);
    const std::vector<int32_t> src = { 3, 4, -1, -2, -3, -4, 7, 8 };
    CHECK(L.src == src);
    const int32_t t[8] = { 0, 1, 2, 2, 2, 2, 4, 5 };
    const int32_t h[8] = { 0, 1, -1, -1, 0, 0, 4, 5 };
    const int32_t w[8] = { 0, 1, -1, 0, -1, 0, 4, 5 };
    for (int i = 0; i < 8; ++i) {
        CHECK_EQ(L.rope[(size_t)i], t[i]);
        CHECK_EQ(L.rope[(size_t)(8 + i)], h[i]);
        CHECK_EQ(L.rope[(size_t)(16 + i)], w[i]);
    }
    CHECK(L.seg == std::vector<int32_t>({ 0, 2, 6, 8 }));
    CHECK(L.bidi == std::vector<int32_t>({ 0, 1, 0 }));
    CHECK_EQ(L.next_pos, 6);

    CHECK_EQ(gen::build_layout(b, 2, { { 3, 2 } }, &L, &why), (int)RAD_E_INVAL);
    CHECK(has(why, "do not tile"));
    CHECK_EQ(gen::build_layout(b, 2, {}, &L, &why), (int)RAD_E_INVAL);
    CHECK(has(why, "were encoded for it"));
    b.media->rope.runs[0].tok = 2;
    CHECK_EQ(gen::build_layout(b, 2, { { 2, 2 } }, &L, &why), (int)RAD_E_INVAL);
    CHECK(has(why, "inside the prompt's fixed prefix"));
    b.media.reset();
    b.n_drop = 9;
    CHECK_EQ(gen::build_layout(b, 2, {}, &L, &why), (int)RAD_E_INVAL);
    CHECK(has(why, "no longer than its fixed prefix"));
}

/* ================================================================== the ticket */
/* Images pushed before the end are all delivered, the first finish wins, and an empty ticket
 * that has not ended times out rather than reporting the end. */
TEST(a_ticket_delivers_every_image_before_its_end) {
    gen::Ticket t;
    gen::Image im;
    bool timed_out = false;
    CHECK(!t.next(&im, 0, &timed_out));
    CHECK(timed_out);
    gen::Image a; a.index = 0;
    gen::Image b; b.index = 1;
    t.push(std::move(a));
    t.push(std::move(b));
    t.finish(RAD_OK);
    t.finish(RAD_E_STATE, "late");
    CHECK(!t.finished());
    CHECK(t.next(&im, 0, &timed_out) && im.index == 0);
    CHECK(t.next(&im, 0, &timed_out) && im.index == 1);
    CHECK(!t.next(&im, 0, &timed_out));
    CHECK(!timed_out);
    CHECK(t.finished());
    CHECK_EQ(t.status(), (int)RAD_OK);
}

/* ================================================================== the driver */
namespace {
struct GenFixture {
    Program prog;
    FakeKV  kv;
    gen::Driver drv;
    void build(int64_t max_tok = 2048, int64_t kv_blocks = 4096) {
        prog.generator = decl_base();
        prog.ctx.max_tok = max_tok;
        prog.ctx.max_seqs = 8;
        prog.kv_groups.emplace_back();
        KVGroupInfo g;
        g.name = "cond";
        g.decl.kind = RAD_KV_FULL;
        g.block_size = 16;
        prog.kv_groups.push_back(g);
        kv.setup(prog.kv_groups, 1 << 20, kv_blocks, 4);
    }
    int start() { return drv.init(prog, &kv, { gen::Driver::RankIO{} }); }
    std::unique_ptr<gen::Request> req(int w, int h, int n = 1) {
        auto r = std::make_unique<gen::Request>();
        r->width = w;
        r->height = h;
        r->n = n;
        r->pos.tokens = { 1, 2, 3, 4 };
        r->ticket = std::make_shared<gen::Ticket>();
        return r;
    }
};

struct HttpEncoderFake final : gen::qwen::ConditioningAdapter {
    std::promise<void> entered, release;
    bool block = false;
    gen::provider::Message encode(const gen::qwen::ConditioningInput&,const std::atomic<bool>&) override {
        entered.set_value();
        if (block) release.get_future().wait();
        gen::provider::Message m;
        m.metadata = {{"positive",nlohmann::json::object()}};
        m.tensors["positive.cond"] = {"F32",{1,4,4096},std::vector<uint8_t>(4*4096*4)};
        return m;
    }
};
struct HttpVaeFake final : gen::qwen::VaeAdapter {
    gen::provider::Tensor encode(const gen::provider::Tensor&,const std::atomic<bool>&) override {
        throw std::runtime_error("not an edit fixture");
    }
    gen::provider::Tensor decode(const gen::provider::Tensor& t,const std::atomic<bool>&) override {
        const auto h = t.shape[t.shape.size()-2]*16, w = t.shape.back()*16;
        gen::provider::Tensor pixels{"F32",{1,h,w,4},std::vector<uint8_t>(h*w*4*4)};
        for (size_t i = 0; i < h*w; ++i) {
            const float rgba[]{0.25f,0.5f,0.75f,1.0f};
            std::memcpy(pixels.data.data()+i*16,rgba,16);
        }
        return pixels;
    }
};
std::unique_ptr<gen::qwen::AuxiliaryPipeline> http_pipeline(GenFixture& f,HttpEncoderFake* encoder) {
    f.prog.generator.latent_channels = 64;
    f.prog.buffers.resize(1);
    for (auto spec : {std::pair{"te.x",4096}, {"ref_lat",64}, {"vdec.lat",64}, {"lat_state",64}}) {
        BufferInfo b;
        b.name = spec.first; b.decl.dtype = RAD_BF16; b.decl.rank = 2;
        b.decl.kind = RAD_BUF_PERSIST;
        b.decl.shape[0] = std::max(f.prog.ctx.max_tok,f.prog.generator.max_tokens);
        b.decl.shape[1] = spec.second;
        b.bytes = b.decl.shape[0]*b.decl.shape[1]*2;
        f.prog.buffers.push_back(b);
    }
    return std::make_unique<gen::qwen::AuxiliaryPipeline>(gen::qwen::Settings{},
        std::unique_ptr<HttpEncoderFake>(encoder),std::make_unique<HttpVaeFake>());
}
}  /* namespace */

TEST(native_image_driver_routes_external_conditioning_and_decode_without_a_python_worker) {
    GenFixture f; f.build(128);
    f.prog.gen_str.name = "qwen-image-2.1";
    f.prog.generator.name = nullptr; // Builder clears declaration string pointers.
    f.prog.generator.max_lanes = 1;
    auto* encoder = new HttpEncoderFake;
    auto pipeline = http_pipeline(f,encoder);
    CHECK_OK(f.start());
#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__) && !defined(__clang__)
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        CHECK_EQ(f.drv.enable_auxiliary(f.prog,std::move(pipeline)), RAD_E_UNSUPPORTED);
        return;
    }
#else
    CHECK_EQ(f.drv.enable_auxiliary(f.prog,std::move(pipeline)), RAD_E_UNSUPPORTED);
    return;
#endif
    CHECK_OK(f.drv.enable_auxiliary(f.prog,std::move(pipeline)));
    auto request = f.req(64,64);
    request->steps = 2; request->seed = 42;
    request->auxiliary = std::make_shared<gen::qwen::AuxiliaryRequest>();
    request->auxiliary->prompt = "fixture"; request->auxiliary->size_explicit = true;
    auto ticket = request->ticket;
    std::string why;
    CHECK_OK(f.drv.submit(std::move(request),&why));
    int cond = 0, denoise = 0, decode = 0;
    const auto until = std::chrono::steady_clock::now()+std::chrono::seconds(2);
    while (!ticket->finished() && std::chrono::steady_clock::now() < until) {
        const auto* pass = f.drv.next(0);
        if (pass && pass->gen == RAD_GEN_PASS_COND) {
            ++cond;
            REQUIRE(f.drv.uploads().size() == 1);
            CHECK_EQ(f.drv.uploads()[0].bytes,int64_t(4*4096*2));
            CHECK_EQ(pass->n_tok,int64_t(4));
        }
        if (pass && pass->gen == RAD_GEN_PASS_DENOISE) {
            const float expected[] = {1.0f, 0.6659669280052185f, 0.0f};
            REQUIRE(denoise < 2);
            CHECK_EQ(pass->gen_b->sigma[0], expected[denoise]);
            CHECK_EQ(pass->gen_b->sigma_next[0], expected[denoise + 1]);
            if (denoise == 0) {
                REQUIRE_EQ(f.drv.uploads().size(), size_t(1));
                const auto& u = f.drv.uploads()[0];
                CHECK_EQ(u.offset, int64_t(0));
                CHECK_EQ(u.bytes, int64_t(16 * 64 * 2));
                const auto* noise = static_cast<const uint16_t*>(u.host);
                CHECK_EQ(noise[0], uint16_t(0x3ff7));
                CHECK_EQ(noise[1], uint16_t(0x3fd2));
            } else CHECK(f.drv.uploads().empty());
            ++denoise;
        }
        if (pass && pass->gen == RAD_GEN_PASS_DECODE) {
            ++decode;
            REQUIRE(f.drv.readbacks().size() == 1);
            const auto& r = f.drv.readbacks()[0];
            CHECK_EQ(r.bytes,int64_t(16*64*2));
            std::memset(r.host,0,size_t(r.bytes));
        }
        if (pass) CHECK_OK(f.drv.done());
        gen::Image image;
        bool timed_out = false;
        if (ticket->next(&image,0,&timed_out)) {
            CHECK_EQ(image.px[0],63); CHECK_EQ(image.px[1],127);
            CHECK_EQ(image.px[2],191); CHECK_EQ(image.px[3],255);
            CHECK_EQ(image.seed,uint64_t(42));
        }
        if (!pass) std::this_thread::yield();
    }
    CHECK(ticket->finished()); CHECK_EQ(ticket->status(),RAD_OK);
    CHECK_EQ(cond,1); CHECK_EQ(denoise,2); CHECK_EQ(decode,1);
}

TEST(native_krea_driver_uses_remote_taps_and_vae_without_local_auxiliaries) {
    struct FakePipeline final : gen::krea::Pipeline {
        static gen::krea::Settings settings() {
            gen::krea::Settings s;
            s.conditioning.origin = s.vae.origin = "http://127.0.0.1:8203";
            s.vae.path = "/vae"; s.vae_sha256 = std::string(64, 'a');
            return s;
        }
        FakePipeline() : Pipeline(settings()) {}
        std::array<gen::krea::ConditioningRows, 2> prepare(
            const std::string&, const std::string&, bool has_negative, int64_t,
            const std::atomic<bool>&) override {
            std::array<gen::krea::ConditioningRows, 2> out;
            out[0].tokens = 4;
            out[0].bf16.resize(4 * 12 * 2560);
            if (has_negative) {
                out[1].tokens = 3;
                out[1].bf16.resize(3 * 12 * 2560);
            }
            return out;
        }
        mm::FrameRGBA decode(const uint16_t*, int32_t h, int32_t w,
                             const std::atomic<bool>&) override {
            return {w*16, h*16, std::vector<uint8_t>(size_t(w*h*256*4), 127)};
        }
    };
    GenFixture f; f.build(128);
    auto& d = f.prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP; d.cond_rows = 16; d.rope_hw_scale = 1.0;
    d.latent_channels = 64; d.pixel_channels = 3; d.max_refs = 0;
    f.prog.kv_groups.resize(1);
    f.prog.buffers.resize(1);
    for (auto spec : {std::pair{"te.taps",2560}, {"vdec.lat2",64}}) {
        BufferInfo b;
        b.name = spec.first; b.decl.dtype = RAD_BF16; b.decl.rank = 2;
        b.decl.kind = RAD_BUF_PERSIST;
        b.decl.shape[0] = spec.second == 2560 ? 16 * 12 : d.max_tokens;
        b.decl.shape[1] = spec.second;
        b.bytes = b.decl.shape[0] * b.decl.shape[1] * 2;
        f.prog.buffers.push_back(b);
    }
    REQUIRE_EQ(f.start(), RAD_OK);
    REQUIRE_EQ(f.drv.enable_krea_auxiliary(f.prog,std::make_unique<FakePipeline>()), RAD_OK);
    auto request = f.req(64,64);
    request->steps = 1;
    request->has_neg = true;
    request->auxiliary = std::make_shared<gen::qwen::AuxiliaryRequest>();
    auto ticket = request->ticket;
    std::string why;
    REQUIRE_EQ(f.drv.submit(std::move(request),&why),RAD_OK);
    int cond = 0, denoise = 0, decode = 0, images = 0;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!ticket->finished() && std::chrono::steady_clock::now() < until) {
        const auto* pass = f.drv.next(0);
        if (pass && pass->gen == RAD_GEN_PASS_COND) {
            ++cond;
            REQUIRE_EQ(f.drv.uploads().size(),size_t(1));
            const int64_t rows = cond == 1 ? 4 : 3;
            CHECK_EQ(f.drv.uploads()[0].bytes,rows*12*2560*2);
            CHECK_EQ(pass->gen_b->rows,rows);
        }
        if (pass && pass->gen == RAD_GEN_PASS_DENOISE) ++denoise;
        if (pass && pass->gen == RAD_GEN_PASS_DECODE) {
            ++decode;
            REQUIRE_EQ(f.drv.readbacks().size(),size_t(1));
            const auto& readback = f.drv.readbacks()[0];
            std::memset(readback.host,0,size_t(readback.bytes));
        }
        if (pass) CHECK_OK(f.drv.done());
        gen::Image image;
        bool timed_out = false;
        if (ticket->next(&image,0,&timed_out)) {
            ++images;
            CHECK_EQ(image.w,64); CHECK_EQ(image.h,64);
            CHECK_EQ(image.ch,4); CHECK_EQ(image.px[0],127);
        }
        if (!pass) std::this_thread::yield();
    }
    CHECK(ticket->finished()); CHECK_EQ(ticket->status(),RAD_OK);
    CHECK_EQ(cond,2); CHECK_EQ(denoise,1); CHECK_EQ(decode,1); CHECK_EQ(images,1);
}

TEST(native_krea_dual_sampler_preserves_sigmas_and_resets_history_at_handoff) {
    struct FakePipeline final : gen::krea::Pipeline {
        static gen::krea::Settings settings() {
            gen::krea::Settings s;
            s.conditioning.origin = s.vae.origin = "http://127.0.0.1:8203";
            s.vae.path = "/vae"; s.vae_sha256 = std::string(64, 'a');
            return s;
        }
        FakePipeline() : Pipeline(settings()) {}
        std::array<gen::krea::ConditioningRows, 2> prepare(
            const std::string&, const std::string&, bool has_negative, int64_t,
            const std::atomic<bool>&) override {
            std::array<gen::krea::ConditioningRows, 2> out;
            out[0].tokens = 4;
            out[0].bf16.resize(4 * 12 * 2560);
            if (has_negative) {
                out[1].tokens = 3;
                out[1].bf16.resize(3 * 12 * 2560);
            }
            return out;
        }
        mm::FrameRGBA decode(const uint16_t*, int32_t h, int32_t w,
                             const std::atomic<bool>&) override {
            return {w*16, h*16, std::vector<uint8_t>(size_t(w*h*256*4), 127)};
        }
    };
    GenFixture f; f.build(128);
    auto& d = f.prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP; d.cond_rows = 16; d.rope_hw_scale = 1.0;
    d.latent_channels = 64; d.pixel_channels = 3; d.max_refs = 0;
    f.prog.kv_groups.resize(1);
    f.prog.buffers.resize(1);
    for (auto spec : {std::pair{"te.taps",2560}, {"vdec.lat2",64}}) {
        BufferInfo b;
        b.name = spec.first; b.decl.dtype = RAD_BF16; b.decl.rank = 2;
        b.decl.kind = RAD_BUF_PERSIST;
        b.decl.shape[0] = spec.second == 2560 ? 16 * 12 : d.max_tokens;
        b.decl.shape[1] = spec.second;
        b.bytes = b.decl.shape[0] * b.decl.shape[1] * 2;
        f.prog.buffers.push_back(b);
    }
    REQUIRE_EQ(f.start(), RAD_OK);
    REQUIRE_EQ(f.drv.enable_krea_auxiliary(f.prog,std::make_unique<FakePipeline>()), RAD_OK);
    auto request = f.req(64,64);
    request->steps = 8;
    request->sampler_switch_step = 4;
    request->has_neg = true;
    request->auxiliary = std::make_shared<gen::qwen::AuxiliaryRequest>();
    auto ticket = request->ticket;
    std::string why;
    REQUIRE_EQ(f.drv.submit(std::move(request),&why),RAD_OK);
    int cond = 0, denoise = 0, decode = 0, images = 0;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!ticket->finished() && std::chrono::steady_clock::now() < until) {
        const auto* pass = f.drv.next(0);
        if (pass && pass->gen == RAD_GEN_PASS_COND) {
            ++cond;
            REQUIRE_EQ(f.drv.uploads().size(),size_t(1));
            const int64_t rows = cond == 1 ? 4 : 3;
            CHECK_EQ(f.drv.uploads()[0].bytes,rows*12*2560*2);
            CHECK_EQ(pass->gen_b->rows,rows);
        }
        if (pass && pass->gen == RAD_GEN_PASS_DENOISE) {
            const auto expected = gen::schedule(d, {}, 8, 16);
            const auto* g = pass->gen_b;
            for (int e = 0; e < pass->n_seq; ++e) {
                CHECK_EQ(g->sigma[e], expected[denoise]);
                CHECK_EQ(g->sigma_next[e], expected[denoise + 1]);
                CHECK_EQ(g->sampler[e], denoise < 4 ? (int)RAD_GEN_SAMPLER_EULER : (int)RAD_GEN_SAMPLER_DPMPP_2M);
                CHECK_EQ(g->step[e], denoise < 4 ? denoise : denoise - 4);
                if (denoise == 4) CHECK((g->flags[e] & RAD_GEN_F_FIRST) == 0);
            }
            ++denoise;
        }
        if (pass && pass->gen == RAD_GEN_PASS_DECODE) {
            ++decode;
            REQUIRE_EQ(f.drv.readbacks().size(),size_t(1));
            const auto& readback = f.drv.readbacks()[0];
            std::memset(readback.host,0,size_t(readback.bytes));
        }
        if (pass) CHECK_OK(f.drv.done());
        gen::Image image;
        bool timed_out = false;
        if (ticket->next(&image,0,&timed_out)) {
            ++images;
            CHECK_EQ(image.w,64); CHECK_EQ(image.h,64);
            CHECK_EQ(image.ch,4); CHECK_EQ(image.px[0],127);
        }
        if (!pass) std::this_thread::yield();
    }
    CHECK(ticket->finished()); CHECK_EQ(ticket->status(),RAD_OK);
    CHECK_EQ(cond,2); CHECK_EQ(denoise,8); CHECK_EQ(decode,1); CHECK_EQ(images,1);
}

TEST(stage_resize_keeps_flat_fields_and_stage_continue_lands_on_the_flow_interpolation) {
    const int h = 3, w = 5, nh = 12, nw = 20;
    std::vector<uint16_t> rows(size_t(h) * w * 64);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = rad_f32_to_bf16(float(i % 64 / 4) * 0.125f);   // flat per channel
    const auto flat = gen::stage_resize(rows.data(), h, w, nh, nw);
    REQUIRE_EQ(flat.size(), size_t(nh) * nw * 64);
    for (size_t i = 0; i < flat.size(); ++i) CHECK(std::fabs(flat[i] - float(i % 64 / 4) * 0.125f) < 1e-5f);
    // The same grid is returned as it was; a smaller target is refused.
    const auto same = gen::stage_resize(rows.data(), h, w, h, w);
    REQUIRE_EQ(same.size(), rows.size());
    for (size_t i = 0; i < same.size(); ++i) CHECK(std::fabs(same[i] - rad_bf16_to_f32(rows[i])) < 1e-6f);
    CHECK(gen::stage_resize(rows.data(), h, w, h - 1, w).empty());
    // A horizontal ramp in channel 0 stays monotone and inside its range.
    std::vector<uint16_t> ramp(size_t(h) * w * 64, 0);
    for (int y = 0; y < 2 * h; ++y)
        for (int x = 0; x < 2 * w; ++x)
            ramp[(size_t(y / 2) * w + x / 2) * 64 + (y % 2) * 2 + x % 2] = rad_f32_to_bf16(float(x));
    const auto wide = gen::stage_resize(ramp.data(), h, w, nh, nw);
    float last = -1;
    for (int x = 0; x < 2 * nw; ++x) {
        const float v = wide[(size_t(0) * nw + x / 2) * 64 + x % 2];
        CHECK(v >= last - 1e-4f); CHECK(v >= -0.2f); CHECK(v <= 2 * w - 0.8f);
        last = v;
    }
    // Re-noised: mean (1 - sigma) x0, variance sigma^2, and reproducible from the seed.
    std::vector<uint16_t> half(size_t(8) * 8 * 64, rad_f32_to_bf16(0.5f));
    const float sigma = 0.6f;
    const auto a = gen::stage_continue(half.data(), 8, 8, 32, 32, sigma, 7);
    const auto b = gen::stage_continue(half.data(), 8, 8, 32, 32, sigma, 7);
    const auto c = gen::stage_continue(half.data(), 8, 8, 32, 32, sigma, 8);
    REQUIRE_EQ(a.size(), size_t(32) * 32 * 64);
    CHECK(a == b); CHECK(a != c);
    double sum = 0, squares = 0;
    for (uint16_t v : a) { const double f = rad_bf16_to_f32(v); sum += f; squares += f * f; }
    const double mean = sum / a.size(), var = squares / a.size() - mean * mean;
    CHECK(std::fabs(mean - (1 - sigma) * 0.5) < 0.01);
    CHECK(std::fabs(var - sigma * sigma) < 0.01);
}

TEST(default_stage_plans_follow_cumulative_shares_at_any_step_count) {
    std::vector<gen::StageDefault> spec;
    REQUIRE(gen::parse_stage_spec("0.25:12.5,0.375:12.5,0.5:12.5,0.75:12.5", &spec));
    REQUIRE_EQ(spec.size(), size_t(4));
    auto plan = gen::plan_stages(spec, 2048, 2048, 8, 16);
    REQUIRE_EQ(plan.size(), size_t(4));
    const int sides[] = {512, 768, 1024, 1536};
    for (size_t i = 0; i < 4; ++i) {
        CHECK_EQ(plan[i].width, sides[i]); CHECK_EQ(plan[i].height, sides[i]); CHECK_EQ(plan[i].steps, 1);
    }
    // Twelve steps: the boundaries land at 2, 3, 5 and 6, so half the steps stay at the full size.
    plan = gen::plan_stages(spec, 2048, 2048, 12, 16);
    REQUIRE_EQ(plan.size(), size_t(4));
    CHECK_EQ(plan[0].steps + plan[1].steps + plan[2].steps + plan[3].steps, 6);
    // Four steps: an entry with no step of its own folds away, and a full-size step is left.
    plan = gen::plan_stages(spec, 2048, 2048, 4, 16);
    int opening = 0;
    for (const auto& p : plan) { CHECK(p.steps >= 1); opening += p.steps; }
    CHECK_EQ(opening, 2);
    // One step: nothing to stage. A wide picture keeps its ratio on the 16-pixel grid.
    CHECK(gen::plan_stages(spec, 2048, 2048, 1, 16).empty());
    plan = gen::plan_stages(spec, 2048, 1024, 8, 16);
    REQUIRE(!plan.empty());
    CHECK_EQ(plan[0].width, 512); CHECK_EQ(plan[0].height, 256);
    // A small picture whose stages round to its own size is not staged.
    std::vector<gen::StageDefault> near;
    REQUIRE(gen::parse_stage_spec("0.99:50", &near));
    CHECK(gen::plan_stages(near, 512, 512, 8, 16).empty());
    CHECK(gen::parse_stage_spec("", &near)); CHECK(near.empty());
}

TEST(staged_resolution_runs_opening_steps_small_and_resizes_the_clean_estimate) {
    struct FakePipeline final : gen::krea::Pipeline {
        static gen::krea::Settings settings() {
            gen::krea::Settings s;
            s.conditioning.origin = s.vae.origin = "http://127.0.0.1:8203";
            s.vae.path = "/vae"; s.vae_sha256 = std::string(64, 'a');
            return s;
        }
        FakePipeline() : Pipeline(settings()) {}
        std::array<gen::krea::ConditioningRows, 2> prepare(
            const std::string&, const std::string&, bool, int64_t, const std::atomic<bool>&) override {
            std::array<gen::krea::ConditioningRows, 2> out;
            out[0].tokens = 4;
            out[0].bf16.resize(4 * 12 * 2560);
            return out;
        }
        mm::FrameRGBA decode(const uint16_t*, int32_t h, int32_t w, const std::atomic<bool>&) override {
            return {w*16, h*16, std::vector<uint8_t>(size_t(w*h*256*4), 127)};
        }
    };
    auto fixture = [](GenFixture& f) {
        f.build(32768);
        auto& d = f.prog.generator;
        d.layout = RAD_GEN_LAYOUT_JOINT_STEP; d.cond_rows = 16; d.rope_hw_scale = 1.0;
        d.latent_channels = 64; d.pixel_channels = 3; d.max_refs = 0;
        d.max_tokens = 16384; d.size_multiple = 16; d.max_lanes = 1;
        f.prog.kv_groups.resize(1);
        f.prog.buffers.resize(1);
        for (auto spec : {std::pair{"te.taps",2560}, {"vdec.lat2",64}, {"lat_state",64}, {"lat_preview",64}}) {
            BufferInfo b;
            b.name = spec.first; b.decl.dtype = RAD_BF16; b.decl.rank = 2;
            b.decl.kind = RAD_BUF_PERSIST;
            b.decl.shape[0] = spec.second == 2560 ? 16 * 12 : d.max_tokens * d.max_lanes;
            b.decl.shape[1] = spec.second;
            b.bytes = b.decl.shape[0] * b.decl.shape[1] * 2;
            f.prog.buffers.push_back(b);
        }
        REQUIRE_EQ(f.start(), RAD_OK);
        REQUIRE_EQ(f.drv.enable_krea_auxiliary(f.prog,std::make_unique<FakePipeline>()), RAD_OK);
    };
    GenFixture f; fixture(f);
    auto& d = f.prog.generator;
    auto request = f.req(128,128);
    request->steps = 8;
    request->stages = {{64, 64, 3}, {96, 96, 2}};
    request->auxiliary = std::make_shared<gen::qwen::AuxiliaryRequest>();
    auto ticket = request->ticket;
    std::string why;
    REQUIRE_EQ(f.drv.submit(std::move(request),&why),RAD_OK);
    int denoise = 0, decode = 0, images = 0;
    const auto expected = gen::schedule(d, {}, 8, 64);   // the full size's schedule throughout
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!ticket->finished() && std::chrono::steady_clock::now() < until) {
        const auto* pass = f.drv.next(0);
        if (pass && pass->gen == RAD_GEN_PASS_DENOISE) {
            const auto* g = pass->gen_b;
            const int64_t tokens = denoise < 3 ? 16 : denoise < 5 ? 36 : 64;
            CHECK_EQ(g->n_img, tokens);
            CHECK_EQ(g->sigma[0], expected[denoise]);
            CHECK_EQ(g->sigma_next[0], expected[denoise + 1]);
            CHECK_EQ(bool(g->flags[0] & RAD_GEN_F_FIRST), denoise == 0);
            if (denoise == 2 || denoise == 4) {
                // The step before a boundary captures the clean estimate at the stage's size.
                CHECK(g->flags[0] & RAD_GEN_F_PREVIEW);
                REQUIRE_EQ(f.drv.readbacks().size(), size_t(1));
                const auto& rb = f.drv.readbacks()[0];
                CHECK_EQ(rb.bytes, tokens * 64 * 2);
                auto* clean = static_cast<uint16_t*>(rb.host);
                std::fill(clean, clean + rb.bytes / 2, rad_f32_to_bf16(0.25f));
            } else CHECK(f.drv.readbacks().empty());
            if (denoise == 3 || denoise == 5) {
                // The first step of a stage uploads the resized, re-noised continuation.
                REQUIRE_EQ(f.drv.uploads().size(), size_t(1));
                const auto& up = f.drv.uploads()[0];
                CHECK_EQ(up.bytes, tokens * 64 * 2);
                const auto* initial = static_cast<const uint16_t*>(up.host);
                double sum = 0;
                for (int64_t i = 0; i < tokens * 64; ++i) sum += rad_bf16_to_f32(initial[i]);
                CHECK(std::fabs(sum / double(tokens * 64) - (1 - expected[denoise]) * 0.25) < 0.05);
            } else CHECK(f.drv.uploads().empty());
            ++denoise;
        }
        if (pass && pass->gen == RAD_GEN_PASS_DECODE) {
            ++decode;
            REQUIRE_EQ(f.drv.readbacks().size(),size_t(1));
            CHECK_EQ(f.drv.readbacks()[0].bytes, int64_t(64) * 64 * 2);   // the full size's latent
            std::memset(f.drv.readbacks()[0].host,0,size_t(f.drv.readbacks()[0].bytes));
        }
        if (pass) CHECK_OK(f.drv.done());
        gen::Image image;
        bool timed_out = false;
        if (ticket->next(&image,0,&timed_out)) {
            ++images;
            CHECK_EQ(image.w,128); CHECK_EQ(image.h,128);
        }
        if (!pass) std::this_thread::yield();
    }
    CHECK(ticket->finished()); CHECK_EQ(ticket->status(),RAD_OK);
    CHECK_EQ(denoise,8); CHECK_EQ(decode,1); CHECK_EQ(images,1);

    // Refused: stages that leave no full-size step, shrink, exceed the image, or ride a variation.
    auto refused = [&](std::vector<gen::Request::Stage> stages, int variations = 1) {
        GenFixture g; fixture(g);
        auto r = g.req(128,128);
        r->steps = 8; r->stages = std::move(stages); r->variations = variations;
        r->auxiliary = std::make_shared<gen::qwen::AuxiliaryRequest>();
        std::string reason;
        return g.drv.submit(std::move(r), &reason) == RAD_E_INVAL && !reason.empty();
    };
    CHECK(refused({{64, 64, 8}}));
    CHECK(refused({{96, 96, 2}, {64, 64, 2}}));
    CHECK(refused({{256, 256, 2}}));
    CHECK(refused({{64, 60, 2}}));
    CHECK(refused({{64, 64, 0}}));
    CHECK(refused({{64, 64, 2}}, 2));
}

TEST(native_related_variations_share_conditioning_and_prefix_then_reuse_one_lane) {
    struct FakePipeline final : gen::krea::Pipeline {
        static gen::krea::Settings settings() {
            gen::krea::Settings s;
            s.conditioning.origin = s.vae.origin = "http://127.0.0.1:8203";
            s.vae.path = "/vae"; s.vae_sha256 = std::string(64, 'a');
            return s;
        }
        FakePipeline() : Pipeline(settings()) {}
        std::array<gen::krea::ConditioningRows, 2> prepare(
            const std::string&, const std::string&, bool has_negative, int64_t,
            const std::atomic<bool>&) override {
            std::array<gen::krea::ConditioningRows, 2> out;
            out[0].tokens = 4;
            out[0].bf16.resize(4 * 12 * 2560);
            if (has_negative) {
                out[1].tokens = 3;
                out[1].bf16.resize(3 * 12 * 2560);
            }
            return out;
        }
        mm::FrameRGBA decode(const uint16_t*, int32_t h, int32_t w,
                             const std::atomic<bool>&) override {
            return {w*16, h*16, std::vector<uint8_t>(size_t(w*h*256*4), 127)};
        }
    };
    GenFixture f; f.build(32768);
    auto& d = f.prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP; d.cond_rows = 16; d.rope_hw_scale = 1.0;
    d.latent_channels = 64; d.pixel_channels = 3; d.max_refs = 0;
    d.max_tokens = 16384; d.size_multiple = 16; d.max_lanes = 1;
    f.prog.kv_groups.resize(1);
    f.prog.buffers.resize(1);
    for (auto spec : {std::pair{"te.taps",2560}, {"vdec.lat2",64}, {"lat_state",64}, {"lat_preview",64}}) {
        BufferInfo b;
        b.name = spec.first; b.decl.dtype = RAD_BF16; b.decl.rank = 2;
        b.decl.kind = RAD_BUF_PERSIST;
        b.decl.shape[0] = spec.second == 2560 ? 16 * 12 : d.max_tokens * d.max_lanes;
        b.decl.shape[1] = spec.second;
        b.bytes = b.decl.shape[0] * b.decl.shape[1] * 2;
        f.prog.buffers.push_back(b);
    }
    REQUIRE_EQ(f.start(), RAD_OK);
    REQUIRE_EQ(f.drv.enable_krea_auxiliary(f.prog,std::make_unique<FakePipeline>()), RAD_OK);
    auto request = f.req(64,64);
    request->steps = 8;
    request->variations = 4; request->branch_at_percent = 75;
    request->has_neg = true;
    request->auxiliary = std::make_shared<gen::qwen::AuxiliaryRequest>();
    auto ticket = request->ticket;
    std::string why;
    REQUIRE_EQ(f.drv.submit(std::move(request),&why),RAD_OK);
    int cond = 0, denoise = 0, decode = 0, images = 0;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!ticket->finished() && std::chrono::steady_clock::now() < until) {
        const auto* pass = f.drv.next(0);
        if (pass && pass->gen == RAD_GEN_PASS_COND) {
            ++cond;
            REQUIRE_EQ(f.drv.uploads().size(),size_t(1));
            const int64_t rows = cond == 1 ? 4 : 3;
            CHECK_EQ(f.drv.uploads()[0].bytes,rows*12*2560*2);
            CHECK_EQ(pass->gen_b->rows,rows);
        }
        if (pass && pass->gen == RAD_GEN_PASS_DENOISE) {
            const auto expected = gen::schedule(d, {}, 8, 16);
            const int step = denoise < 8 ? denoise : 6 + (denoise - 8) % 2;
            const auto* g = pass->gen_b;
            CHECK_EQ(g->sigma[0], expected[step]);
            CHECK_EQ(g->sigma_next[0], expected[step + 1]);
            CHECK_EQ(g->lane[0], 0); // The same physical lane is retained for every sibling.
            if (denoise == 5) {
                CHECK(g->flags[0] & RAD_GEN_F_PREVIEW);
                REQUIRE_EQ(f.drv.readbacks().size(), size_t(1));
                const auto& rb = f.drv.readbacks()[0];
                auto* clean = static_cast<uint16_t*>(rb.host);
                std::fill(clean, clean + rb.bytes / 2, rad_f32_to_bf16(0.25f));
            } else CHECK(f.drv.readbacks().empty());
            if (denoise >= 8 && (denoise - 8) % 2 == 0) {
                CHECK(!(g->flags[0] & RAD_GEN_F_FIRST));
                REQUIRE_EQ(f.drv.uploads().size(), size_t(1));
                const auto& up = f.drv.uploads()[0];
                const auto* initial = static_cast<const uint16_t*>(up.host);
                CHECK(std::isfinite(rad_bf16_to_f32(initial[0])));
                CHECK(initial[0] != rad_f32_to_bf16(0.25f));
            }
            ++denoise;
        }
        if (pass && pass->gen == RAD_GEN_PASS_DECODE) {
            ++decode;
            REQUIRE_EQ(f.drv.readbacks().size(),size_t(1));
            const auto& readback = f.drv.readbacks()[0];
            std::memset(readback.host,0,size_t(readback.bytes));
        }
        if (pass) CHECK_OK(f.drv.done());
        gen::Image image;
        bool timed_out = false;
        if (ticket->next(&image,0,&timed_out)) {
            ++images;
            CHECK_EQ(image.w,64); CHECK_EQ(image.h,64);
            CHECK_EQ(image.ch,4); CHECK_EQ(image.px[0],127);
        }
        if (!pass) std::this_thread::yield();
    }
    CHECK(ticket->finished()); CHECK_EQ(ticket->status(),RAD_OK);
    CHECK_EQ(cond,2); CHECK_EQ(denoise,14); CHECK_EQ(decode,4); CHECK_EQ(images,4);
    CHECK_EQ(ticket->shared_steps, 6); CHECK_EQ(ticket->denoiser_evaluations.load(), 14);

    // Drive the same host scheduler with a deterministic stand-in for the backend's ops.
    // Seed-only initialization and the reference's FIRST flag receive the same tensor.
    enum { baseline_steps = 8 };
    auto boundary = [&](gen::ExperimentAction action, const std::vector<uint8_t>& checkpoint,
                        std::optional<gen::ExperimentNoise> noise = {}) {
        auto experiment = std::make_shared<gen::Experiment>();
        experiment->action = action;
        experiment->checkpoint = checkpoint;
        experiment->noise = noise;
        return experiment;
    };
    auto run_boundary = [&](const std::shared_ptr<gen::Experiment>& ex,
                            int width = 64, int height = 64, int steps = baseline_steps) {
        const int latent_width = width / 16, latent_height = height / 16;
        const size_t elements = size_t(latent_width) * latent_height * 64;
        std::vector<uint16_t> seeded(elements), device_state;
        for (size_t i = 0; i < elements; ++i)
            seeded[i] = rad_f32_to_bf16(float(i % 64) / 64.0f - 0.5f);
        auto r = f.req(width, height);
        r->steps = steps;
        r->seed = 72;
        r->experiment = ex;
        r->auxiliary = std::make_shared<gen::qwen::AuxiliaryRequest>();
        REQUIRE_EQ(f.drv.prepare_experiment(*r, &why), RAD_OK);
        const int total = steps + ex->opening_steps - 2;
        CHECK_EQ(ex->result.steps, total);
        const int source_step = ex->result.step;
        const bool refining = ex->action == gen::ExperimentAction::Advance &&
                              source_step >= total;
        auto t = r->ticket;
        REQUIRE_EQ(f.drv.submit(std::move(r), &why), RAD_OK);
        int initialize = 0, sampled = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!t->finished() && std::chrono::steady_clock::now() < deadline) {
            const auto* b = f.drv.next(0);
            if (!b) {
                std::this_thread::yield();
                continue;
            }
            if (b->gen == RAD_GEN_PASS_INITIALIZE) {
                ++initialize;
                CHECK(b->gen_b->flags[0] & RAD_GEN_F_FIRST);
                CHECK_EQ(b->gen_b->seed[0], uint32_t(72));
                device_state = seeded;
            }
            if (b->gen == RAD_GEN_PASS_DENOISE) {
                ++sampled;
                const auto& g = *b->gen_b;
                if (g.flags[0] & RAD_GEN_F_FIRST) device_state = seeded;
                if (refining) {
                    CHECK(g.sigma[0] > 0.0f && g.sigma[0] <= 0.15f);
                    CHECK_EQ(g.sigma_next[0], 0.0f);
                    CHECK(!(g.flags[0] & RAD_GEN_F_PREVIEW));
                } else if (ex->opening_steps != 2) {
                    const auto base = gen::schedule(d, {}, steps, int64_t(latent_width) * latent_height);
                    const float a = base[0], m = base[1], z = base[2];
                    std::vector<float> expected{a, (2*a + m) / 3, (a + 2*m) / 3, m};
                    if (ex->opening_steps == 5) expected.push_back((m + z) / 2);
                    else {
                        expected.push_back((2*m + z) / 3);
                        expected.push_back((m + 2*z) / 3);
                    }
                    expected.insert(expected.end(), base.begin() + 2, base.end());
                    const int index = source_step + sampled - 1;
                    CHECK_EQ(g.sampler[0], int(RAD_GEN_SAMPLER_EULER));
                    CHECK(std::abs(g.sigma[0] - expected[index]) < 1e-7f);
                    CHECK(std::abs(g.sigma_next[0] - expected[index + 1]) < 1e-7f);
                    if (index == 2) CHECK_EQ(g.sigma_next[0], base[1]);
                    if (index >= ex->opening_steps - 1) CHECK_EQ(g.sigma_next[0], expected[index + 1]);
                }
                if (ex->action == gen::ExperimentAction::Advance) {
                    CHECK(!(g.flags[0] & RAD_GEN_F_FIRST));
                    REQUIRE_EQ(f.drv.uploads().size(), size_t(1));
                    const auto& upload = f.drv.uploads().front();
                    REQUIRE_EQ(upload.bytes, int64_t(elements * 2));
                    const auto* host = static_cast<const uint16_t*>(upload.host);
                    device_state.assign(host, host + elements);
                    if (ex->noise && !refining) {
                        bool changed = false, kept = true;
                        for (size_t i = 0; i < elements; ++i) {
                            if ((i / 64) % latent_width >= size_t(latent_width / 2)) {
                                kept &= host[i] == seeded[i];
                            } else {
                                changed |= host[i] != seeded[i];
                            }
                        }
                        CHECK(changed);
                        CHECK(kept);
                    }
                }
                REQUIRE_EQ(device_state.size(), elements);
                const float delta = g.sigma_next[0] - g.sigma[0];
                for (auto& x : device_state) x = rad_f32_to_bf16(rad_bf16_to_f32(x) + delta);
            }
            if (b->gen == RAD_GEN_PASS_INITIALIZE || b->gen == RAD_GEN_PASS_DENOISE) {
                REQUIRE_EQ(f.drv.readbacks().size(), size_t(1));
                const auto& rb = f.drv.readbacks().front();
                REQUIRE_EQ(rb.bytes, int64_t(elements * 2));
                std::memcpy(rb.host, device_state.data(), size_t(rb.bytes));
            }
            if (b->gen == RAD_GEN_PASS_DECODE) {
                REQUIRE_EQ(f.drv.readbacks().size(), size_t(1));
                const auto& rb = f.drv.readbacks().front();
                std::memset(rb.host, 0, size_t(rb.bytes));
            }
            CHECK_EQ(f.drv.done(), RAD_OK);
        }
        REQUIRE(t->finished());
        CHECK_EQ(t->status(), RAD_OK);
        CHECK_EQ(initialize, ex->action == gen::ExperimentAction::Initial ? 1 : 0);
        const bool initial = ex->action == gen::ExperimentAction::Initial;
        const int expected_passes = ex->action == gen::ExperimentAction::Reference ? total : initial ? 0 : 1;
        CHECK_EQ(sampled, expected_passes);
        CHECK_EQ(ex->result.preview.w, initial ? latent_width : width);
        CHECK_EQ(ex->result.preview.h, initial ? latent_height : height);
        f.drv.maintenance();
        CHECK_EQ(f.drv.running(), int64_t(0));
    };

    const auto initial = boundary(gen::ExperimentAction::Initial, {});
    run_boundary(initial);
    REQUIRE(!initial->result.checkpoint.empty());
    auto one_step = f.req(64, 64);
    one_step->steps = 1;
    one_step->experiment = boundary(gen::ExperimentAction::Initial, {});
    one_step->experiment->opening_steps = 5;
    CHECK_EQ(f.drv.prepare_experiment(*one_step, &why), RAD_E_INVAL);
    const auto reference = boundary(gen::ExperimentAction::Reference, {});
    run_boundary(reference);
    REQUIRE_EQ(reference->result.tensor_digests.size(), size_t(baseline_steps));
    auto checkpoint = initial->result.checkpoint;
    for (const auto& hash : reference->result.tensor_digests) {
        const auto advance = boundary(gen::ExperimentAction::Advance, checkpoint);
        run_boundary(advance);
        CHECK_EQ(advance->result.tensor_digest, hash);
        checkpoint = advance->result.checkpoint;
    }

    // Exercise tile admission, masked updates, decoding and a resumed Euler prefix
    // through the same pass driver the worker uses. The stand-in kernel is x' = 1.
    auto detail_run = [&](const std::shared_ptr<gen::Experiment>& ex, int target, const std::string& resume, int passes) {
        ex->action = gen::ExperimentAction::Detail;
        ex->checkpoint = checkpoint;
        auto& detail = ex->detail.emplace();
        detail.source_width = detail.source_height = 64;
        detail.selection = {8, 11, 20, 18};
        detail.target = target;
        detail.resume_path = resume;
        auto r = f.req(64, 64);
        r->steps = baseline_steps;
        r->seed = 72;
        r->auxiliary = std::make_shared<gen::qwen::AuxiliaryRequest>();
        r->experiment = ex;
        auto t = r->ticket;
        REQUIRE_EQ(f.drv.prepare_experiment(*r, &why), RAD_OK);
        REQUIRE_EQ(f.drv.submit(std::move(r), &why), RAD_OK);
        int count = 0;
        const auto timeout = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!t->finished() && std::chrono::steady_clock::now() < timeout) {
            const auto* b = f.drv.next(0);
            if (!b) { std::this_thread::yield(); continue; }
            if (b->gen == RAD_GEN_PASS_DENOISE) {
                ++count;
                REQUIRE_EQ(f.drv.uploads().size(), size_t(1));
                const auto& upload = f.drv.uploads().front();
                const auto* latent = static_cast<const uint16_t*>(upload.host);
                const auto& reads = f.drv.readbacks();
                REQUIRE_EQ(reads.size(), count == passes ? size_t(2) : size_t(1));
                for (size_t k = 0; k < reads.size(); ++k) {
                    REQUIRE_EQ(reads[k].bytes, upload.bytes);
                    const float from = b->gen_b->sigma[0], to = k == 0 ? b->gen_b->sigma_next[0] : 0;
                    auto* rows = static_cast<uint16_t*>(reads[k].host);
                    for (int64_t i = 0; i < upload.bytes / 2; ++i)
                        rows[i] = rad_f32_to_bf16(rad_bf16_to_f32(latent[i]) + (to - from));
                }
            } else if (b->gen == RAD_GEN_PASS_DECODE) {
                for (const auto& rd : f.drv.readbacks()) std::memset(rd.host, 0, size_t(rd.bytes));
            }
            CHECK_EQ(f.drv.done(), RAD_OK);
        }
        REQUIRE(t->finished());
        REQUIRE_EQ(t->status(), RAD_OK);
        CHECK_EQ(count, passes);
        CHECK_EQ(ex->result.detail_tile.w, detail.selection.width);
        CHECK_EQ(ex->result.detail_tile.h, detail.selection.height);
        CHECK_EQ(ex->result.step, target);
    };
    auto prefix = std::make_shared<gen::Experiment>();
    auto extended = std::make_shared<gen::Experiment>();
    auto direct = std::make_shared<gen::Experiment>();
    prefix->checkpoint_stage_path = radtest::tmp_path("detail/checkpoint.bin");
    std::filesystem::create_directory(std::filesystem::path(prefix->checkpoint_stage_path).parent_path());
    detail_run(prefix, 1, "", 1);
    detail_run(extended, 3, prefix->checkpoint_stage_path, 2);
    detail_run(direct, 3, "", 3);
    CHECK(!prefix->result.conditioning_cache_hit);
    CHECK(extended->result.conditioning_cache_hit);
    REQUIRE(!extended->result.checkpoint.empty());
    CHECK(extended->result.checkpoint == direct->result.checkpoint);
    CHECK(extended->result.tensor_digest == direct->result.tensor_digest);

    // Legacy metadata is still readable after a deployment and recipe change.
    auto legacy = checkpoint;
    constexpr size_t metadata_offset = 24, metadata_length_offset = 20;
    uint32_t metadata_length = 0;
    for (size_t i = 0; i < 4; ++i)
        metadata_length |= uint32_t(legacy[metadata_length_offset + i]) << (8 * i);
    const nlohmann::json old_metadata = {
        {"width", 64}, {"height", 64}, {"generator", "removed-model"},
        {"mode", "old-mode"}, {"assets", "removed files and build"},
        {"cfg", 9}, {"negative", "old negative"}, {"conditioning_options", nullptr},
        {"sigmas", std::vector<float>(baseline_steps + 1, 0.25f)},
    };
    const auto old_signature = old_metadata.dump();
    legacy.erase(legacy.begin() + metadata_offset, legacy.begin() + metadata_offset + metadata_length);
    legacy.insert(legacy.begin() + metadata_offset, old_signature.begin(), old_signature.end());
    for (size_t i = 0; i < 4; ++i)
        legacy[metadata_length_offset + i] = uint8_t(old_signature.size() >> (8 * i));
    const auto legacy_advance = boundary(gen::ExperimentAction::Advance, legacy);
    run_boundary(legacy_advance);
    CHECK_EQ(legacy_advance->result.step, baseline_steps + 1);

    auto check_invalid = [&](const std::vector<uint8_t>& saved, int width, int height) {
        auto req = f.req(width, height);
        req->steps = baseline_steps;
        req->seed = 72;
        req->experiment = boundary(gen::ExperimentAction::Advance, saved);
        CHECK_EQ(f.drv.prepare_experiment(*req, &why), RAD_E_STATE);
    };
    check_invalid(legacy, 32, 128);  // Same tensor length, different raster dimensions.
    auto corrupt = legacy;
    corrupt[corrupt.size() - 2] = 0x80;
    corrupt.back() = 0x7f;
    check_invalid(corrupt, 64, 64);
    corrupt = legacy;
    for (size_t i = 8; i < 12; ++i) corrupt[i] = 0xff;
    check_invalid(corrupt, 64, 64);

    gen::ExperimentNoise noise{};
    noise.seed = 21;
    noise.mask = gen::ExperimentMask{0, 0, 0.5, 1, 0};
    const auto edited = boundary(gen::ExperimentAction::Advance, initial->result.checkpoint, noise);
    run_boundary(edited);
    CHECK(edited->result.tensor_digest != reference->result.tensor_digests.front());

    const auto refined = boundary(gen::ExperimentAction::Advance, checkpoint);
    run_boundary(refined);
    CHECK_EQ(refined->result.step, baseline_steps + 1);
    CHECK_EQ(refined->result.steps, baseline_steps);
    CHECK(refined->result.preview_kind == gen::PreviewKind::RefinedImage);
    CHECK(refined->result.tensor_digest != reference->result.tensor_digests.back());
    const auto replayed = boundary(gen::ExperimentAction::Advance, checkpoint);
    run_boundary(replayed);
    CHECK(refined->result.checkpoint == replayed->result.checkpoint);
    const auto proposal = boundary(gen::ExperimentAction::NoisePreview, checkpoint, noise);
    auto preview_request = f.req(64, 64);
    preview_request->steps = baseline_steps;
    preview_request->seed = 72;
    preview_request->experiment = proposal;
    preview_request->auxiliary = std::make_shared<gen::qwen::AuxiliaryRequest>();
    REQUIRE_EQ(f.drv.prepare_experiment(*preview_request, &why), RAD_OK);
    CHECK_EQ(proposal->result.step, baseline_steps);
    REQUIRE(proposal->result.noise_sigma.has_value());
    CHECK(*proposal->result.noise_sigma > 0.0f && *proposal->result.noise_sigma <= 0.15f);
    CHECK(proposal->result.preview_kind == gen::PreviewKind::ProposedNoise);
    const auto with_noise = boundary(gen::ExperimentAction::Advance, checkpoint, noise);
    run_boundary(with_noise);
    CHECK(with_noise->result.noise_sigma == proposal->result.noise_sigma);
    CHECK(refined->result.tensor_digest != with_noise->result.tensor_digest);
    const auto continued = boundary(gen::ExperimentAction::Advance, refined->result.checkpoint);
    run_boundary(continued);
    CHECK_EQ(continued->result.step, baseline_steps + 2);
    CHECK_EQ(continued->result.steps, baseline_steps);
    CHECK(continued->result.preview_kind == gen::PreviewKind::RefinedImage);
    CHECK(continued->result.tensor_digest != refined->result.tensor_digest);

    for (const int opening : {5, 6}) {
        auto begin = boundary(gen::ExperimentAction::Initial, {});
        begin->opening_steps = opening;
        run_boundary(begin);
        auto full = boundary(gen::ExperimentAction::Reference, {});
        full->opening_steps = opening;
        run_boundary(full);
        REQUIRE_EQ(full->result.tensor_digests.size(), size_t(baseline_steps + opening - 2));
        auto saved = begin->result.checkpoint;
        for (const auto& hash : full->result.tensor_digests) {
            auto next = boundary(gen::ExperimentAction::Advance, saved);
            next->opening_steps = opening;
            run_boundary(next);
            CHECK_EQ(next->result.tensor_digest, hash);
            saved = next->result.checkpoint;
            if (next->result.step == 1) {
                auto p = f.req(64, 64);
                p->steps = baseline_steps;
                p->seed = 72;
                p->auxiliary = std::make_shared<gen::qwen::AuxiliaryRequest>();
                p->experiment = boundary(gen::ExperimentAction::NoisePreview, saved, noise);
                REQUIRE_EQ(f.drv.prepare_experiment(*p, &why), RAD_E_STATE);
                p->experiment->opening_steps = opening;
                REQUIRE_EQ(f.drv.prepare_experiment(*p, &why), RAD_OK);
                REQUIRE(p->experiment->result.noise_sigma.has_value());
                const auto base = gen::schedule(d, {}, baseline_steps, 16);
                CHECK(std::abs(*p->experiment->result.noise_sigma - (2*base[0] + base[1]) / 3) < 1e-7f);
            }
        }
        auto refine = boundary(gen::ExperimentAction::Advance, saved);
        refine->opening_steps = opening;
        run_boundary(refine);
        CHECK_EQ(refine->result.step, baseline_steps + opening - 1);
        CHECK(refine->result.preview_kind == gen::PreviewKind::RefinedImage);
    }

    for (auto [width, height] : {std::pair{2048, 2048}, {1536, 2048}, {2048, 1536},
                                {1152, 2048}, {2048, 1152}}) {
        const auto seed = boundary(gen::ExperimentAction::Initial, {});
        run_boundary(seed, width, height, 2);
        const auto step = boundary(gen::ExperimentAction::Advance, seed->result.checkpoint, noise);
        run_boundary(step, width, height, 2);
        CHECK_EQ(step->result.step, 1);
        CHECK(step->result.preview_kind == gen::PreviewKind::CleanEstimate);
        const auto final = boundary(gen::ExperimentAction::Advance, step->result.checkpoint);
        run_boundary(final, width, height, 2);
        CHECK_EQ(final->result.step, 2);
        CHECK(final->result.preview_kind == gen::PreviewKind::FinalImage);
        const auto refinement = boundary(gen::ExperimentAction::Advance, final->result.checkpoint, noise);
        run_boundary(refinement, width, height, 2);
        CHECK_EQ(refinement->result.step, 3);
        CHECK(refinement->result.preview_kind == gen::PreviewKind::RefinedImage);
    }
}

TEST(cancelled_external_preparation_keeps_ownership_until_the_http_operation_settles) {
    GenFixture f; f.build(128);
    auto* encoder = new HttpEncoderFake;
    encoder->block = true;
    auto entered = encoder->entered.get_future();
    auto pipeline = http_pipeline(f,encoder);
    CHECK_OK(f.start()); CHECK_OK(f.drv.enable_auxiliary(f.prog,std::move(pipeline)));
    auto request = f.req(64,64);
    request->auxiliary = std::make_shared<gen::qwen::AuxiliaryRequest>();
    request->auxiliary->size_explicit = true;
    auto ticket = request->ticket;
    std::string why;
    CHECK_OK(f.drv.submit(std::move(request),&why));
    CHECK(f.drv.next(0) == nullptr);
    const bool started = entered.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    CHECK(started);
    ticket->cancel = true;
    CHECK(f.drv.next(0) == nullptr);
    CHECK_EQ(f.drv.queued(),int64_t(1));
    CHECK(!ticket->finished());
    encoder->release.set_value();
    const auto until = std::chrono::steady_clock::now()+std::chrono::seconds(2);
    while (!ticket->finished() && std::chrono::steady_clock::now() < until) {
        f.drv.next(0); std::this_thread::yield();
    }
    CHECK(ticket->finished()); CHECK_EQ(ticket->status(),RAD_E_CANCELLED);
    CHECK_EQ(f.drv.queued(),int64_t(0));
}

/* A request that can never run is refused at submission, naming the field: the size multiple,
 * the largest image, the rows a step with guidance would need, n, the picture count, the prompt's
 * length, the partial image count and an inpainting mask of the wrong size. */
TEST(the_generator_refuses_a_request_that_can_never_run_by_field) {
    GenFixture f;
    f.build(/*max_tok=*/1500);
    CHECK_OK(f.start());
    std::string why;
    auto refused = [&](std::unique_ptr<gen::Request> r, const char* says) {
        why.clear();
        CHECK_EQ(f.drv.submit(std::move(r), &why), (int)RAD_E_INVAL);
        const bool named = has(why, says);
        CHECK(named);
        if (!named) std::fprintf(stderr, "    refusal said: %s\n", why.c_str());
    };
    refused(f.req(100, 64), "whole multiples of 32");
    refused(f.req(1024, 1024), "the largest this model makes is 1024 latent tokens");
    auto g = f.req(512, 512);
    g->has_neg = true;
    g->neg.tokens = { 1 };
    refused(std::move(g), "with guidance needs 2048 rows");
    refused(f.req(64, 64, 0), "n must be 1..4");
    refused(f.req(64, 64, 5), "n must be 1..4");
    auto refs = f.req(64, 64);
    refs->refs.resize(3);
    refused(std::move(refs), "at most 2 pictures");
    auto longp = f.req(64, 64);
    longp->pos.tokens.assign(1501, 7);
    refused(std::move(longp), "the prompt is 1501 tokens");
    auto prev = f.req(64, 64);
    prev->previews = 4;
    refused(std::move(prev), "partial_images must be 0..3");
    auto inp = f.req(64, 64);
    inp->inpaint = true;
    inp->inp_src.w = 64; inp->inp_src.h = 64;
    inp->inp_mask.assign(3, 1.0f);
    refused(std::move(inp), "the mask's picture is not at the size being made");
    CHECK_OK(f.drv.submit(f.req(512, 512), &why));
    CHECK_EQ(f.drv.queued(), (int64_t)1);
}

/* A request's passes in order: its conditioning, then denoise steps over both images at once, a
 * preview of each image at the step its partial image falls on (decoded before the next step
 * overwrites the preview latent), then each final image, which ends the ticket and frees the
 * lanes for the next request. Image i carries seed + i. */
TEST(a_request_runs_its_conditioning_its_steps_its_previews_and_its_images_in_order) {
    GenFixture f;
    f.build();
    CHECK_OK(f.start());
    std::string why;
    auto r = f.req(64, 64, 2);
    r->previews = 1;
    r->steps = 4;
    r->seed = 100;
    auto t = r->ticket;
    CHECK_OK(f.drv.submit(std::move(r), &why));
    std::string kinds;
    std::vector<gen::Image> got;
    for (int i = 0; i < 20 && !t->finished(); ++i) {
        const RadBatch* b = f.drv.next(i);
        REQUIRE(b != nullptr);
        kinds += b->gen == RAD_GEN_PASS_COND ? 'C' : b->gen == RAD_GEN_PASS_DENOISE ? 'S'
                                                   : b->gen == RAD_GEN_PASS_DECODE ? 'D' : '?';
        CHECK_OK(f.drv.done());
        gen::Image im;
        bool to = false;
        while (t->next(&im, 0, &to)) got.push_back(std::move(im));
    }
    CHECK_EQ(kinds, std::string("CSSDDSSDD"));
    REQUIRE_EQ(got.size(), (size_t)4);
    for (int i = 0; i < 2; ++i) {
        CHECK(got[(size_t)i].preview);
        CHECK_EQ(got[(size_t)i].index, i);
        CHECK(!got[(size_t)(2 + i)].preview);
        CHECK_EQ(got[(size_t)(2 + i)].index, i);
        CHECK_EQ(got[(size_t)(2 + i)].seed, (uint64_t)(100 + i));
    }
    CHECK_EQ(t->status(), (int)RAD_OK);
    /* Every lane is free again: a request for all four images is admitted at once. */
    CHECK_OK(f.drv.submit(f.req(64, 64, 4), &why));
    const RadBatch* b = f.drv.next(20);
    CHECK(b != nullptr && b->gen == RAD_GEN_PASS_COND);
    CHECK_EQ(f.drv.running(), (int64_t)1);
    CHECK_EQ(f.drv.queued(), (int64_t)0);
}

/* Admission is in order: a request that cannot get lanes for every image blocks the requests
 * behind it, even one that would fit, so a large request is not starved by small ones. A
 * shutdown answers every ticket, queued or running, with the status that stopped the engine. */
TEST(the_generator_admits_in_order_and_shutdown_answers_every_ticket) {
    GenFixture f;
    f.build();
    CHECK_OK(f.start());
    std::string why;
    auto a = f.req(64, 64, 3), b = f.req(64, 64, 2), c = f.req(64, 64, 1);
    auto ta = a->ticket, tb = b->ticket, tc = c->ticket;
    CHECK_OK(f.drv.submit(std::move(a), &why));
    CHECK_OK(f.drv.submit(std::move(b), &why));
    CHECK_OK(f.drv.submit(std::move(c), &why));
    const RadBatch* p = f.drv.next(0);                /* A's conditioning */
    CHECK(p != nullptr);
    CHECK_EQ(f.drv.running(), (int64_t)1);            /* A holds 3 of 4 lanes */
    CHECK_EQ(f.drv.queued(), (int64_t)2);             /* B needs 2; C, behind it, waits too */
    CHECK_EQ(ta->steps, (int32_t)4);                  /* the default schedule */
    CHECK_EQ(ta->out_tokens, (int64_t)(4 * 4 * 3));   /* 64x64 at scale 16, three images */

    f.drv.shutdown("the engine stopped", RAD_E_UNSUPPORTED);
    for (const auto& t : { ta, tb, tc }) {
        gen::Image im;
        bool to = false;
        CHECK(!t->next(&im, 0, &to));
        CHECK(t->finished());
        CHECK_EQ(t->status(), (int)RAD_E_UNSUPPORTED);
        CHECK_EQ(t->why(), std::string("the engine stopped"));
    }
    CHECK_EQ(f.drv.submit(f.req(64, 64), &why), (int)RAD_E_UNSUPPORTED);
    CHECK(f.drv.next(1) == nullptr);
}

/* The joint layout (RAD_GEN_LAYOUT_JOINT_STEP): no KV group; the conditioning's prompt padded to
 * the declared multiple (padding at position 1, valid_cu bounding the prompt), the reference
 * picture's tokens after it with its own l and scaled positions, and stored for every lane of the
 * request. A denoising entry is that conditioning, read from its lane and branch's store rows,
 * then the image, both in the pass order and mode by mode. */
TEST(the_joint_layout_carries_the_conditioning_in_every_step) {
    Program prog;
    prog.generator = decl_base();
    RadGeneratorDecl& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.cond_rows = 64;
    d.pad_multiple = 8;
    d.pad_token = 99;
    d.rope_hw_scale = 0.5;
    d.rope_text_l = 1;
    d.ref_area = 32 * 32;
    prog.ctx.max_tok = 2048;
    prog.ctx.max_seqs = 8;
    prog.kv_groups.emplace_back();
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    auto r = std::make_unique<gen::Request>();
    r->width = 64;
    r->height = 32;
    r->n = 2;
    r->pos.tokens = { 1, 2, 3, 4, 5 };
    r->pos.n_drop = 1;
    r->has_neg = true;
    r->neg.tokens = { 1, 6 };
    r->neg.n_drop = 1;
    r->cfg = 3.0f;
    gen::Pixels px;
    px.w = 32;
    px.h = 32;
    px.ch = 4;
    px.bf16.assign(32 * 32 * 4, 0);
    r->refs.push_back(px);
    r->ticket = std::make_shared<gen::Ticket>();
    std::string why;
    REQUIRE_EQ(drv.submit(std::move(r), &why), (int)RAD_OK);

    /* The positive conditioning: 4 text rows padded to 8, then the picture's 2 x 2 tokens. */
    const RadBatch* b = drv.next(0);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_COND);
    const RadGenBatch* G = b->gen_b;
    CHECK_EQ(b->n_kv_groups, (int32_t)0);
    CHECK_EQ(b->n_tok, (int64_t)9);                   /* five tokens and four padding */
    CHECK_EQ(G->rows, (int64_t)12);                   /* 8 text rows and 4 picture tokens */
    CHECK_EQ(G->n_pad, (int32_t)4);
    CHECK_EQ(G->branch, (int32_t)0);
    CHECK_EQ(G->valid_cu[1], (int32_t)5);
    CHECK_EQ(b->token_ids[8], (int32_t)99);
    CHECK_EQ(b->positions[8], (int32_t)1);
    CHECK_EQ(G->n_lane, (int64_t)2);
    CHECK_EQ(G->src[0], (int32_t)1);                  /* the prompt row after the drop */
    CHECK_EQ(G->src[8], (int32_t)-1);                 /* the picture's first latent row */
    CHECK_EQ(G->rope_f[3 * 12 + 2], 2.0f);            /* text row 2: l = 2 */
    CHECK_EQ(G->rope_f[3 * 12 + 9], -1.0f);           /* the picture: l = -1 */
    CHECK_EQ(G->rope_f[2 * 12 + 9], 0.5f);            /* its token (0, 1): w = 0.5 */
    CHECK_OK(drv.done());
    b = drv.next(1);
    REQUIRE(b != nullptr);
    CHECK_EQ(b->gen_b->branch, (int32_t)1);
    CHECK_EQ(b->gen_b->rows, (int64_t)12);            /* one token padded to 8, the picture */
    CHECK_OK(drv.done());

    /* A step: four entries (two images, each with its negative), 12 + 8 rows each. */
    b = drv.next(2);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_DENOISE);
    G = b->gen_b;
    REQUIRE_EQ(b->n_seq, (int64_t)4);
    CHECK_EQ(b->n_tok, (int64_t)80);
    CHECK_EQ(G->n_img, (int64_t)32);
    CHECK_EQ(b->cu_seqlens[1], (int32_t)20);
    const int32_t lane0 = G->lane_dh[0];
    CHECK_EQ(G->src[0], (int32_t)(2 * lane0 * 64));             /* lane 0's positive row 0 */
    CHECK_EQ(G->src[20], (int32_t)((2 * lane0 + 1) * 64));      /* its negative row 0 */
    CHECK_EQ(G->src[12], (int32_t)-1);                          /* the first image row */
    CHECK_EQ(G->img_rows[0], (int32_t)12);
    CHECK_EQ(G->img_cu[1], (int32_t)8);
    CHECK_EQ(G->mode_cu[1], (int32_t)8);                        /* entry 0: text 0..8 */
    CHECK_EQ(G->mode_cu[2], (int32_t)12);                       /* pictures 8..12 */
    CHECK_EQ(G->mode_cu[3], (int32_t)20);                       /* image to 20 */
    CHECK_EQ(G->n_mode_h[0], (int64_t)32);
    CHECK_EQ(G->n_mode_h[1], (int64_t)16);
    CHECK_EQ(G->n_mode_h[2], (int64_t)32);
    CHECK_EQ(G->mode_rows[32], (int32_t)8);                     /* the first picture row */
    CHECK_EQ(G->mode_ccu[1 * 5 + 1], (int32_t)4);               /* pictures: entry 1 from 4 */
    CHECK_EQ(G->mode_rope_f[4 * 32 + 3 * 16 + 0], -1.0f);       /* the pictures' l plane */
    CHECK_EQ(G->rope_f[1 * 80 + 12 + 4], 0.5f);                 /* image token (1, 0): h = 0.5 */
    CHECK_OK(drv.done());
}

/* Stage 6b: the arena's per-request levels. The driver reports the largest pass a live request
 * needs (the conditioning's bound before it is laid out, the exact rows after) and builds no pass
 * past the engine's cap: the request waits until the cap is raised, then runs unchanged. */
TEST(the_driver_reports_the_rows_a_request_needs_and_honours_the_cap) {
    Program prog;
    prog.generator = decl_base();
    RadGeneratorDecl& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.cond_rows = 64;
    d.pad_multiple = 8;
    d.pad_token = 99;
    d.rope_hw_scale = 1.0;
    prog.ctx.max_tok = 2048;
    prog.ctx.max_seqs = 8;
    prog.kv_groups.emplace_back();
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    CHECK_EQ(drv.rows_needed(), (int64_t)0);
    auto r = std::make_unique<gen::Request>();
    r->width = 64;
    r->height = 32;
    r->n = 1;
    r->pos.tokens = { 1, 2, 3, 4, 5 };
    r->pos.n_drop = 1;
    r->ticket = std::make_shared<gen::Ticket>();
    auto ticket = r->ticket;
    std::string why;
    REQUIRE_EQ(drv.submit(std::move(r), &why), (int)RAD_OK);
    CHECK_EQ(drv.rows_needed(), (int64_t)(8 + 64));   /* 2 x 4 tokens and the conditioning's bound */
    drv.set_rows_cap(10);
    const RadBatch* b = drv.next(0);                  /* the conditioning: 8 rows, under the cap */
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_COND);
    CHECK_OK(drv.done());
    CHECK_EQ(drv.rows_needed(), (int64_t)(8 + 8));    /* exact now: 8 image and 8 text rows */
    CHECK(drv.next(1) == nullptr);                    /* a 16-row step waits under a cap of 10 */
    drv.set_rows_cap(16);
    b = drv.next(2);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_DENOISE);
    CHECK_EQ(b->n_tok, (int64_t)16);
    CHECK_OK(drv.done());
    ticket->cancel.store(true);
    CHECK_EQ(drv.rows_needed(), (int64_t)0);          /* a cancelled request needs nothing */
}

/* Stage 6b: one program, several declarations (modes). A request runs its mode's declaration (its
 * conditioning bound, schedule), every pass carries the mode (RadGenBatch::mode), a denoising
 * pass holds one mode, and the joint store is laid out at the largest cond_rows. */
TEST(each_request_runs_its_modes_declaration_and_a_pass_holds_one_mode) {
    Program prog;
    RadGeneratorDecl d = decl_base();
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.cond_rows = 64;
    d.rope_hw_scale = 1.0;
    RadGeneratorDecl e = d;
    e.cond_rows = 128;
    e.default_steps = d.default_steps + 2;
    prog.generator = d;
    prog.gen_modes = { d, e };
    prog.gen_mode_str.resize(2);
    prog.gen_mode_str[0].name = "a";
    prog.gen_mode_str[0].mode = "generate";
    prog.gen_mode_str[1].name = "b";
    prog.gen_mode_str[1].mode = "other";
    prog.ctx.max_tok = 2048;
    prog.ctx.max_seqs = 8;
    prog.kv_groups.emplace_back();
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    CHECK_EQ(drv.modes(), size_t(2));
    auto req = [&](int mode) {
        auto r = std::make_unique<gen::Request>();
        r->width = 64;
        r->height = 32;
        r->n = 1;
        r->pos.tokens = { 1, 2, 3 };
        r->pos.n_drop = 1;
        r->mode = mode;
        r->ticket = std::make_shared<gen::Ticket>();
        return r;
    };
    std::string why;
    auto bad = req(2);
    CHECK_EQ(drv.submit(std::move(bad), &why), (int)RAD_E_INVAL);
    REQUIRE_EQ(drv.submit(req(0), &why), (int)RAD_OK);
    REQUIRE_EQ(drv.submit(req(1), &why), (int)RAD_OK);
    int conds = 0, denoise = 0;
    std::set<int32_t> seen;
    for (int step = 0; step < 400; ++step) {
        const RadBatch* b = drv.next(step);
        if (!b) break;
        seen.insert(b->gen_b->mode);
        if (b->gen == RAD_GEN_PASS_COND) ++conds;
        if (b->gen == RAD_GEN_PASS_DENOISE) {
            ++denoise;
            CHECK_EQ(b->n_seq, (int64_t)1);                   /* never both modes in one pass */
            const int32_t lane = b->gen_b->lane_dh[0];
            CHECK_EQ(b->gen_b->src[0], (int32_t)(2 * lane * 128));   /* the largest cond_rows */
        }
        CHECK_OK(drv.done());
    }
    CHECK_EQ(conds, 2);
    CHECK(denoise > 0);
    CHECK(seen == std::set<int32_t>({ 0, 1 }));
}

/* A generator that reads its prompt through a second tokenizer (RadGeneratorDecl::aux_tokens):
 * each branch's COND pass carries that branch's ids and {0, n} on the device, and no other pass
 * does; a branch with none, or more than declared, is refused at submission. */
TEST(a_second_tokenizers_ids_ride_in_each_conditioning) {
    Program prog;
    prog.generator = decl_base();
    RadGeneratorDecl& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.cond_rows = 16;
    d.pad_multiple = 16;
    d.pad_token = 99;
    d.aux_tokens = 1;
    d.aux_max_tokens = 6;
    prog.ctx.max_tok = 2048;
    prog.ctx.max_seqs = 8;
    prog.kv_groups.emplace_back();
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    auto mk = [](std::vector<int32_t> aux, std::vector<int32_t> neg_aux) {
        auto r = std::make_unique<gen::Request>();
        r->width = 64;
        r->height = 64;
        r->pos.tokens = { 1, 2, 3 };
        r->pos.aux = std::move(aux);
        r->has_neg = true;
        r->neg.tokens = { 5 };
        r->neg.aux = std::move(neg_aux);
        r->cfg = 4.0f;
        r->ticket = std::make_shared<gen::Ticket>();
        return r;
    };
    std::string why;
    CHECK_EQ(drv.submit(mk({ 7, 8 }, {}), &why), (int)RAD_E_INVAL);
    CHECK(has(why, "second tokenizer"));
    CHECK_EQ(drv.submit(mk({ 1, 2, 3, 4, 5, 6, 7 }, { 1 }), &why), (int)RAD_E_INVAL);
    REQUIRE_EQ(drv.submit(mk({ 7, 8, 1 }, { 1 }), &why), (int)RAD_OK);

    const RadBatch* b = drv.next(0);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_COND);
    const RadGenBatch* G = b->gen_b;
    REQUIRE_EQ(G->n_aux, (int64_t)3);
    CHECK_EQ(G->aux_ids[0], (int32_t)7);
    CHECK_EQ(G->aux_ids[2], (int32_t)1);
    CHECK_EQ(G->aux_cu[0], (int32_t)0);
    CHECK_EQ(G->aux_cu[1], (int32_t)3);
    CHECK_OK(drv.done());
    b = drv.next(1);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen_b->n_aux, (int64_t)1);
    CHECK_EQ(b->gen_b->aux_ids[0], (int32_t)1);
    CHECK_EQ(b->gen_b->aux_cu[1], (int32_t)1);
    CHECK_OK(drv.done());
    b = drv.next(2);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_DENOISE);
    CHECK_EQ(b->gen_b->n_aux, (int64_t)0);
    CHECK(b->gen_b->aux_ids == nullptr);
    CHECK_OK(drv.done());
}

/* A request's conditioning options (RAD_GEN_COND_*) ride in its COND passes and in no other, a
 * request asking for one the generator does not declare is refused at submit, and a generator
 * that declares an option this engine does not know is refused at init. */
TEST(conditioning_options_ride_in_the_cond_passes_the_generator_declared) {
    Program prog;
    prog.generator = decl_base();
    RadGeneratorDecl& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.cond_rows = 16;
    d.pad_multiple = 16;
    d.pad_token = 99;
    prog.ctx.max_tok = 2048;
    prog.ctx.max_seqs = 8;
    prog.kv_groups.emplace_back();
    auto mk = [](int32_t opts) {
        auto r = std::make_unique<gen::Request>();
        r->width = 64;
        r->height = 64;
        r->pos.tokens = { 1, 2, 3 };
        r->has_neg = true;
        r->neg.tokens = { 5 };
        r->cfg = 4.0f;
        r->cond_opts = opts;
        r->ticket = std::make_shared<gen::Ticket>();
        return r;
    };
    std::string why;
    {
        gen::Driver drv;
        REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
        CHECK_EQ(drv.submit(mk(RAD_GEN_COND_REBALANCE), &why), (int)RAD_E_INVAL);
        CHECK(has(why, "rebalance"));
    }
    d.cond_opts = RAD_GEN_COND_REBALANCE;
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    REQUIRE_EQ(drv.submit(mk(RAD_GEN_COND_REBALANCE), &why), (int)RAD_OK);
    for (int branch = 0; branch < 2; ++branch) {
        const RadBatch* b = drv.next(branch);
        REQUIRE(b != nullptr);
        REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_COND);
        CHECK_EQ(b->gen_b->cond_opts, (int32_t)RAD_GEN_COND_REBALANCE);
        CHECK_OK(drv.done());
    }
    const RadBatch* b = drv.next(2);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_DENOISE);
    CHECK_EQ(b->gen_b->cond_opts, (int32_t)0);
    CHECK_OK(drv.done());

    d.cond_opts = 0x80;
    gen::Driver bad;
    int rc = 0;
    const std::string said = stderr_of([&] { rc = bad.init(prog, nullptr, { gen::Driver::RankIO{} }); });
    CHECK_EQ(rc, (int)RAD_E_UNSUPPORTED);
    CHECK(has(said, "conditioning options 0x80"));
}

RAD_TEST_MAIN()

TEST(cancelled_image_retires_without_another_gpu_pass_or_restore) {
    GenFixture f; f.build(128); REQUIRE_EQ(f.start(), RAD_OK);
    auto request = f.req(64,64);
    auto hold = std::make_shared<int>(1);
    std::weak_ptr<int> released = hold;
    request->admission_hold = hold; request->lora_hold = hold; hold.reset();
    auto ticket = request->ticket;
    std::string why; REQUIRE_EQ(f.drv.submit(std::move(request), &why), RAD_OK);
    REQUIRE_EQ(f.drv.queued(), int64_t(1));
    ticket->cancel = true;
    f.drv.maintenance(); // Engine invokes this while the arena/weights are still parked.
    CHECK(ticket->finished()); CHECK_EQ(ticket->status(), RAD_E_CANCELLED);
    CHECK_EQ(f.drv.queued(), int64_t(0)); CHECK(!f.drv.busy()); CHECK(released.expired());
}
