#include "rad_test.h"
#include "../arch/flux2/flux2.h"

using namespace rad::flux2;
namespace {
template<class F> bool rejects(F f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; }
std::vector<rad::GgufTensor> directory() {
    std::vector<rad::GgufTensor> out;
    for (auto& s : checkpoint_schema()) {
        rad::GgufTensor t;
        t.name = s.name; t.ggml_type = s.ggml_type; t.n_dims = s.ne.size();
        std::copy(s.ne.begin(), s.ne.end(), t.ne);
        out.push_back(t);
    }
    return out;
}
}

TEST(flux2_exact_checkpoint_contract) {
    auto rows = directory();
    CHECK_EQ(rows.size(), size_t(149));
    validate_directory(rows);
    std::array<int, 31> count{};
    for (auto& t : rows) ++count[t.ggml_type];
    CHECK_EQ(count[0], 60); CHECK_EQ(count[30], 9);
    CHECK_EQ(count[12], 50); CHECK_EQ(count[13], 30);
    // A same-shaped precision change must not slip through binding.
    rows[2].ggml_type = 12;
    CHECK(rejects([&] { validate_directory(rows); }));
    rows = directory(); rows[0].ne[0] = 64;
    CHECK(rejects([&] { validate_directory(rows); }));
    rows = directory(); rows[0].name = rows[1].name;
    CHECK(rejects([&] { validate_directory(rows); }));
    rows = directory(); rows[0].name = "flux3.mode.0.weight";
    CHECK(rejects([&] { validate_directory(rows); }));
    rows = directory(); rows.pop_back();
    CHECK(rejects([&] { validate_directory(rows); }));
}

TEST(flux2_empirical_four_step_schedule) {
    // Scalar equation fixture, evaluated independently of float tensor arithmetic.
    const double golden[] = {1, .9673839882, .9081439225, .7671999639, 0};
    auto s = schedule(4, 1024, 1024);
    CHECK_EQ(s.size(), size_t(5));
    for (size_t i = 0; i < s.size(); ++i) CHECK(std::abs(s[i] - golden[i]) < 1e-7);
    auto large = schedule(4, 1536, 1536);
    CHECK(std::abs(empirical_mu(9216, 4) - (0.00016927 * 9216 + 0.45666666)) < 1e-12);
    CHECK(std::abs(empirical_mu(4300, 4) - empirical_mu(4301, 4)) > .1);
    CHECK(std::abs(large[2] - s[2]) > .01f);
    CHECK(rejects([] { schedule(0, 1024, 1024); }));
    CHECK(rejects([] { schedule(4, 2048, 2048); }));
}

TEST(flux2_ordered_reference_positions) {
    std::array<Grid, 2> refs = {{{1, 2}, {2, 1}}};
    auto layout = token_layout(3, {2, 2}, refs);
    CHECK_EQ(layout.text_rows, size_t(512));
    CHECK_EQ(layout.image.begin, size_t(512));
    CHECK_EQ(layout.image.end, size_t(516));
    CHECK_EQ(layout.references[0].begin, size_t(516));
    CHECK_EQ(layout.references[1].begin, size_t(518));
    CHECK_EQ(layout.ids.size(), size_t(520));
    CHECK((layout.ids[511] == std::array<float, 4>{0, 0, 0, 511}));
    CHECK((layout.ids[515] == std::array<float, 4>{0, 1, 1, 0}));
    CHECK((layout.ids[517] == std::array<float, 4>{10, 0, 1, 0}));
    CHECK((layout.ids[519] == std::array<float, 4>{20, 1, 0, 0}));
    std::vector<Grid> many(11, {1, 1});
    auto eleven = token_layout(513, {1, 1}, many);
    CHECK_EQ(eleven.references.size(), size_t(11));
    CHECK_EQ(eleven.ids.back()[0], 110.f);
}

TEST(flux2_remote_text_left_padding_and_latent_layout) {
    std::vector<float> remote(2 * context_dim, 7);
    remote[0] = 3; remote[context_dim] = 5;
    auto padded = left_pad_text(remote, 2);
    CHECK_EQ(padded.size(), size_t(512 * context_dim));
    CHECK_EQ(padded[0], 0.f);
    CHECK_EQ(padded[510 * context_dim], 3.f);
    CHECK_EQ(padded[511 * context_dim], 5.f);
    CHECK(rejects([&] { left_pad_text(remote, 3); }));
    std::vector<float> nchw(4 * channels);
    for (size_t i = 0; i < nchw.size(); ++i) nchw[i] = static_cast<float>(i);
    auto packed = pack_latent(nchw, 4);
    CHECK_EQ(packed[0], 0.f); CHECK_EQ(packed[1], 4.f);
    CHECK_EQ(packed[channels], 1.f);
    CHECK_EQ(packed[3 * channels + 127], 511.f);
}

TEST(flux2_euler_velocity_direction) {
    std::vector<float> latent = {1, -2}, velocity = {2, -4};
    euler_step(latent, velocity, 1, .75f);
    CHECK_EQ(latent[0], .5f); CHECK_EQ(latent[1], -1.f);
    CHECK(rejects([&] { euler_step(latent, velocity, 0, 0); }));
    CHECK(rejects([&] { euler_step(latent, velocity, .5f, .75f); }));
}

TEST(flux2_reference_letterbox_and_graph_declaration) {
    auto f = reference_fit(1600, 900);
    CHECK_EQ(f.width, 1360); CHECK_EQ(f.height, 768);
    CHECK_EQ(f.fitted_width, 1360); CHECK_EQ(f.fitted_height, 765);
    CHECK_EQ(f.top, 1); CHECK_EQ(f.bottom, 2);
    CHECK_EQ(f.left, 0); CHECK_EQ(f.right, 0);
    CHECK_EQ(round_even(2.5), 2); CHECK_EQ(round_even(3.5), 4);
    CHECK_EQ(reference_fit(32, 32).width, 1024);
    CHECK(rejects([] { reference_fit(0, 5); }));
    const auto plan = denoiser_plan();
    CHECK_EQ(plan.size(), size_t(33));
    CHECK(plan[4].stage == Stage::double_stream_block);
    CHECK_EQ(plan[8].block, 4);
    CHECK(plan[9].stage == Stage::concatenate_text_image);
    CHECK(plan[11].stage == Stage::single_stream_block);
    CHECK_EQ(plan[30].block, 19);
    CHECK(plan.back().stage == Stage::select_generated_rows);
}

RAD_TEST_MAIN()
