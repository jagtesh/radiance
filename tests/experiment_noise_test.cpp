#include "gen/experiment_noise.h"
#include "rad_test.h"

TEST(gaussian_intervention_replays_and_is_normalized_before_masking) {
    rad::gen::ExperimentNoise n{123456789, 0.7, 4, {}};
    std::vector<float> field, mask, replay, weights;
    REQUIRE(rad::gen::experiment_noise_field(n, 18, 12, 8, field, mask));
    double sum = 0, squares = 0;
    for (float v : field) { sum += v; squares += double(v) * v; }
    CHECK(std::abs(sum / field.size()) < 1e-6);
    CHECK(std::abs(squares / field.size() - 1) < 1e-6);
    n.mask = rad::gen::ExperimentMask{0.25, 0.25, 0.5, 0.5, 0.2};
    REQUIRE(rad::gen::experiment_noise_field(n, 18, 12, 8, replay, weights));
    CHECK(field == replay);
    CHECK_EQ(weights.front(), 0);
    CHECK_EQ(weights[6 * 18 + 9], 1);
    CHECK(weights[3 * 18 + 5] > 0 && weights[3 * 18 + 5] < 1);
    n.seed++;
    REQUIRE(rad::gen::experiment_noise_field(n, 18, 12, 8, replay, weights));
    CHECK(field != replay);
    n.mask->width = 1;
    CHECK(!rad::gen::experiment_noise_field(n, 18, 12, 8, replay, weights));
}

TEST(refinement_noise_replays_and_depends_on_source_step_and_seed) {
    constexpr int width = 4, height = 3;
    constexpr float sigma = 0.15f;
    const std::vector<uint16_t> clean(width * height * 64, rad_f32_to_bf16(0.75f));
    auto first = clean, replay = clean, next = clean, changed_seed = clean;
    REQUIRE(rad::gen::experiment_refinement_noise(first, width, height, 42, 8, sigma));
    REQUIRE(rad::gen::experiment_refinement_noise(replay, width, height, 42, 8, sigma));
    REQUIRE(rad::gen::experiment_refinement_noise(next, width, height, 42, 9, sigma));
    REQUIRE(rad::gen::experiment_refinement_noise(changed_seed, width, height, 43, 8, sigma));
    CHECK(first != clean);
    CHECK(first == replay);
    CHECK(first != next);
    CHECK(first != changed_seed);
    double sum = 0, squares = 0;
    for (uint16_t word : first) {
        const double noise = (rad_bf16_to_f32(word) - (1 - sigma) * 0.75f) / sigma;
        sum += noise;
        squares += noise * noise;
    }
    CHECK(std::abs(sum / first.size()) < 0.01);
    CHECK(std::abs(squares / first.size() - 1.0) < 0.01);
}

RAD_TEST_MAIN()
