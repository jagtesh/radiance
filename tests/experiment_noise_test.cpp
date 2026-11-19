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
RAD_TEST_MAIN()
